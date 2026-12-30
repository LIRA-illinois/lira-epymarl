"""Utilities for unified mock and real hierarchical seed execution."""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import shutil
import tempfile
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import replace as dataclass_replace
from os import makedirs, replace
from os.path import join
from pathlib import Path
from types import SimpleNamespace as SN
from uuid import uuid4

import numpy as np
import pandas as pd
import torch as th
import yaml
from gym_multigrid.utils.subtasks import (
    expand_grouped_shared_position_options,
    expand_independent_position_options,
    expand_shared_position_options,
)

from src.simulation.build import build_sim
from src.simulation.context_utils import (
    aggregate_eval_context_rows,
    plot_context_evaluation,
    plot_high_level_policy_by_pg,
    plot_mixed_initial_distributions,
    plot_pg_iteration_verification,
    plot_success_vs_cost_frontier,
    plot_task_completion_by_subtask,
)
from src.simulation.evaluate import (
    collect_context_evaluation_metrics,
    collect_statewise_calibration_row,
    record_calibration_replays,
    record_context_replays,
)
from src.simulation.hierarchical_calibration import (
    build_calibration_report_row,
    calculate_m_est,
    greedy_project_baselines,
    propagate_initial_state_distributions,
    read_calibration_manifest,
    save_calibration_manifest,
)
from src.simulation.hierarchical_config import (
    LowLevelMode,
    LowLevelPolicyStrategy,
    UnifiedHierarchicalConfig,
)
from src.simulation.hierarchical_evaluation import summarize_held_out_results
from src.simulation.hierarchical_synthesis import (
    iterative_high_level_synthesis,
)
from src.simulation.hierarchical_synthesis import (
    solve_mixed_project_policy as _solve_mixed_project_policy,
)
from src.simulation.hierarchical_types import (
    CalibrationRow,
    ContextKey,
    EvaluationRowKey,
    HeldOutResult,
    LowLevelPolicyArtifact,
    OptionSettingKey,
    StateDistribution,
    canonicalize_joint_position_state,
)
from src.simulation.policy_artifacts import (
    PER_COMMS_LEVEL_POLICY_CONFIG_PREFIX,
    SHARED_CONDITIONAL_POLICY_CONFIG_HASH,
    load_option_policy_weights_artifact,
    per_comms_level_policy_config_hash,
    read_option_policy_manifest,
    save_option_policy_weights_artifact,
    save_shared_option_policy_weights_artifacts,
    write_option_policy_manifest,
)
from src.simulation.training_utils import train_replay_updates
from src.utils.navigation_curriculum import (
    navigation_start_curriculum_schedule,
)
from src.utils.navigation_curriculum import (
    scheduled_near_goal_probability as _scheduled_near_goal_probability,
)


def _write_budget_worker_status(budget_root: str, status: dict) -> None:
    status_path = Path(budget_root) / "worker_status.json"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = status_path.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(status, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    replace(temporary_path, status_path)


def _comms_level_wandb_suffix(capacity: float) -> str:
    return f"/comms_level_{float(capacity)}"


def _per_comms_resume_config_hash(
    args,
    task_edges: tuple[tuple[int, int], ...],
    capacity: float,
    policy_seed: int,
    policy_contexts: list[tuple],
) -> str:
    excluded = {
        "artifact_root",
        "checkpoint_path",
        "delete_local_models",
        "eval_run_id",
        "eval_time_id",
        "load_step",
        "local_results_path",
        "resume_artifact_root",
        "run_name",
        "save_model_interval",
        "scenario",
        "t_max",
        "time_id",
        "unique_token",
        "use_wandb",
        "wandb_group",
        "wandb_mode",
        "wandb_project",
        "wandb_save_model",
        "wandb_team",
    }
    config = {}
    for key, value in vars(args).items():
        if key in excluded:
            continue
        if key == "hierarchical" and isinstance(value, dict):
            value = {
                name: setting
                for name, setting in value.items()
                if name not in {"resume", "resume_timestep"}
            }
        config[key] = value
    identity = {
        "capacity": float(capacity),
        "config": config,
        "policy_contexts": [
            {
                "edge": list(edge),
                "start_state": start_state,
                "reset_options": reset_options,
            }
            for edge, start_state, reset_options in policy_contexts
        ],
        "policy_seed": int(policy_seed),
        "task_edges": [list(edge) for edge in task_edges],
    }
    env_args = getattr(args, "env_args", {})
    navigation_config = (
        env_args.get("navigation_config") if isinstance(env_args, dict) else None
    )
    if navigation_config and Path(navigation_config).is_file():
        identity["navigation_config_sha256"] = hashlib.sha256(
            Path(navigation_config).read_bytes()
        ).hexdigest()
    payload = json.dumps(identity, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _save_per_comms_resume_checkpoint(
    learner,
    budget_root: str,
    timestep: int,
    policy_seed: int,
    capacity: float,
    policy_config_hash: str,
    resume_config_hash: str,
) -> None:
    checkpoint_root = Path(budget_root) / "resume_checkpoints"
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = checkpoint_root / f"t_env_{timestep}"
    temporary_dir = Path(
        tempfile.mkdtemp(prefix=".resume-checkpoint-", dir=checkpoint_root)
    )
    try:
        learner.save_models(str(temporary_dir))
        metadata = {
            "version": 1,
            "t_env": int(timestep),
            "seed": int(policy_seed),
            "capacity": float(capacity),
            "policy_config_hash": policy_config_hash,
            "resume_config_hash": resume_config_hash,
        }
        (temporary_dir / "resume_metadata.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        if checkpoint_dir.exists():
            shutil.rmtree(checkpoint_dir)
        temporary_dir.replace(checkpoint_dir)
    finally:
        if temporary_dir.exists():
            shutil.rmtree(temporary_dir)


def _load_per_comms_resume_checkpoint(
    learner,
    runner,
    source_root: str,
    budget_token: str,
    resume_mode: str,
    resume_timestep: int | None,
    policy_seed: int,
    capacity: float,
    policy_config_hash: str,
    resume_config_hash: str,
) -> int:
    checkpoint_root = (
        Path(source_root)
        / "per_comms_level"
        / f"budget_{budget_token}"
        / "resume_checkpoints"
    )
    if resume_mode == "latest":
        available = []
        for path in checkpoint_root.glob("t_env_*"):
            if not path.is_dir() or not path.name[6:].isdigit():
                continue
            available.append((int(path.name[6:]), path))
        if not available:
            raise FileNotFoundError(
                f"No resumable checkpoints found under {checkpoint_root}."
            )
        timestep, checkpoint_dir = max(available, key=lambda item: item[0])
    elif resume_mode == "specific_timestep":
        if resume_timestep is None:
            raise ValueError("Specific-timestep resume requires resume_timestep.")
        timestep = int(resume_timestep)
        checkpoint_dir = checkpoint_root / f"t_env_{timestep}"
        if not checkpoint_dir.is_dir():
            raise FileNotFoundError(
                f"Resume checkpoint t_env={timestep} does not exist under "
                f"{checkpoint_root}."
            )
    else:
        raise ValueError(
            f"Unsupported per-communication-level resume mode: {resume_mode}"
        )

    metadata_path = checkpoint_dir / "resume_metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Resume checkpoint metadata is missing: {metadata_path}."
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("version") != 1:
        raise ValueError(f"Unsupported resume checkpoint version in {metadata_path}.")
    expected = {
        "t_env": int(timestep),
        "seed": int(policy_seed),
        "capacity": float(capacity),
        "policy_config_hash": policy_config_hash,
        "resume_config_hash": resume_config_hash,
    }
    mismatches = [key for key, value in expected.items() if metadata.get(key) != value]
    if mismatches:
        raise ValueError(
            f"Resume checkpoint {checkpoint_dir} is incompatible; mismatched "
            f"metadata: {', '.join(mismatches)}."
        )
    learner.load_models(str(checkpoint_dir))
    runner.t_env = int(timestep)
    return int(timestep)


def _train_per_comms_level_policy_worker(payload: dict) -> dict:
    """Run one isolated fixed-budget training/calibration job."""
    budget_root = payload["budget_root"]
    status = {
        "status": "running",
        "seed": int(payload["policy_seed"]),
        "capacity": float(payload["capacity"]),
        "config_hash": payload["policy_config_hash"],
        "execution_id": payload["execution_id"],
    }
    _write_budget_worker_status(budget_root, status)
    simulation = None
    policy_runner = None
    try:
        import torch

        from src.simulation.run import Simulation
        from src.utils.logging import LocalLogger, get_logger

        torch.set_num_threads(1)
        worker_config = deepcopy(payload["args_config"])
        worker_config["hierarchical"] = payload["hierarchical_config"]
        worker_config["artifact_root"] = budget_root
        worker_config["seed"] = int(payload["policy_seed"])
        worker_config["env_args"] = deepcopy(worker_config["env_args"])
        worker_config["env_args"]["seed"] = int(payload["policy_seed"])
        worker_config["use_wandb"] = False

        simulation = Simulation(
            worker_config,
            get_logger(f"per-comms-level-{payload['budget_token']}"),
        )
        simulation.logger = LocalLogger(
            dir=budget_root,
            wandb_config=payload.get("wandb_config"),
            msg_budget_per_agent=float(payload["capacity"]),
            metric_suffix=_comms_level_wandb_suffix(payload["capacity"]),
            local_log_dir=budget_root,
            wandb_save_model=bool(worker_config.get("wandb_save_model", False)),
        )
        policy_runner = UnifiedHierarchicalSeedRunner(simulation)
        calibration_rows, _ = policy_runner.train_shared_conditional_policy(
            UnifiedHierarchicalConfig.from_mapping(payload["hierarchical_config"]),
            budget_root,
            int(payload["policy_seed"]),
            tuple(tuple(edge) for edge in payload["task_edges"]),
            [float(payload["capacity"])],
            int(payload["n_calibration"]),
            condition_on_msg_budget=False,
            unique_policy_per_msg_budget=True,
            policy_config_hash=payload["policy_config_hash"],
            run_phase="per_comms_level_policy_frozen",
            wandb_key_suffix=_comms_level_wandb_suffix(payload["capacity"]),
        )
        option_artifacts = read_option_policy_manifest(
            budget_root,
            int(payload["policy_seed"]),
        )
        if not calibration_rows or not option_artifacts:
            raise RuntimeError(
                "Budget worker completed without calibration rows and policy artifacts."
            )
        status.update(
            {
                "status": "completed",
                "n_calibration_rows": len(calibration_rows),
                "n_option_artifacts": len(option_artifacts),
            }
        )
        _write_budget_worker_status(budget_root, status)
        return status
    except Exception as exc:  # noqa: BLE001 - persist any isolated worker failure.
        status.update(
            {
                "status": "failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        )
        _write_budget_worker_status(budget_root, status)
        return status
    finally:
        if policy_runner is not None:
            candidate_runner = getattr(
                policy_runner,
                "_shared_candidate_runner",
                None,
            )
            close_env = getattr(candidate_runner, "close_env", None)
            if callable(close_env):
                close_env()
        if simulation is not None:
            simulation.finish()


def _normalize_navigation_init_state_dist(
    raw_dist: dict,
    edge: tuple[int, int],
    label: str,
) -> dict:
    states = raw_dist.get("states")
    if not isinstance(states, (list, tuple)) or not states:
        raise ValueError(f"{label} distribution for {edge} must contain states.")
    probs = raw_dist.get("probs")
    if probs is None:
        probs = [1.0 / len(states)] * len(states)
    if not isinstance(probs, (list, tuple)) or len(states) != len(probs):
        raise ValueError(
            f"{label} distribution for {edge} must align states and probabilities."
        )
    normalized_probs = [float(prob) for prob in probs]
    if (
        any(not np.isfinite(prob) or prob < 0.0 for prob in normalized_probs)
        or not np.isclose(sum(normalized_probs), 1.0)
    ):
        raise ValueError(
            f"{label} probabilities for {edge} must be nonnegative and sum to 1.0."
        )
    normalized_states = [
        [[int(position[0]), int(position[1])] for position in joint_state]
        for joint_state in states
    ]
    return {"states": normalized_states, "probs": normalized_probs}


def _navigation_reset_options(
    args,
    edge: tuple[int, int],
    capacity: float,
    *,
    include_curriculum: bool = False,
) -> dict:
    """Convert an abstract option setting into team-navigation reset options."""
    env_args = getattr(args, "env_args", {})
    if not isinstance(env_args, dict):
        env_args = {}
    navigation_config_path = env_args.get("navigation_config")
    if not navigation_config_path:
        raise ValueError(
            "Real unified runner requires env_args.navigation_config "
            "for team-navigation joint-state distributions."
        )
    with open(navigation_config_path, "r", encoding="utf-8") as config_file:
        navigation_config = yaml.safe_load(config_file) or {}
    tasks = navigation_config.get("tasks", [])
    exchangeable_agents = bool(navigation_config.get("exchangeable_agents", False))

    def add_curriculum_options(reset_options: dict, task: dict) -> dict:
        if include_curriculum:
            schedule = navigation_start_curriculum_schedule(
                env_args,
                navigation_config,
            )
            if schedule is not None:
                reset_options["_training_start_curriculum"] = schedule
                near_goal_dist = task.get("near_goal_init_state_dist")
                if not isinstance(near_goal_dist, dict):
                    raise TypeError(
                        f"Near-goal init-state distribution for {edge} "
                        "must be a mapping when the curriculum is enabled."
                    )
                reset_options["_near_goal_init_state_dist"] = (
                    _normalize_navigation_init_state_dist(
                        near_goal_dist,
                        edge,
                        "Near-goal init-state",
                    )
                )
        return reset_options

    for task in tasks:
        if (
            int(task.get("from_state", -1)) == edge[0]
            and int(task.get("to_state", -1)) == edge[1]
        ):
            init_state_dist = task.get("init_state_dist")
            if init_state_dist is None and task.get("init_state_options") is not None:
                states = expand_independent_position_options(task["init_state_options"])
                probs = [1.0 / len(states)] * len(states)
            elif (
                init_state_dist is None
                and task.get("shared_init_state_options") is not None
            ):
                states = expand_shared_position_options(
                    task["shared_init_state_options"],
                    int(navigation_config.get("n_agents", 0)),
                )
                probs = [1.0 / len(states)] * len(states)
            elif (
                init_state_dist is None
                and task.get("shared_init_state_groups") is not None
            ):
                states = expand_grouped_shared_position_options(
                    task["shared_init_state_groups"],
                    int(navigation_config.get("n_agents", 0)),
                )
                probs = [1.0 / len(states)] * len(states)
            elif isinstance(init_state_dist, dict) and init_state_dist.get("states"):
                states = init_state_dist["states"]
                probs = init_state_dist.get("probs")
                if probs is None:
                    probs = [1.0 / len(states)] * len(states)
            else:
                states = None
                probs = None
            if states is not None:
                reset_options = {
                    "hl_start_state": edge[0],
                    "hl_task": list(edge),
                    "navigation_task_transition": list(edge),
                    "navigation_init_state_dist": {
                        **_normalize_navigation_init_state_dist(
                            {"states": states, "probs": probs},
                            edge,
                            "Navigation init-state",
                        )
                    },
                    "aggregate_initial_states": bool(
                        task.get("exchangeable_agents", exchangeable_agents)
                    ),
                    "msg_budget_per_agent": round(float(capacity)),
                }
                return add_curriculum_options(reset_options, task)
            predecessor_goals = []
            aggregate_initial_states = exchangeable_agents
            for predecessor in tasks:
                if int(predecessor.get("to_state", -1)) == edge[0]:
                    goal_positions = predecessor.get("goal_positions")
                    aggregate_initial_states = bool(
                        predecessor.get(
                            "exchangeable_agents",
                            exchangeable_agents,
                        )
                    )
                    if goal_positions:
                        predecessor_goals = [
                            [int(position[0]), int(position[1])]
                            for position in goal_positions
                        ]
                        break
            if predecessor_goals:
                reset_options = {
                    "hl_start_state": edge[0],
                    "hl_task": list(edge),
                    "navigation_task_transition": list(edge),
                    "navigation_init_state_dist": {
                        "states": [predecessor_goals],
                        "probs": [1.0],
                    },
                    "aggregate_initial_states": aggregate_initial_states,
                    "msg_budget_per_agent": round(float(capacity)),
                }
                return add_curriculum_options(reset_options, task)
    raise ValueError(
        f"No navigation init-state distribution is configured for edge {edge}."
    )


def _flatten_navigation_states(reset_options: dict) -> tuple[tuple, ...]:
    """Flatten navigation joint-position states into immutable state vectors."""
    dist = reset_options.get("navigation_init_state_dist", {})
    states = dist.get("states", ())
    flattened = []
    for joint_state in states:
        values = np.asarray(joint_state).reshape(-1).tolist()
        flattened.append(tuple(int(value) for value in values))
    if reset_options.get("aggregate_initial_states", False):
        flattened = [canonicalize_joint_position_state(state) for state in flattened]
    unique = tuple(dict.fromkeys(flattened))
    if not unique:
        raise ValueError(
            "Navigation reset options must contain at least one joint-state."
        )
    return unique


def _candidate_mixed_distribution_rows(
    *,
    seed: int,
    pg: float,
    context_id: str,
    candidates,
) -> list[dict]:
    """Flatten candidate-induced state distributions into plotting/data rows."""
    rows = []
    for candidate in candidates:
        induced = getattr(candidate, "induced_initial_state_distributions", {}) or {}
        for state, distribution in sorted(
            induced.items(), key=lambda item: str(item[0])
        ):
            if distribution is None:
                continue
            for start_state, probability in zip(
                distribution.states,
                distribution.probabilities,
                strict=True,
            ):
                rows.append(
                    {
                        "seed": seed,
                        "pg": pg,
                        "context_id": context_id,
                        "iteration": candidate.iteration,
                        "status": candidate.status.value,
                        "state": int(state),
                        "start_state": repr(tuple(start_state)),
                        "probability": float(probability),
                    }
                )
    return rows


def _ours_outcome_label(
    goal_probability: float | None,
    pg: float,
    epsilon_p: float,
    search_status: str,
) -> str:
    if goal_probability is not None:
        if np.isfinite(goal_probability) and goal_probability >= pg + epsilon_p - 1e-12:
            return "available"
        return "N/A (infeasible)"
    if search_status == "infeasible":
        return "N/A (infeasible)"
    if search_status == "search_failed":
        return "N/A (search failed)"
    return "N/A (no candidate)"


def _log_wandb_table(logger, key: str, value: pd.DataFrame, t_env: int) -> None:
    """Log a seed-level dataframe through the existing LocalLogger interface."""
    if hasattr(logger, "log_table"):
        logger.log_table(
            key=key,
            value=value,
            t=int(t_env),
        )


def _best_ours_candidate(result) -> object | None:
    """Return the selected candidate or, for an incomplete search, the
    lowest-cost empirical candidate.
    """
    selected = getattr(result, "selected_candidate", None)
    if selected is not None:
        return selected
    candidates = tuple(getattr(result, "candidates", ()) or ())
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda candidate: (
            float(candidate.empirical_cost),
            -float(candidate.empirical_goal_probability),
        ),
    )


def _log_wandb_plot_paths(
    logger,
    paths: list[str],
    t_env: int,
    key_prefix: str,
) -> None:
    """Upload generated PNG plot paths to W&B without moving local artifacts."""
    if not hasattr(logger, "log_image"):
        return
    for path in paths:
        if not str(path).lower().endswith(".png"):
            continue
        filename = path.rsplit("/", 1)[-1]
        logger.log_image(
            path,
            t=int(t_env),
            key=f"{key_prefix}/{filename.rsplit('.', 1)[0]}",
        )


def _record_selected_calibration_replays(
    runner,
    *,
    setting_rows: list[CalibrationRow],
    reset_option_builder,
    max_settings: int = 6,
    n_replays: int = 2,
) -> list[OptionSettingKey]:
    """Record replays for a small exact-setting subset after calibration."""
    if n_replays <= 0 or not hasattr(runner, "start_recording"):
        return []
    args = getattr(runner, "args", None)
    if args is not None:
        args.save_test_replays = True
        args.n_test_replays_save = int(n_replays)

    selected = []
    seen_edge_capacities = set()
    for row in setting_rows:
        setting = row.setting
        edge_capacity = (
            setting.subtask_edge,
            setting.communication_capacity,
        )
        if edge_capacity in seen_edge_capacities:
            continue
        seen_edge_capacities.add(edge_capacity)
        selected.append(setting)
        if len(selected) >= max_settings:
            break

    for setting in selected:
        reset_options = reset_option_builder(setting)
        record_calibration_replays(
            runner,
            setting=setting,
            reset_options=reset_options,
            t_env=getattr(runner, "t_env", None),
        )
    return selected


def _sample_mixed_navigation_reset_options(
    args,
    task_edges: tuple[tuple[int, int], ...],
    capacities: tuple[float, ...] | list[float],
    batch_size: int,
    rng: np.random.Generator,
    *,
    t_env: int = 0,
    t_max: int | None = None,
) -> list[dict]:
    """Sample a task, capacity, and initial joint state for each worker."""
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")
    if not task_edges:
        raise ValueError("task_edges must contain at least one edge.")
    if not capacities:
        raise ValueError("capacities must contain at least one capacity.")

    sampled_options = []
    for _ in range(batch_size):
        edge = task_edges[int(rng.integers(len(task_edges)))]
        capacity = float(rng.choice(np.asarray(capacities, dtype=np.float64)))
        reset_options = _navigation_reset_options(
            args,
            edge,
            capacity,
            include_curriculum=True,
        )

        init_dist = reset_options["navigation_init_state_dist"]
        near_goal_dist = reset_options.pop("_near_goal_init_state_dist", None)
        schedule = reset_options.pop("_training_start_curriculum", None)
        near_goal_start = False
        if schedule is not None:
            schedule_t_max = t_max
            if schedule_t_max is None:
                schedule_t_max = int(getattr(args, "t_max", 0))
            near_goal_probability = _scheduled_near_goal_probability(
                schedule,
                t_env,
                int(schedule_t_max),
            )
            if near_goal_dist is None:
                raise ValueError(
                    f"Navigation task {edge} enables a near-goal curriculum "
                    "without a near_goal_init_state_dist."
                )
            if rng.random() < near_goal_probability:
                init_dist = near_goal_dist
                near_goal_start = True
        states = init_dist["states"]
        probabilities = np.asarray(init_dist["probs"], dtype=np.float64)
        if len(states) != len(probabilities) or len(states) == 0:
            raise ValueError(
                f"Navigation init-state distribution for {edge} is invalid."
            )
        probabilities = probabilities / probabilities.sum()
        state_index = int(rng.choice(len(states), p=probabilities))
        chosen_state = deepcopy(states[state_index])

        reset_options["navigation_init_state_dist"] = {
            "states": [chosen_state],
            "probs": [1.0],
        }
        reset_options["near_goal_start"] = near_goal_start
        reset_options["msg_budget_per_agent"] = round(float(capacity))
        sampled_options.append(reset_options)
    return sampled_options


def _policy_choices(
    policy,
    state: int,
    task_edges: tuple[tuple[int, int], ...],
    capacities: tuple[float, ...],
    rng: np.random.Generator,
) -> tuple[tuple[int, int], float]:
    """Sample one edge and communication capacity from a candidate policy."""
    task_rows = []
    if policy.task_policy is not None:
        task_rows = policy.task_policy.loc[
            policy.task_policy["state"] == state
        ].to_dict(orient="records")
    outgoing = [edge for edge in task_edges if edge[0] == state]
    if task_rows:
        choices = []
        probabilities = []
        for edge in outgoing:
            probability = sum(
                float(row.get("action_probability", 0.0))
                for row in task_rows
                if int(row["next_state"]) == edge[1]
            )
            choices.append(edge)
            probabilities.append(max(0.0, probability))
        total = sum(probabilities)
        if total > 0.0:
            probabilities = [probability / total for probability in probabilities]
            edge = outgoing[int(rng.choice(len(outgoing), p=probabilities))]
        else:
            edge = outgoing[0] if outgoing else task_edges[0]
    else:
        edge = outgoing[0] if outgoing else task_edges[0]

    capacity = capacities[-1]
    if policy.comms_budget_policy is not None:
        capacity_rows = policy.comms_budget_policy.loc[
            (policy.comms_budget_policy["state"] == edge[0])
            & (policy.comms_budget_policy["next_state"] == edge[1])
        ].to_dict(orient="records")
        if capacity_rows:
            choices = [float(row["msg_budget_per_agent"]) for row in capacity_rows]
            probabilities = [
                max(0.0, float(row.get("action_probability", 0.0)))
                for row in capacity_rows
            ]
            total = sum(probabilities)
            if total > 0.0:
                probabilities = [probability / total for probability in probabilities]
                capacity = choices[int(rng.choice(len(choices), p=probabilities))]
    return edge, float(capacity)


def _evaluate_mock_candidate_held_out(
    *,
    seed: int,
    pg: float,
    candidate,
    context_id: str = "mock-hierarchical",
    task_edges: tuple[tuple[int, int], ...],
    capacities: tuple[float, ...],
    calibration_rows: tuple[CalibrationRow, ...],
    root_state: int,
    goal_states: tuple[int, ...],
    n_episodes: int,
) -> tuple[list[HeldOutResult], list[dict]]:
    """Produce exact-key mock held-out episodes for one candidate."""
    rng = np.random.default_rng(seed * 1_000_000 + round(pg * 1_000))
    context_id = f"{context_id}-pg-{pg:.2f}"
    episode_results = []
    summary_rows = []

    for episode_index in range(n_episodes):
        state = root_state
        visited = []
        for _ in range(len(task_edges) + 1):
            if state in goal_states:
                break
            outgoing = [edge for edge in task_edges if edge[0] == state]
            if not outgoing:
                break
            edge, capacity = _policy_choices(
                candidate,
                state,
                tuple(outgoing),
                capacities,
                rng,
            )
            start_candidates = tuple(
                dict.fromkeys(
                    calibration_row.setting.start_state
                    for calibration_row in calibration_rows
                    if calibration_row.setting.subtask_edge == edge
                    and np.isclose(
                        calibration_row.setting.communication_capacity,
                        capacity,
                    )
                )
            )
            if start_candidates:
                start_state = start_candidates[int(rng.integers(len(start_candidates)))]
            else:
                start_state = (state, 0)
            row = next(
                (
                    calibration_row
                    for calibration_row in calibration_rows
                    if calibration_row.setting.subtask_edge == edge
                    and np.isclose(
                        calibration_row.setting.communication_capacity,
                        capacity,
                    )
                    and calibration_row.setting.start_state == start_state
                ),
                None,
            )
            if row is None:
                project_success = False
                visited.append((edge, capacity, start_state, False, None))
                break
            succeeded = bool(rng.random() < row.success_rate)
            terminal_state = None
            if succeeded:
                terminal_distribution = row.terminal_state_distribution
                if terminal_distribution.states:
                    terminal_index = int(
                        rng.choice(
                            len(terminal_distribution.states),
                            p=list(terminal_distribution.probabilities),
                        )
                    )
                    terminal_state = terminal_distribution.states[terminal_index]
                    state = edge[1]
            visited.append((edge, capacity, start_state, succeeded, terminal_state))
            if not succeeded:
                break

        project_success = bool(state in goal_states)
        episode_results_for_project = []
        for edge, capacity, start_state, edge_success, terminal_state in visited:
            row_key = EvaluationRowKey(
                low_level_seed=seed,
                high_level_seed=seed,
                context_id=context_id,
                subtask_edge=edge,
                communication_capacity=capacity,
                start_state=start_state,
                episode_index=episode_index,
            )
            result = HeldOutResult(
                row_key=row_key,
                project_success=project_success,
                communication_cost=capacity,
                successful_terminal_state=terminal_state if edge_success else None,
            )
            episode_results_for_project.append(result)
            episode_results.append(result)

        if not visited:
            continue

    exact_summaries = {}
    for result in episode_results:
        key = (
            result.row_key.low_level_seed,
            result.row_key.high_level_seed,
            result.row_key.context_id,
            result.row_key.subtask_edge,
            result.row_key.communication_capacity,
            result.row_key.start_state,
        )
        exact_summaries.setdefault(key, []).append(result)
    for key, exact_results in exact_summaries.items():
        summary = summarize_held_out_results(tuple(exact_results))
        summary_rows.append(
            {
                "seed": summary.row_key.low_level_seed,
                "pg": pg,
                "context_id": summary.row_key.context_id,
                "edge": list(summary.row_key.subtask_edge),
                "communication_capacity": summary.row_key.communication_capacity,
                "start_state": list(summary.row_key.start_state),
                "n_episodes": summary.n_episodes,
                "project_success_probability": (summary.project_success_probability),
                "mean_communication_cost": summary.mean_communication_cost,
                "successful_terminal_states": (
                    [
                        list(state)
                        for state in (
                            summary.successful_terminal_state_distribution.states
                        )
                    ]
                ),
            }
        )
    return episode_results, summary_rows


def _evaluate_real_candidate_held_out(
    runner_self,
    *,
    seed: int,
    pg: float,
    candidate,
    context_id: str = "unified",
    task_edges: tuple[tuple[int, int], ...],
    capacities: tuple[float, ...],
    calibration_rows: tuple[CalibrationRow, ...],
    policy_bank: dict,
    root_state: int,
    goal_states: tuple[int, ...],
    n_episodes: int,
) -> tuple[list[HeldOutResult], list[dict]]:
    """Produce exact-key held-out rows for a real candidate where possible."""
    rng = np.random.default_rng(seed * 1_000_000 + round(pg * 1_000))
    context_id = f"{context_id}-pg-{pg:.2f}"
    episode_results = []
    summary_rows = []

    held_out_by_setting: dict[OptionSettingKey, CalibrationRow] = {}
    real_runner = getattr(
        runner_self,
        "_shared_candidate_runner",
        runner_self.runner,
    )
    can_collect = callable(getattr(real_runner, "run", None))
    mac = getattr(real_runner, "mac", None)

    for episode_index in range(n_episodes):
        state = root_state
        visited = []
        for _ in range(len(task_edges) + 1):
            if state in goal_states:
                break
            edge, capacity = _policy_choices(
                candidate,
                state,
                task_edges,
                capacities,
                rng,
            )
            edge_reset_options = _navigation_reset_options(
                runner_self.args,
                edge,
                capacity,
            )
            start_state = _flatten_navigation_states(edge_reset_options)[0]
            setting = OptionSettingKey(
                subtask_edge=edge,
                communication_capacity=capacity,
                start_state=start_state,
            )
            row = held_out_by_setting.get(setting)
            if can_collect:
                candidate_args = getattr(
                    runner_self,
                    "_shared_candidate_args",
                    None,
                )
                fixed_budget_policy = getattr(
                    candidate_args,
                    "unique_policy_per_msg_budget",
                    False,
                )
                if fixed_budget_policy:
                    if mac is None or not hasattr(mac, "msg_budget_per_agent"):
                        raise RuntimeError(
                            "Per-budget held-out evaluation requires a MAC with "
                            "a fixed communication-budget setting."
                        )
                    mac.msg_budget_per_agent = int(capacity)
                weights = policy_bank.get(
                    (
                        edge[0],
                        edge[1],
                        float(capacity),
                        start_state,
                        seed,
                    )
                )
                if fixed_budget_policy and weights is None:
                    raise RuntimeError(
                        "Per-budget held-out evaluation has no policy weights for "
                        f"task={edge}, capacity={capacity:g}, "
                        f"start_state={start_state}, seed={seed}."
                    )
                if fixed_budget_policy:
                    agent = getattr(mac, "agent", None)
                    load_state_dict = getattr(agent, "load_state_dict", None)
                    if not callable(load_state_dict):
                        raise RuntimeError(
                            "Per-budget held-out evaluation requires an agent "
                            "that can load policy weights."
                        )
                    load_state_dict(weights)
                elif weights is not None and mac is not None:
                    agent = getattr(mac, "agent", None)
                    if agent is not None and hasattr(agent, "load_state_dict"):
                        try:
                            agent.load_state_dict(weights)
                        except (RuntimeError, TypeError, AttributeError):
                            pass
                    comms_agent = getattr(mac, "comms_agent", None)
                    if comms_agent is not None and hasattr(
                        comms_agent,
                        "load_state_dict",
                    ):
                        try:
                            comms_agent.load_state_dict(weights)
                        except (RuntimeError, TypeError, AttributeError):
                            pass
                row = collect_statewise_calibration_row(
                    real_runner,
                    setting=setting,
                    seed=seed,
                    n_eval_eps=1,
                    reset_options=_navigation_reset_options(
                        runner_self.args,
                        edge,
                        capacity,
                    ),
                    record_replays=False,
                )
            elif row is None:
                existing = next(
                    (
                        calibration_row
                        for calibration_row in calibration_rows
                        if calibration_row.setting == setting
                    ),
                    None,
                )
                row = existing
            if row is None or not row.outcomes:
                break
            outcome = row.outcomes[0]
            succeeded = outcome.kind.value == "success"
            terminal_state = outcome.terminal_state
            if succeeded and terminal_state is not None:
                state = edge[1]
            visited.append((edge, capacity, start_state, succeeded, terminal_state))
            if not succeeded:
                break

        project_success = bool(state in goal_states)
        for edge, capacity, start_state, succeeded, terminal_state in visited:
            row_key = EvaluationRowKey(
                low_level_seed=seed,
                high_level_seed=seed,
                context_id=context_id,
                subtask_edge=edge,
                communication_capacity=capacity,
                start_state=start_state,
                episode_index=episode_index,
            )
            result = HeldOutResult(
                row_key=row_key,
                project_success=project_success,
                communication_cost=capacity,
                successful_terminal_state=(terminal_state if succeeded else None),
            )
            episode_results.append(result)

    exact_summaries = {}
    for result in episode_results:
        key = (
            result.row_key.low_level_seed,
            result.row_key.high_level_seed,
            result.row_key.context_id,
            result.row_key.subtask_edge,
            result.row_key.communication_capacity,
            result.row_key.start_state,
        )
        exact_summaries.setdefault(key, []).append(result)
    for exact_results in exact_summaries.values():
        summary = summarize_held_out_results(tuple(exact_results))
        summary_rows.append(
            {
                "seed": summary.row_key.low_level_seed,
                "pg": pg,
                "context_id": summary.row_key.context_id,
                "edge": list(summary.row_key.subtask_edge),
                "communication_capacity": summary.row_key.communication_capacity,
                "start_state": list(summary.row_key.start_state),
                "n_episodes": summary.n_episodes,
                "project_success_probability": (summary.project_success_probability),
                "mean_communication_cost": summary.mean_communication_cost,
                "successful_terminal_states": (
                    [
                        list(state)
                        for state in (
                            summary.successful_terminal_state_distribution.states
                        )
                    ]
                ),
            }
        )
    return episode_results, summary_rows


def run_mock_seed(
    simulation,
    hierarchical_config,
    artifact_root: str,
) -> dict:
    """Run one seed through the mock environment and calibration pipeline."""
    makedirs(artifact_root, exist_ok=True)
    task_edges = hierarchical_config.task_sequence
    goal_states = (task_edges[-1][1],)
    root_state = 0
    capacities = [
        float(capacity)
        for capacity in getattr(
            simulation.args,
            "msg_budget_per_agent",
            [0.0, 1.0],
        )
    ]
    if not capacities:
        raise ValueError("Mock unified runner requires communication capacities.")
    env_args = getattr(simulation.args, "env_args", {})
    if not isinstance(env_args, dict):
        env_args = {}
    navigation_config_path = env_args.get("navigation_config")
    if navigation_config_path:
        root_reset_options = _navigation_reset_options(
            simulation.args,
            task_edges[0],
            capacities[0],
        )
        root_support = _flatten_navigation_states(root_reset_options)
        root_initial_distribution = StateDistribution(
            root_support,
            tuple(1.0 / len(root_support) for _ in root_support),
        )
    else:
        root_initial_distribution = StateDistribution.singleton((0, 0))

    policy_seeds = [int(simulation.args.seed)]
    n_calibration = hierarchical_config.n_calibration_episodes or getattr(
        simulation.args, "test_nepisode", 20
    )
    env_args = getattr(simulation.args, "env_args", {})
    if not isinstance(env_args, dict):
        env_args = {}
    n_agents = int(env_args.get("n_agents", getattr(simulation.args, "n_agents", 3)))
    n_final_positions = int(
        env_args.get(
            "n_final_positions",
            getattr(simulation.args, "n_final_positions", 4),
        )
    )
    n_joint_states = max(1, n_agents * n_final_positions)
    if navigation_config_path:
        mock_statewise_setting_count = sum(
            len(
                _flatten_navigation_states(
                    _navigation_reset_options(
                        simulation.args,
                        edge,
                        capacities[0],
                    )
                )
            )
            * len(capacities)
            for edge in task_edges
        )
    else:
        mock_statewise_setting_count = (
            len(task_edges) * len(capacities) * n_joint_states
        )
    mock_m_est = calculate_m_est(
        epsilon_est=hierarchical_config.epsilon_est,
        beta=hierarchical_config.beta,
        outcome_alphabet_size=n_joint_states + 1,
        statewise_setting_count=mock_statewise_setting_count,
    )
    mock_calibration_is_certifiable = n_calibration >= mock_m_est

    calibration_rows = []
    eval_rows = []
    for policy_seed in policy_seeds:
        real_iteration_rows = []
        mixed_distribution_rows = []
        for edge in task_edges:
            for capacity in capacities:
                reset_options = (
                    _navigation_reset_options(
                        simulation.args,
                        edge,
                        capacity,
                    )
                    if navigation_config_path
                    else {
                        "hl_start_state": edge[0],
                        "hl_task": list(edge),
                        "msg_budget_per_agent": capacity,
                    }
                )
                start_states = (
                    _flatten_navigation_states(reset_options)
                    if navigation_config_path
                    else ((edge[0], 0),)
                )
                for start_state in start_states:
                    setting = OptionSettingKey(
                        subtask_edge=edge,
                        communication_capacity=capacity,
                        start_state=start_state,
                    )
                    row = collect_statewise_calibration_row(
                        simulation.runner,
                        setting=setting,
                        seed=policy_seed,
                        n_eval_eps=n_calibration,
                        reset_options=reset_options,
                        record_replays=False,
                    )
                    calibration_rows.append(row)
                    initial_distribution = StateDistribution.singleton(start_state)
                    mock_artifact = LowLevelPolicyArtifact(
                        seed=policy_seed,
                        subtask_edge=edge,
                        communication_capacity=capacity,
                        initial_state_distribution=initial_distribution,
                        timestep=int(getattr(simulation.runner, "t_env", 0)),
                        checkpoint_path=join(artifact_root, "unused"),
                        config_hash="mock-unified-seed-v1",
                    )
                    save_option_policy_weights_artifact(
                        artifact_root,
                        mock_artifact,
                        {
                            "mock.success_rate": np.asarray(
                                [row.success_rate],
                                dtype=np.float32,
                            )
                        },
                    )
                    eval_rows.append(
                        {
                            "seed": policy_seed,
                            "hl_task": list(edge),
                            "hl_start_state": edge[0],
                            "start_state": list(start_state),
                            "msg_budget_per_agent": capacity,
                            "test_task_completed_mean": row.success_rate,
                            "test_n_episodes": len(row.outcomes),
                            "test_return_mean": 0.0,
                            "test_return_std": 0.0,
                            "test_ep_length_mean": 1.0,
                            "t_env": simulation.runner.t_env,
                        }
                    )

        save_calibration_manifest(
            artifact_root,
            policy_seed,
            [row for row in calibration_rows if row.seed == policy_seed],
            metadata={
                "epsilon_est": hierarchical_config.epsilon_est,
                "beta": hierarchical_config.beta,
                "m_est": mock_m_est,
                "n_calibration_episodes": n_calibration,
                "statewise_setting_count": mock_statewise_setting_count,
                "certificate_applicable": mock_calibration_is_certifiable,
            },
        )
        loaded_rows = read_calibration_manifest(artifact_root, policy_seed)
        if not loaded_rows:
            raise RuntimeError(
                f"Mock calibration reload failed for seed {policy_seed}."
            )
        mock_report_rows = [
            build_calibration_report_row(
                row,
                epsilon_est=hierarchical_config.epsilon_est,
                beta=hierarchical_config.beta,
                m_est=mock_m_est,
                statewise_setting_count=mock_statewise_setting_count,
            )
            for row in loaded_rows
        ]
        pd.DataFrame.from_records(mock_report_rows).to_csv(
            join(
                artifact_root,
                "option_calibration",
                f"seed_{policy_seed}",
                "calibration_report.csv",
            ),
            index=False,
        )
        loaded_option_artifacts = read_option_policy_manifest(
            artifact_root,
            policy_seed,
        )
        expected_mock_artifacts = sum(
            1 for row in calibration_rows if row.seed == policy_seed
        )
        if len(loaded_option_artifacts) != expected_mock_artifacts:
            raise RuntimeError(
                "Mock option-policy manifest reload did not return every "
                "(edge, capacity, start-state) setting."
            )

        plot_dir = join(artifact_root, "comms_eval")
        seed_plot_rows = [row for row in eval_rows if row["seed"] == policy_seed]
        seed_plot_df = pd.DataFrame.from_records(seed_plot_rows)
        mock_training_rows = []
        checkpoints = (
            hierarchical_config.mock_evaluation_times
            if len(hierarchical_config.mock_evaluation_times) >= 5
            else (20_000, 40_000, 60_000, 80_000, 100_000)
        )
        for edge in task_edges:
            edge_index = task_edges.index(edge)
            for capacity_index, capacity in enumerate(capacities):
                if navigation_config_path:
                    reset_options = _navigation_reset_options(
                        simulation.args,
                        edge,
                        capacity,
                    )
                    start_states = _flatten_navigation_states(reset_options)
                else:
                    start_states = ((edge[0], 0),)
                for start_index, start_state in enumerate(start_states):
                    for checkpoint_index, t_env in enumerate(checkpoints):
                        progress = checkpoint_index / max(1, len(checkpoints) - 1)
                        base_success = (
                            0.42
                            + 0.10 * (edge_index / max(1, len(task_edges) - 1))
                            + 0.18 * (capacity_index / max(1, len(capacities) - 1))
                            - 0.02 * (start_index / max(1, len(start_states) - 1))
                        )
                        rng = np.random.default_rng(
                            policy_seed * 100_000
                            + edge_index * 10_000
                            + capacity_index * 1_000
                            + start_index * 100
                            + checkpoint_index
                        )
                        learning_success = (
                            base_success
                            + progress * (0.96 - base_success)
                            + float(rng.normal(0.0, 0.015))
                        )
                        learning_success = float(np.clip(learning_success, 0.05, 0.98))
                        mock_training_rows.append(
                            {
                                "seed": policy_seed,
                                "hl_task": list(edge),
                                "hl_start_state": edge[0],
                                "start_state": list(start_state),
                                "msg_budget_per_agent": capacity,
                                "test_task_completed_mean": learning_success,
                                "test_n_episodes": 20,
                                "test_return_mean": learning_success,
                                "test_return_std": max(
                                    0.005,
                                    float(rng.normal(0.02, 0.005)),
                                ),
                                "test_ep_length_mean": 1.0,
                                "t_env": int(t_env),
                            }
                        )

        training_df = pd.DataFrame.from_records(mock_training_rows)
        training_df.to_csv(
            join(artifact_root, f"mock_training_eval_seed_{policy_seed}.csv"),
            index=False,
        )
        seed_plot_dir = join(plot_dir, f"seed_{policy_seed}")
        training_plot_dir = join(seed_plot_dir, "training")
        training_plot_paths = plot_context_evaluation(
            training_df,
            training_plot_dir,
        )
        _log_wandb_plot_paths(
            simulation.logger,
            training_plot_paths,
            int(simulation.runner.t_env),
            f"comms_eval_figs/seed_{policy_seed}/training",
        )
        if hasattr(simulation.logger, "log_table"):
            simulation.logger.log_table(
                key=f"mock_training_eval/seed_{policy_seed}",
                value=training_df,
                t=simulation.runner.t_env,
            )

        plot_context_evaluation(
            seed_plot_df,
            join(
                seed_plot_dir,
                f"final_t_env_{int(simulation.runner.t_env)}",
            ),
            info_str=f"Final evaluation at t_env={int(simulation.runner.t_env)}",
        )
        if hasattr(simulation.logger, "log_table"):
            simulation.logger.log_table(
                key=f"mock_low_level_eval/seed_{policy_seed}",
                value=seed_plot_df,
                t=simulation.runner.t_env,
            )

        frontier_results = []
        iteration_rows = []
        held_out_rows = []
        for pg in hierarchical_config.pg_values:

            def solve_policy(
                mixed_success_rates,
                threshold,
                goal_probability=pg,
                policy_seed=policy_seed,
            ):
                del threshold
                task_rows = [
                    {
                        "state": edge[0],
                        "next_state": edge[1],
                        "occupancy": 1.0,
                        "action_probability": 1.0,
                    }
                    for edge in task_edges
                ]
                selected_capacities = {}
                capacity_rows = []
                for edge in task_edges:
                    passing = [
                        (
                            float(mixed_success_rates[(edge, capacity)])
                            if (edge, capacity) in mixed_success_rates
                            else 0.0,
                            capacity,
                        )
                        for capacity in capacities
                    ]
                    _, selected_capacity = max(
                        passing,
                        key=lambda item: (item[0], -item[1]),
                    )
                    selected_capacities[edge] = selected_capacity
                    for capacity in capacities:
                        capacity_rows.append(
                            {
                                "state": edge[0],
                                "next_state": edge[1],
                                "msg_budget_per_agent": capacity,
                                "action_probability": (
                                    1.0
                                    if np.isclose(capacity, selected_capacity)
                                    else 0.0
                                ),
                            }
                        )
                return SN(
                    task_policy=pd.DataFrame.from_records(task_rows),
                    comms_budget_policy=pd.DataFrame.from_records(capacity_rows),
                    objective_value=float(sum(selected_capacities.values()))
                    / len(task_edges),
                    goal_reach_probability=goal_probability,
                )

            context_id = (
                hierarchical_config.contexts[0]
                if hierarchical_config.policy_scope.value == "per_context"
                and hierarchical_config.contexts
                else "mock-hierarchical"
            )
            context_key = ContextKey(
                context_id=context_id,
                policy_scope=hierarchical_config.policy_scope,
                high_level_seed=policy_seed,
            )
            result = iterative_high_level_synthesis(
                task_edges=task_edges,
                goal_states=goal_states,
                root_state=root_state,
                root_initial_distribution=root_initial_distribution,
                communication_capacities=tuple(capacities),
                calibration_rows=loaded_rows,
                goal_probability_spec=pg,
                epsilon_p=hierarchical_config.epsilon_p,
                max_iterations=hierarchical_config.max_iterations,
                context_key=context_key,
                cost_normalizer=max(1, len(task_edges)),
                solve_policy=solve_policy,
            )
            real_iteration_rows.extend(
                {
                    "seed": policy_seed,
                    "pg": pg,
                    "context_id": context_id,
                    "iteration": candidate.iteration,
                    "status": candidate.status.value,
                    "empirical_goal_probability": (
                        candidate.empirical_goal_probability
                    ),
                    "empirical_cost": candidate.empirical_cost,
                }
                for candidate in result.candidates
            )
            mixed_distribution_rows.extend(
                _candidate_mixed_distribution_rows(
                    seed=policy_seed,
                    pg=pg,
                    context_id=context_id,
                    candidates=result.candidates,
                )
            )
            iteration_rows.extend(
                {
                    "seed": policy_seed,
                    "pg": pg,
                    "iteration": candidate.iteration,
                    "status": candidate.status.value,
                    "empirical_goal_probability": (
                        candidate.empirical_goal_probability
                    ),
                    "empirical_cost": candidate.empirical_cost,
                }
                for candidate in result.candidates
            )
            selected = result.selected_candidate
            baseline_cost = float("nan")
            for fixed_capacity in capacities:
                task_action_probabilities = {}
                capacity_action_probabilities = {}
                if task_edges == ((0, 1), (0, 2), (1, 3), (2, 3), (3, 4)):
                    task_action_probabilities.update(
                        {
                            (0, 1): 0.5,
                            (0, 2): 0.5,
                        }
                    )
                    for edge in task_edges:
                        if edge not in {(0, 1), (0, 2)}:
                            task_action_probabilities[edge] = 1.0
                else:
                    for edge in task_edges:
                        task_action_probabilities[edge] = 1.0
                for edge in task_edges:
                    capacity_action_probabilities[
                        (edge[0], edge[1], fixed_capacity)
                    ] = 1.0
                propagated = propagate_initial_state_distributions(
                    task_edges=task_edges,
                    goal_states=goal_states,
                    root_state=root_state,
                    root_initial_distribution=root_initial_distribution,
                    task_action_probabilities=task_action_probabilities,
                    capacity_action_probabilities=capacity_action_probabilities,
                    communication_capacities=(fixed_capacity,),
                    calibration_rows=loaded_rows,
                    cost_normalizer=max(1, len(task_edges)),
                )
                if (
                    propagated.goal_probability
                    >= pg + hierarchical_config.epsilon_p - 1e-12
                ):
                    baseline_cost = (
                        propagated.expected_communication_cost
                        if np.isnan(baseline_cost)
                        else min(
                            baseline_cost,
                            propagated.expected_communication_cost,
                        )
                    )
            task_greedy_model, comms_greedy_model = greedy_project_baselines(
                task_edges=task_edges,
                goal_states=goal_states,
                root_state=root_state,
                root_initial_distribution=root_initial_distribution,
                communication_capacities=tuple(capacities),
                calibration_rows=loaded_rows,
                pg=pg,
                cost_normalizer=max(1, len(task_edges)),
            )
            ours_candidate = _best_ours_candidate(result)
            ours_outcome = _ours_outcome_label(
                (
                    float(ours_candidate.empirical_goal_probability)
                    if ours_candidate is not None
                    else None
                ),
                pg,
                hierarchical_config.epsilon_p,
                result.status.value,
            )
            frontier_results.append(
                {
                    "seed": policy_seed,
                    "pg": pg,
                    "context_id": context_id,
                    "status": result.status.value,
                    "ours_outcome": ours_outcome,
                    "ours_cost": (
                        ours_candidate.empirical_cost
                        if ours_candidate is not None
                        else np.nan
                    ),
                    "baseline_cost": baseline_cost,
                    "empirical_goal_probability": (
                        ours_candidate.empirical_goal_probability
                        if ours_candidate is not None
                        else np.nan
                    ),
                    "empirical_cost": (
                        selected.empirical_cost if selected is not None else np.nan
                    ),
                    "candidate_count": len(result.candidates),
                    "task_greedy_cost": (task_greedy_model.expected_communication_cost),
                    "comms_greedy_cost": (
                        comms_greedy_model.expected_communication_cost
                    ),
                    "task_greedy_success": task_greedy_model.goal_probability,
                    "comms_greedy_success": comms_greedy_model.goal_probability,
                }
            )
            if selected is None:
                held_out_rows.append(
                    {
                        "seed": policy_seed,
                        "pg": pg,
                        "context_id": context_id,
                        "status": result.status.value,
                        "n_episodes": hierarchical_config.held_out_episodes
                        or int(getattr(simulation.args, "test_nepisode", 20)),
                        "project_success_probability": float("nan"),
                        "empirical_cost": float("nan"),
                    }
                )
            if selected is not None:
                candidate_dir = join(
                    artifact_root,
                    f"context_{context_id}",
                    f"pg_{pg:.2f}",
                )
                makedirs(candidate_dir, exist_ok=True)
                candidate_manifest = {
                    "seed": policy_seed,
                    "pg": pg,
                    "status": selected.status.value,
                    "iteration": selected.iteration,
                    "empirical_goal_probability": (selected.empirical_goal_probability),
                    "empirical_cost": selected.empirical_cost,
                    "context_id": selected.context_key.context_id,
                    "policy_scope": selected.context_key.policy_scope.value,
                }
                with open(
                    join(candidate_dir, "candidate_manifest.json"),
                    "w",
                    encoding="utf-8",
                ) as manifest_file:
                    json.dump(candidate_manifest, manifest_file, indent=2)
                if selected.task_policy is not None:
                    selected.task_policy.to_csv(
                        join(candidate_dir, "task_policy.csv"),
                        index=False,
                    )
                if selected.comms_budget_policy is not None:
                    selected.comms_budget_policy.to_csv(
                        join(candidate_dir, "comms_budget_policy.csv"),
                        index=False,
                    )
                held_out_results, held_out_summaries = (
                    _evaluate_mock_candidate_held_out(
                        seed=policy_seed,
                        pg=pg,
                        candidate=selected,
                        context_id=context_id,
                        task_edges=task_edges,
                        capacities=tuple(capacities),
                        calibration_rows=tuple(loaded_rows),
                        root_state=root_state,
                        goal_states=goal_states,
                        n_episodes=hierarchical_config.held_out_episodes
                        or int(getattr(simulation.args, "test_nepisode", 20)),
                    )
                )
                pd.DataFrame.from_records(
                    [
                        {
                            "seed": result.row_key.low_level_seed,
                            "pg": pg,
                            "context_id": result.row_key.context_id,
                            "edge": list(result.row_key.subtask_edge),
                            "communication_capacity": (
                                result.row_key.communication_capacity
                            ),
                            "start_state": list(result.row_key.start_state),
                            "episode_index": result.row_key.episode_index,
                            "project_success": result.project_success,
                            "communication_cost": result.communication_cost,
                            "successful_terminal_state": (
                                list(result.successful_terminal_state)
                                if result.successful_terminal_state is not None
                                else None
                            ),
                        }
                        for result in held_out_results
                    ]
                ).to_csv(
                    join(candidate_dir, "held_out_episode_results.csv"),
                    index=False,
                )
                pd.DataFrame.from_records(held_out_summaries).to_csv(
                    join(candidate_dir, "held_out_results.csv"),
                    index=False,
                )
                held_out_success = (
                    float(held_out_summaries[0]["project_success_probability"])
                    if held_out_summaries
                    else float("nan")
                )
                held_out_rows.append(
                    {
                        "seed": policy_seed,
                        "pg": pg,
                        "context_id": context_id,
                        "status": selected.status.value,
                        "n_episodes": hierarchical_config.held_out_episodes
                        or int(getattr(simulation.args, "test_nepisode", 20)),
                        "project_success_probability": held_out_success,
                        "empirical_cost": selected.empirical_cost,
                    }
                )

        if held_out_rows:
            held_out_df = pd.DataFrame.from_records(held_out_rows)
            held_out_dir = join(artifact_root, f"seed_{policy_seed}")
            makedirs(held_out_dir, exist_ok=True)
            held_out_df.to_csv(
                join(held_out_dir, "held_out_results.csv"),
                index=False,
            )

        frontier_df = pd.DataFrame.from_records(frontier_results)
        frontier_df.to_csv(join(artifact_root, "pg_frontier.csv"), index=False)
        if iteration_rows:
            iteration_df = pd.DataFrame.from_records(iteration_rows)
            iteration_paths = plot_pg_iteration_verification(
                iteration_df,
                join(artifact_root, "high_level"),
            )
            _log_wandb_plot_paths(
                simulation.logger,
                iteration_paths,
                int(simulation.runner.t_env),
                f"high_level_figs/seed_{policy_seed}/pg_iterations",
            )
        if mixed_distribution_rows:
            mixed_distribution_df = pd.DataFrame.from_records(mixed_distribution_rows)
            mixed_paths = plot_mixed_initial_distributions(
                mixed_distribution_df,
                join(artifact_root, "high_level"),
            )
            _log_wandb_plot_paths(
                simulation.logger,
                mixed_paths,
                int(simulation.runner.t_env),
                f"high_level_figs/seed_{policy_seed}/mixed_initial_distributions",
            )
            _log_wandb_table(
                simulation.logger,
                f"high_level_tables/mixed_initial_distributions/seed_{policy_seed}",
                mixed_distribution_df,
                int(simulation.runner.t_env),
            )
        plot_df = frontier_df.drop(
            columns=["empirical_cost", "_empirical_cost_unused"],
            errors="ignore",
        )
        frontier_paths = plot_success_vs_cost_frontier(
            plot_df,
            join(artifact_root, "high_level"),
            epsilon_p=hierarchical_config.epsilon_p,
        )
        _log_wandb_plot_paths(
            simulation.logger,
            frontier_paths,
            int(simulation.runner.t_env),
            f"high_level_figs/seed_{policy_seed}/success_vs_cost",
        )
        if hasattr(simulation.logger, "log_table"):
            simulation.logger.log_table(
                key=f"mock_hierarchical_frontier/seed_{policy_seed}",
                value=frontier_df,
                t=simulation.runner.t_env,
            )

    summary = {
        "status": "mock_unified_runner_completed",
        "artifact_root": artifact_root,
        "seed": int(simulation.args.seed),
        "calibration_manifest_count": len(calibration_rows),
        "pg_values": list(hierarchical_config.pg_values),
        "n_calibration_episodes": n_calibration,
        "m_est_theoretical": mock_m_est,
        "finite_data_certificate_applicable": mock_calibration_is_certifiable,
    }
    with open(
        join(artifact_root, "mock_unified_summary.json"), "w", encoding="utf-8"
    ) as summary_file:
        json.dump(summary, summary_file, indent=2)
    if hasattr(simulation.logger, "log_table"):
        simulation.logger.log_table(
            key="mock_unified_summary",
            value=pd.DataFrame.from_records([summary]),
            t=simulation.runner.t_env,
        )
    simulation.logger.info(
        f"Mock unified runner completed; wrote results to {artifact_root}",
        log_header=True,
    )
    return summary


def solve_mixed_project_policy(*args, **kwargs):
    """Public compatibility solver for run-module patching."""
    try:
        import src.simulation.run as public_run

        public_solver = getattr(public_run, "solve_mixed_project_policy", None)
        if callable(public_solver) and public_solver is not solve_mixed_project_policy:
            return public_solver(*args, **kwargs)
    except (AttributeError, ImportError):
        pass
    return _solve_mixed_project_policy(*args, **kwargs)


class UnifiedHierarchicalSeedRunner:
    """One-seed unified hierarchical runner for mock or real options."""

    def __init__(self, simulation) -> None:
        self.simulation = simulation
        self.args = simulation.args
        self.runner = simulation.runner
        self.logger = simulation.logger

    def run(self, hierarchical_config, artifact_root: str) -> dict:
        if (
            hierarchical_config.low_level_policy_strategy
            == LowLevelPolicyStrategy.PER_COMMS_LEVEL
            and hierarchical_config.per_comms_level_workers is None
        ):
            hierarchical_config = dataclass_replace(
                hierarchical_config,
                per_comms_level_workers=len(self._capacities(self.args)),
            )
        makedirs(artifact_root, exist_ok=True)
        config_path = join(artifact_root, "hierarchical_config.json")
        with open(config_path, "w", encoding="utf-8") as config_file:
            json.dump(hierarchical_config.to_dict(), config_file, indent=2)

        mock_low_level = getattr(self.args, "env", "") == "mock-hierarchical-v0"
        if isinstance(getattr(self.args, "env_args", None), dict):
            mock_low_level = mock_low_level or bool(
                self.args.env_args.get("mock_low_level", False)
            )
        if mock_low_level:
            return run_mock_seed(
                self.simulation,
                hierarchical_config,
                artifact_root,
            )
        return self.run_real_seed(hierarchical_config, artifact_root)

    @staticmethod
    def _capacities(args) -> list[float]:
        value = getattr(args, "msg_budget_per_agent", None)
        if value is None:
            value = [max(0, int(getattr(args, "n_agents", 2)) - 1)]
        if isinstance(value, (int, float, np.integer, np.floating)):
            return [float(value)]
        if isinstance(value, str):
            value = value.strip("[]").replace(",", " ").split()
        values = [float(item) for item in value]
        if not values:
            raise ValueError(
                "Unified hierarchical runner requires communication capacities."
            )
        if len(set(values)) != len(values):
            raise ValueError("Communication capacities must be unique.")
        return values

    def write_run_phase_manifest(
        self,
        artifact_root: str,
        policy_seed: int,
        phase: str,
        details: dict | None = None,
    ) -> str:
        """Write one phase record for a seed-isolated unified run."""
        seed_root = join(artifact_root, f"seed_{policy_seed}")
        makedirs(seed_root, exist_ok=True)
        manifest_path = join(seed_root, "run_phase.json")
        payload = {
            "seed": int(policy_seed),
            "phase": phase,
            "details": details or {},
        }
        with open(manifest_path, "w", encoding="utf-8") as manifest_file:
            json.dump(payload, manifest_file, indent=2)
        return manifest_path

    def train_shared_conditional_policy(
        self,
        hierarchical_config,
        artifact_root: str,
        policy_seed: int,
        task_edges: tuple[tuple[int, int], ...],
        capacities: list[float],
        n_calibration: int,
        *,
        condition_on_msg_budget: bool = True,
        unique_policy_per_msg_budget: bool = False,
        policy_config_hash: str = SHARED_CONDITIONAL_POLICY_CONFIG_HASH,
        run_phase: str = "shared_conditional_policy_frozen",
        wandb_key_suffix: str = "",
    ) -> tuple[list[CalibrationRow], dict]:
        """Train one policy across the supplied task/capacity/start contexts."""
        if unique_policy_per_msg_budget and len(capacities) != 1:
            raise ValueError(
                "A fixed-budget policy must be trained with exactly one capacity."
            )
        makedirs(artifact_root, exist_ok=True)
        original_context = (
            self.args,
            self.runner,
            getattr(self.simulation, "buffer", None),
            getattr(self.simulation, "learner", None),
            getattr(self.simulation, "n_eval_eps", None),
        )
        candidate_args = SN(**vars(self.args))
        candidate_args.env_args = deepcopy(self.args.env_args)
        if not hasattr(candidate_args, "batch_size"):
            candidate_args.batch_size = 32
        candidate_args.env_args["seed"] = policy_seed
        candidate_args.seed = policy_seed
        candidate_args.save_model = bool(getattr(self.args, "save_model", False))
        candidate_args.unique_policy_per_msg_budget = unique_policy_per_msg_budget
        candidate_args.condition_on_msg_budget = condition_on_msg_budget
        candidate_args.condition_on_subtask = True
        candidate_args.subtask_contexts = [[edge[0], edge[1]] for edge in task_edges]
        candidate_args.msg_budget_per_agent = [int(capacity) for capacity in capacities]
        candidate_args.env_args["msg_budget_per_agent"] = [
            int(capacity) for capacity in capacities
        ]

        shared_options = []
        for edge in task_edges:
            reset_options = _navigation_reset_options(
                candidate_args,
                edge,
                capacities[0],
            )
            start_states = _flatten_navigation_states(reset_options)
            for start_state in start_states:
                shared_options.append((edge, start_state, reset_options))

        rng = np.random.default_rng(policy_seed)
        numpy_state = np.random.get_state()
        torch_state = th.random.get_rng_state()
        cuda_states = th.cuda.get_rng_state_all() if th.cuda.is_available() else None
        candidate_runner = None
        try:
            np.random.seed(policy_seed)
            th.manual_seed(policy_seed)
            self.args = candidate_args
            self.args, self.runner, buffer, learner = build_sim(
                candidate_args,
                self.logger,
            )
            candidate_runner = self.runner
            if unique_policy_per_msg_budget:
                candidate_runner.mac.msg_budget_per_agent = int(capacities[0])
            self.simulation.buffer = buffer
            self.simulation.learner = learner
            self.simulation.n_eval_eps = max(
                1,
                candidate_args.test_nepisode // candidate_runner.batch_size,
            )
            self._shared_candidate_runner = candidate_runner
            self._shared_candidate_args = candidate_args
            resume_mode = hierarchical_config.resume.value
            resume_artifact_root = getattr(
                candidate_args,
                "resume_artifact_root",
                None,
            )
            if resume_mode != "none" and not unique_policy_per_msg_budget:
                raise ValueError(
                    "Training resume is currently supported only for "
                    "per-communication-level policies."
                )
            if resume_mode != "none" and not resume_artifact_root:
                raise ValueError(
                    "Resuming per-communication-level training requires "
                    "resume_artifact_root."
                )
            if resume_mode == "none" and resume_artifact_root:
                raise ValueError(
                    "resume_artifact_root requires hierarchical.resume to be "
                    "latest or specific_timestep."
                )
            if resume_mode != "none" and not candidate_args.save_model:
                raise ValueError(
                    "Resuming per-communication-level training requires "
                    "save_model=True."
                )
            resume_config_hash = _per_comms_resume_config_hash(
                candidate_args,
                task_edges,
                capacities[0],
                policy_seed,
                shared_options,
            )
            resume_timestep = 0
            if resume_mode != "none":
                resume_timestep = _load_per_comms_resume_checkpoint(
                    learner=learner,
                    runner=candidate_runner,
                    source_root=str(resume_artifact_root),
                    budget_token=per_comms_level_policy_config_hash(
                        capacities[0]
                    ).removeprefix(PER_COMMS_LEVEL_POLICY_CONFIG_PREFIX),
                    resume_mode=resume_mode,
                    resume_timestep=hierarchical_config.resume_timestep,
                    policy_seed=policy_seed,
                    capacity=capacities[0],
                    policy_config_hash=policy_config_hash,
                    resume_config_hash=resume_config_hash,
                )
                if int(candidate_args.t_max) <= resume_timestep:
                    raise ValueError(
                        f"t_max={candidate_args.t_max} must be greater than "
                        f"the resumed checkpoint timestep {resume_timestep}."
                    )

            def save_resume_checkpoint(timestep: int) -> None:
                if not candidate_args.save_model or not unique_policy_per_msg_budget:
                    return
                _save_per_comms_resume_checkpoint(
                    learner=learner,
                    budget_root=artifact_root,
                    timestep=timestep,
                    policy_seed=policy_seed,
                    capacity=capacities[0],
                    policy_config_hash=policy_config_hash,
                    resume_config_hash=resume_config_hash,
                )

            training_eval_rows = []
            training_context_rows = []
            training_context_counts = defaultdict(int)
            context_window_start_t = resume_timestep
            test_interval = int(getattr(candidate_args, "test_interval", 0) or 0)
            next_test_t = (
                (resume_timestep // test_interval + 1) * test_interval
                if test_interval > 0
                else None
            )
            last_training_eval_t = None
            model_save_time = resume_timestep
            model_save_interval = int(
                getattr(candidate_args, "save_model_interval", 0) or 0
            )

            def flush_training_context_samples(checkpoint_t: int) -> None:
                nonlocal context_window_start_t
                window_rows = []
                for (edge, capacity, start_state), n_episodes in sorted(
                    training_context_counts.items()
                ):
                    window_rows.append(
                        {
                            "seed": policy_seed,
                            "window_start_t_env": context_window_start_t,
                            "t_env": checkpoint_t,
                            "hl_task": list(edge),
                            "msg_budget_per_agent": capacity,
                            "start_state": [list(position) for position in start_state],
                            "n_training_episodes": n_episodes,
                        }
                    )
                training_context_counts.clear()
                context_window_start_t = checkpoint_t
                if window_rows:
                    training_context_rows.extend(window_rows)
                    _log_wandb_table(
                        self.logger,
                        f"comms_training_context_samples/seed_{policy_seed}{wandb_key_suffix}",
                        pd.DataFrame.from_records(window_rows),
                        checkpoint_t,
                    )

            def evaluate_training_checkpoint() -> None:
                nonlocal last_training_eval_t
                checkpoint_t = int(candidate_runner.t_env)
                flush_training_context_samples(checkpoint_t)
                checkpoint_rows = []
                n_eval_eps = int(candidate_args.test_nepisode)
                for subtask_idx, edge in enumerate(task_edges):
                    for capacity in capacities:
                        reset_options = _navigation_reset_options(
                            candidate_args,
                            edge,
                            capacity,
                        )
                        evaluation_metrics = collect_context_evaluation_metrics(
                            candidate_runner,
                            reset_options=reset_options,
                            communication_capacity=capacity,
                            n_eval_eps=n_eval_eps,
                        )
                        capacity_suffix = _comms_level_wandb_suffix(capacity)
                        logger_metric_suffix = getattr(
                            self.logger,
                            "metric_suffix",
                            "",
                        )
                        key_capacity_suffix = (
                            ""
                            if logger_metric_suffix.endswith(capacity_suffix)
                            else capacity_suffix
                        )
                        context_suffix = (
                            f"/subtask_{edge[0]}_to_{edge[1]}{key_capacity_suffix}"
                        )
                        log_stat = getattr(self.logger, "log_stat", None)
                        if callable(log_stat):
                            for metric_key, value in evaluation_metrics.items():
                                log_stat(
                                    f"{metric_key}{context_suffix}",
                                    float(value),
                                    checkpoint_t,
                                )
                        record_context_replays(
                            candidate_runner,
                            reset_options=reset_options,
                            subtask_edge=edge,
                            communication_capacity=capacity,
                            n_replays=int(
                                getattr(candidate_args, "n_test_replays_save", 0)
                            ),
                            t_env=checkpoint_t,
                        )
                        checkpoint_rows.append(
                            {
                                "seed": policy_seed,
                                "hl_task": list(edge),
                                "hl_start_state": edge[0],
                                "subtask_idx": subtask_idx,
                                "msg_budget_per_agent": capacity,
                                "t_env": checkpoint_t,
                                **evaluation_metrics,
                            }
                        )

                training_eval_rows.extend(checkpoint_rows)
                log_stat = getattr(self.logger, "log_stat", None)
                if callable(log_stat):
                    capacity_metrics = aggregate_eval_context_rows(
                        pd.DataFrame.from_records(checkpoint_rows),
                        ["msg_budget_per_agent"],
                    )
                    logger_metric_suffix = (
                        getattr(self.logger, "metric_suffix", "") or ""
                    )
                    for row in capacity_metrics.to_dict("records"):
                        capacity_suffix = _comms_level_wandb_suffix(
                            row["msg_budget_per_agent"]
                        )
                        key_capacity_suffix = (
                            ""
                            if logger_metric_suffix.endswith(capacity_suffix)
                            else capacity_suffix
                        )
                        for metric_key, value in row.items():
                            if not metric_key.startswith("test_") or pd.isna(value):
                                continue
                            numeric_value = float(value)
                            if np.isfinite(numeric_value):
                                log_stat(
                                    f"{metric_key}{key_capacity_suffix}",
                                    numeric_value,
                                    checkpoint_t,
                                )
                checkpoint_df = pd.DataFrame.from_records(training_eval_rows)
                checkpoint_dir = join(
                    artifact_root,
                    "comms_eval",
                    f"seed_{policy_seed}",
                    "training",
                    f"t_env_{checkpoint_t}",
                )
                training_plot_paths = plot_context_evaluation(
                    checkpoint_df,
                    checkpoint_dir,
                )
                if not wandb_key_suffix:
                    _log_wandb_plot_paths(
                        self.logger,
                        training_plot_paths,
                        checkpoint_t,
                        f"comms_eval_figs/seed_{policy_seed}/training",
                    )
                _log_wandb_table(
                    self.logger,
                    f"comms_eval_tables/seed_{policy_seed}/training{wandb_key_suffix}",
                    pd.DataFrame.from_records(checkpoint_rows),
                    checkpoint_t,
                )
                last_training_eval_t = checkpoint_t

            while candidate_runner.t_env <= candidate_args.t_max:
                batch_reset_options = _sample_mixed_navigation_reset_options(
                    candidate_args,
                    task_edges,
                    capacities,
                    candidate_runner.batch_size,
                    rng,
                    t_env=candidate_runner.t_env,
                    t_max=int(candidate_args.t_max),
                )
                for options in batch_reset_options:
                    init_state_dist = options["navigation_init_state_dist"]
                    states = init_state_dist.get("states", [])
                    if len(states) != 1:
                        raise ValueError(
                            "Training reset options must identify exactly one "
                            "initial joint state per episode."
                        )
                    edge = tuple(int(value) for value in options["hl_task"])
                    start_state = tuple(
                        tuple(int(value) for value in position)
                        for position in states[0]
                    )
                    training_context_counts[
                        (
                            edge,
                            float(options["msg_budget_per_agent"]),
                            start_state,
                        )
                    ] += 1
                reset_options = (
                    batch_reset_options[0]
                    if candidate_runner.batch_size == 1
                    else batch_reset_options
                )

                result = candidate_runner.run(
                    test_mode=False,
                    reset_options=reset_options,
                )
                episode_batch = result["batch"] if isinstance(result, dict) else result
                buffer.insert_episode_batch(episode_batch)

                train_replay_updates(
                    buffer,
                    learner,
                    candidate_args,
                    n_updates=episode_batch.batch_size,
                    t_env=candidate_runner.t_env,
                    episode_num=0,
                )

                if (
                    candidate_args.save_model
                    and candidate_runner.t_env - model_save_time >= model_save_interval
                ):
                    simulation_args = self.simulation.args
                    simulation_runner = self.simulation.runner
                    self.simulation.args = candidate_args
                    self.simulation.runner = candidate_runner
                    try:
                        self.simulation.save()
                    finally:
                        self.simulation.args = simulation_args
                        self.simulation.runner = simulation_runner
                    model_save_time = candidate_runner.t_env
                    save_resume_checkpoint(int(candidate_runner.t_env))

                if next_test_t is not None and candidate_runner.t_env >= next_test_t:
                    evaluate_training_checkpoint()
                    next_test_t = (
                        candidate_runner.t_env // test_interval + 1
                    ) * test_interval

            final_training_t = int(candidate_runner.t_env)
            save_resume_checkpoint(final_training_t)
            if test_interval > 0 and last_training_eval_t != final_training_t:
                evaluate_training_checkpoint()
            elif training_context_counts:
                flush_training_context_samples(final_training_t)
            if training_eval_rows:
                pd.DataFrame.from_records(training_eval_rows).to_csv(
                    join(
                        artifact_root,
                        f"training_checkpoint_eval_seed_{policy_seed}.csv",
                    ),
                    index=False,
                )
            if training_context_rows:
                pd.DataFrame.from_records(training_context_rows).to_csv(
                    join(
                        artifact_root,
                        f"training_context_samples_seed_{policy_seed}.csv",
                    ),
                    index=False,
                )

            policy_weights = {
                key: (
                    value.detach().cpu().clone() if hasattr(value, "detach") else value
                )
                for key, value in candidate_runner.mac.agent.state_dict().items()
            }
            shared_policy_bank = {}
            calibration_rows = []
            for edge, start_state, _ in shared_options:
                for capacity in capacities:
                    reset_options = _navigation_reset_options(
                        candidate_args,
                        edge,
                        capacity,
                    )
                    setting = OptionSettingKey(
                        subtask_edge=edge,
                        communication_capacity=capacity,
                        start_state=start_state,
                    )
                    calibration_row = collect_statewise_calibration_row(
                        candidate_runner,
                        setting=setting,
                        seed=policy_seed,
                        n_eval_eps=n_calibration,
                        reset_options=reset_options,
                        record_replays=False,
                    )
                    calibration_rows.append(calibration_row)
                    shared_policy_bank[
                        (
                            edge[0],
                            edge[1],
                            capacity,
                            start_state,
                            policy_seed,
                        )
                    ] = policy_weights
            real_evaluation_rows = [
                {
                    "seed": policy_seed,
                    "hl_task": list(row.setting.subtask_edge),
                    "hl_start_state": row.setting.subtask_edge[0],
                    "start_state": list(row.setting.start_state),
                    "msg_budget_per_agent": row.setting.communication_capacity,
                    "test_task_completed_mean": row.success_rate,
                    "test_n_episodes": len(row.outcomes),
                    "test_return_mean": row.success_rate,
                    "test_return_std": 0.0,
                    "test_ep_length_mean": float(
                        getattr(candidate_args, "max_episode_steps", 15)
                    ),
                    "t_env": int(getattr(candidate_runner, "t_env", 0)),
                }
                for row in calibration_rows
            ]
            pd.DataFrame.from_records(real_evaluation_rows).to_csv(
                join(
                    artifact_root,
                    f"final_context_evaluation_seed_{policy_seed}.csv",
                ),
                index=False,
            )
            real_evaluation_df = pd.DataFrame.from_records(real_evaluation_rows)
            comms_eval_dir = join(artifact_root, "comms_eval")
            final_t_env = int(candidate_runner.t_env)
            final_plot_dir = join(
                comms_eval_dir,
                f"seed_{policy_seed}",
                f"final_t_env_{final_t_env}",
            )
            task_completion_plot_paths = plot_task_completion_by_subtask(
                real_evaluation_df.drop(columns=["seed"]),
                final_plot_dir,
                info_str=f"Final evaluation at t_env={final_t_env}",
            )
            selected_replay_settings = _record_selected_calibration_replays(
                candidate_runner,
                setting_rows=calibration_rows,
                reset_option_builder=lambda setting: _navigation_reset_options(
                    candidate_args,
                    setting.subtask_edge,
                    setting.communication_capacity,
                ),
                max_settings=6,
                n_replays=int(getattr(candidate_args, "n_test_replays_save", 2)),
            )
            pd.DataFrame.from_records(
                [
                    {
                        "subtask_edge": list(setting.subtask_edge),
                        "communication_capacity": setting.communication_capacity,
                        "start_state": list(setting.start_state),
                        "n_replays": int(
                            getattr(candidate_args, "n_test_replays_save", 2)
                        ),
                    }
                    for setting in selected_replay_settings
                ]
            ).to_csv(
                join(
                    artifact_root,
                    f"selected_calibration_replays_seed_{policy_seed}.csv",
                ),
                index=False,
            )
            shared_candidate_runner = getattr(
                self,
                "_shared_candidate_runner",
                None,
            )
            t_env = int(
                getattr(
                    shared_candidate_runner,
                    "t_env",
                    getattr(self.runner, "t_env", 0),
                )
            )
            _log_wandb_table(
                self.logger,
                f"comms_eval_tables/seed_{policy_seed}/final/context_evaluation"
                f"{wandb_key_suffix}",
                real_evaluation_df,
                t_env,
            )
            if not wandb_key_suffix:
                _log_wandb_plot_paths(
                    self.logger,
                    task_completion_plot_paths,
                    t_env,
                    f"comms_eval_figs/seed_{policy_seed}/final",
                )
        finally:
            (
                self.args,
                self.runner,
                self.simulation.buffer,
                self.simulation.learner,
                self.simulation.n_eval_eps,
            ) = original_context
            np.random.set_state(numpy_state)
            th.random.set_rng_state(torch_state)
            if cuda_states is not None:
                th.cuda.set_rng_state_all(cuda_states)

        shared_policy_artifacts = [
            LowLevelPolicyArtifact(
                seed=policy_seed,
                subtask_edge=edge,
                communication_capacity=capacity,
                initial_state_distribution=StateDistribution.singleton(start_state),
                timestep=int(getattr(candidate_runner, "t_env", 0)),
                checkpoint_path=join(artifact_root, "unused"),
                config_hash=policy_config_hash,
            )
            for edge, start_state, _ in shared_options
            for capacity in capacities
        ]
        save_shared_option_policy_weights_artifacts(
            artifact_root,
            shared_policy_artifacts,
            policy_weights,
        )

        save_calibration_manifest(
            artifact_root,
            policy_seed,
            calibration_rows,
        )
        self.write_run_phase_manifest(
            artifact_root,
            policy_seed,
            run_phase,
            {
                "n_calibration_episodes": n_calibration,
                "n_settings": len(calibration_rows),
                "t_max": int(candidate_args.t_max),
                "parallel_calibration_batch_size": int(
                    getattr(candidate_runner, "batch_size", 1)
                ),
                "n_calibration_episode_calls": (
                    -(
                        -n_calibration
                        // max(
                            1,
                            int(getattr(candidate_runner, "batch_size", 1)),
                        )
                    )
                    * len(calibration_rows)
                ),
                "n_calibration_episodes_per_setting": n_calibration,
                "n_statewise_settings": len(calibration_rows),
                "n_total_calibration_episodes": (n_calibration * len(calibration_rows)),
                "n_replay_episodes_per_setting": (
                    int(
                        getattr(
                            candidate_args,
                            "n_test_replays_save",
                            0,
                        )
                    )
                    if getattr(
                        candidate_args,
                        "save_test_replays",
                        False,
                    )
                    else 0
                ),
                "n_total_recorded_replays": (
                    int(
                        getattr(
                            candidate_args,
                            "n_test_replays_save",
                            0,
                        )
                    )
                    * len(calibration_rows)
                    if getattr(
                        candidate_args,
                        "save_test_replays",
                        False,
                    )
                    else 0
                ),
                "held_out_episodes": (
                    hierarchical_config.held_out_episodes
                    or int(getattr(candidate_args, "test_nepisode", 20))
                ),
                "n_held_out_policy_evaluations": (
                    (
                        hierarchical_config.held_out_episodes
                        or int(getattr(candidate_args, "test_nepisode", 20))
                    )
                    * len(hierarchical_config.pg_values)
                ),
            },
        )
        return calibration_rows, shared_policy_bank

    def _train_per_comms_level_policies_in_processes(
        self,
        hierarchical_config,
        artifact_root: str,
        policy_seed: int,
        task_edges: tuple[tuple[int, int], ...],
        capacities: list[float],
        n_calibration: int,
    ) -> tuple[list[CalibrationRow], list[LowLevelPolicyArtifact], list[str]]:
        execution_id = uuid4().hex
        args_config = deepcopy(vars(self.args))
        args_config["use_wandb"] = False
        wandb_config = None
        if getattr(self.logger, "use_wandb", False):
            wandb_run = self.logger.wandb
            wandb_config = {
                key: getattr(wandb_run, key)
                for key in ("entity", "project", "id", "name")
            }
        payloads = []
        for capacity in capacities:
            config_hash = per_comms_level_policy_config_hash(capacity)
            budget_token = config_hash.removeprefix(
                PER_COMMS_LEVEL_POLICY_CONFIG_PREFIX
            )
            budget_root = join(
                artifact_root,
                "per_comms_level",
                f"budget_{budget_token}",
            )
            status_path = Path(budget_root) / "worker_status.json"
            payload = {
                "args_config": args_config,
                "hierarchical_config": hierarchical_config.to_dict(),
                "budget_root": budget_root,
                "policy_seed": policy_seed,
                "task_edges": task_edges,
                "capacity": float(capacity),
                "n_calibration": n_calibration,
                "policy_config_hash": config_hash,
                "budget_token": budget_token,
                "execution_id": execution_id,
                "wandb_config": wandb_config,
            }
            _write_budget_worker_status(
                budget_root,
                {
                    "status": "running",
                    "seed": int(policy_seed),
                    "capacity": float(capacity),
                    "config_hash": config_hash,
                    "execution_id": execution_id,
                },
            )
            payloads.append(payload)

        worker_limit = hierarchical_config.resolve_per_comms_level_workers(
            len(payloads)
        )
        self.logger.info(
            "Starting isolated per-communication-level policy workers: "
            f"{len(payloads)} budgets, max_workers={worker_limit}."
        )
        failures = []
        with ProcessPoolExecutor(
            max_workers=worker_limit,
            mp_context=mp.get_context("spawn"),
        ) as executor:
            future_capacities = {
                executor.submit(_train_per_comms_level_policy_worker, payload): (
                    payload["capacity"],
                    payload["budget_root"],
                )
                for payload in payloads
            }
            worker_results = {}
            for future in as_completed(future_capacities):
                capacity, budget_root = future_capacities[future]
                try:
                    result = future.result()
                except Exception as exc:  # noqa: BLE001 - report worker exit to parent.
                    failures.append(
                        f"budget {capacity:g}: worker process raised "
                        f"{type(exc).__name__}: {exc}"
                    )
                    continue
                if result.get("status") != "completed":
                    failures.append(
                        f"budget {capacity:g}: {result.get('error_type', 'worker failed')}: "
                        f"{result.get('error', 'unknown worker error')}\n"
                        f"{result.get('traceback', '')}"
                    )
                    continue
                worker_results[capacity] = (result, budget_root)

        if failures:
            raise RuntimeError(
                "Per-communication-level policy training failed; high-level "
                "synthesis was not started:\n" + "\n".join(failures)
            )

        calibration_rows = []
        option_artifacts = []
        training_roots = []
        for capacity in capacities:
            result, budget_root = worker_results[float(capacity)]
            training_roots.append(budget_root)
            status_path = Path(budget_root) / "worker_status.json"
            if not status_path.is_file():
                raise FileNotFoundError(
                    f"Budget {capacity:g} worker did not write {status_path}."
                )
            saved_status = json.loads(status_path.read_text(encoding="utf-8"))
            expected_hash = per_comms_level_policy_config_hash(capacity)
            if (
                saved_status.get("status") != "completed"
                or saved_status.get("execution_id") != execution_id
                or int(saved_status.get("seed", -1)) != int(policy_seed)
                or not np.isclose(
                    float(saved_status.get("capacity", float("nan"))),
                    float(capacity),
                )
                or saved_status.get("config_hash") != expected_hash
                or result != saved_status
            ):
                raise ValueError(
                    f"Budget {capacity:g} worker completion record is stale or "
                    "does not match the requested seed/configuration."
                )

            budget_rows = list(read_calibration_manifest(budget_root, policy_seed))
            expected_settings = set()
            for edge in task_edges:
                reset_options = _navigation_reset_options(
                    self.args,
                    edge,
                    capacity,
                )
                expected_settings.update(
                    OptionSettingKey(
                        subtask_edge=edge,
                        communication_capacity=float(capacity),
                        start_state=start_state,
                    )
                    for start_state in _flatten_navigation_states(reset_options)
                )
            observed_settings = {row.setting for row in budget_rows}
            if (
                len(observed_settings) != len(budget_rows)
                or observed_settings != expected_settings
                or any(len(row.outcomes) != n_calibration for row in budget_rows)
            ):
                raise ValueError(
                    f"Budget {capacity:g} calibration manifest is incomplete or "
                    "contains duplicate/unexpected settings."
                )
            if len(budget_rows) != int(result.get("n_calibration_rows", -1)):
                raise ValueError(
                    f"Budget {capacity:g} calibration manifest count does not "
                    "match its worker completion record."
                )

            budget_artifacts = list(
                read_option_policy_manifest(budget_root, policy_seed)
            )
            artifact_settings = set()
            artifact_keys = set()
            for artifact in budget_artifacts:
                distribution = artifact.initial_state_distribution
                if (
                    artifact.seed != int(policy_seed)
                    or artifact.config_hash != expected_hash
                    or not np.isclose(
                        artifact.communication_capacity,
                        float(capacity),
                    )
                    or len(distribution.states) != 1
                    or len(distribution.probabilities) != 1
                    or not np.isclose(distribution.probabilities[0], 1.0)
                ):
                    raise ValueError(
                        f"Budget {capacity:g} manifest contains a mismatched "
                        "policy artifact."
                    )
                setting = OptionSettingKey(
                    subtask_edge=artifact.subtask_edge,
                    communication_capacity=float(capacity),
                    start_state=distribution.states[0],
                )
                artifact_key = (setting, artifact.timestep)
                if setting not in expected_settings:
                    raise ValueError(
                        f"Budget {capacity:g} manifest contains unexpected "
                        f"setting {setting}."
                    )
                if artifact_key in artifact_keys:
                    raise ValueError(
                        f"Budget {capacity:g} manifest contains a duplicate "
                        f"checkpoint for {setting} at t={artifact.timestep}."
                    )
                if not (Path(artifact.checkpoint_path) / "weights.th").is_file():
                    raise FileNotFoundError(
                        f"Budget {capacity:g} policy weights are missing: "
                        f"{artifact.checkpoint_path}"
                    )
                artifact_keys.add(artifact_key)
                artifact_settings.add(setting)
            if artifact_settings != expected_settings:
                raise ValueError(
                    f"Budget {capacity:g} policy manifest is incomplete: "
                    f"missing {len(expected_settings - artifact_settings)} settings."
                )
            if len(budget_artifacts) != int(result.get("n_option_artifacts", -1)):
                raise ValueError(
                    f"Budget {capacity:g} policy artifact count does not match "
                    "its worker completion record."
                )
            calibration_rows.extend(budget_rows)
            option_artifacts.extend(budget_artifacts)

        return calibration_rows, option_artifacts, training_roots

    def train_per_comms_level_policies(
        self,
        hierarchical_config,
        artifact_root: str,
        policy_seed: int,
        task_edges: tuple[tuple[int, int], ...],
        capacities: list[float],
        n_calibration: int,
    ) -> tuple[list[CalibrationRow], dict]:
        """Train a task-conditioned policy independently at each budget."""
        calibration_rows = []
        policy_bank = {}
        option_artifacts = []
        training_roots = []

        parallel_training = (
            hierarchical_config.resolve_per_comms_level_workers(len(capacities)) > 1
        )
        if parallel_training:
            (
                calibration_rows,
                option_artifacts,
                training_roots,
            ) = self._train_per_comms_level_policies_in_processes(
                hierarchical_config,
                artifact_root,
                policy_seed,
                task_edges,
                capacities,
                n_calibration,
            )
        else:
            for index, capacity in enumerate(capacities):
                config_hash = per_comms_level_policy_config_hash(capacity)
                budget_token = config_hash.removeprefix(
                    PER_COMMS_LEVEL_POLICY_CONFIG_PREFIX
                )
                budget_root = join(
                    artifact_root,
                    "per_comms_level",
                    f"budget_{budget_token}",
                )
                training_roots.append(budget_root)
                previous_metric_suffix = getattr(
                    self.logger,
                    "metric_suffix",
                    None,
                )
                if previous_metric_suffix is not None:
                    self.logger.metric_suffix = (
                        f"{previous_metric_suffix}{_comms_level_wandb_suffix(capacity)}"
                    )
                try:
                    budget_rows, budget_policy_bank = (
                        self.train_shared_conditional_policy(
                            hierarchical_config,
                            budget_root,
                            policy_seed,
                            task_edges,
                            [capacity],
                            n_calibration,
                            condition_on_msg_budget=False,
                            unique_policy_per_msg_budget=True,
                            policy_config_hash=config_hash,
                            run_phase="per_comms_level_policy_frozen",
                            wandb_key_suffix=_comms_level_wandb_suffix(capacity),
                        )
                    )
                finally:
                    if previous_metric_suffix is not None:
                        self.logger.metric_suffix = previous_metric_suffix
                calibration_rows.extend(budget_rows)
                policy_bank.update(budget_policy_bank)

                budget_artifacts = read_option_policy_manifest(
                    budget_root,
                    policy_seed,
                )
                if not budget_artifacts:
                    raise FileNotFoundError(
                        "Per-communication-level training did not save policy "
                        f"artifacts for budget {capacity:g}."
                    )
                option_artifacts.extend(budget_artifacts)

                if index < len(capacities) - 1:
                    candidate_runner = getattr(
                        self,
                        "_shared_candidate_runner",
                        None,
                    )
                    close_env = getattr(candidate_runner, "close_env", None)
                    if callable(close_env):
                        close_env()
                    if hasattr(self, "_shared_candidate_runner"):
                        delattr(self, "_shared_candidate_runner")
                    if hasattr(self, "_shared_candidate_args"):
                        delattr(self, "_shared_candidate_args")

        save_calibration_manifest(artifact_root, policy_seed, calibration_rows)

        artifacts_by_key = {}
        for artifact in (
            *read_option_policy_manifest(artifact_root, policy_seed),
            *option_artifacts,
        ):
            key = (
                artifact.subtask_edge,
                artifact.communication_capacity,
                artifact.initial_state_distribution,
                artifact.config_hash,
                artifact.timestep,
            )
            artifacts_by_key[key] = artifact
        write_option_policy_manifest(
            artifact_root,
            list(artifacts_by_key.values()),
        )

        def merge_budget_csv(filename: str) -> pd.DataFrame:
            frames = []
            for root in training_roots:
                path = Path(root) / filename
                if not path.is_file():
                    continue
                with path.open(encoding="utf-8") as csv_file:
                    has_content = any(line.strip() for line in csv_file)
                if has_content:
                    frames.append(pd.read_csv(path))
            if not frames:
                return pd.DataFrame()
            merged = pd.concat(frames, ignore_index=True)
            merged.to_csv(join(artifact_root, filename), index=False)
            return merged

        training_evaluations = merge_budget_csv(
            f"training_checkpoint_eval_seed_{policy_seed}.csv"
        )
        if not training_evaluations.empty:
            training_t_env = int(training_evaluations["t_env"].max())
            training_plot_dir = join(
                artifact_root,
                "comms_eval",
                f"seed_{policy_seed}",
                "per_comms_level",
                "training",
            )
            training_plot_paths = plot_context_evaluation(
                training_evaluations,
                training_plot_dir,
            )
            _log_wandb_plot_paths(
                self.logger,
                training_plot_paths,
                training_t_env,
                f"comms_eval_figs/seed_{policy_seed}/training",
            )
        final_evaluations = merge_budget_csv(
            f"final_context_evaluation_seed_{policy_seed}.csv"
        )
        merge_budget_csv(f"selected_calibration_replays_seed_{policy_seed}.csv")
        if not final_evaluations.empty:
            final_t_env = int(final_evaluations["t_env"].max())
            final_plot_dir = join(
                artifact_root,
                "comms_eval",
                f"seed_{policy_seed}",
                "per_comms_level",
                "final",
            )
            plot_paths = plot_task_completion_by_subtask(
                final_evaluations.drop(columns=["seed"]),
                final_plot_dir,
                info_str=f"Final evaluation at t_env={final_t_env}",
            )
            _log_wandb_table(
                self.logger,
                f"comms_eval_tables/seed_{policy_seed}/final/context_evaluation",
                final_evaluations,
                final_t_env,
            )
            _log_wandb_plot_paths(
                self.logger,
                plot_paths,
                final_t_env,
                f"comms_eval_figs/seed_{policy_seed}/final",
            )

        self.write_run_phase_manifest(
            artifact_root,
            policy_seed,
            "per_comms_level_policies_frozen",
            {
                "n_calibration_episodes_per_setting": n_calibration,
                "n_settings": len(calibration_rows),
                "capacities": [float(capacity) for capacity in capacities],
                "policy_config_hashes": [
                    per_comms_level_policy_config_hash(capacity)
                    for capacity in capacities
                ],
                "training_artifact_roots": training_roots,
            },
        )
        if parallel_training:
            calibration_rows, policy_bank = (
                self.load_frozen_per_comms_level_policies(
                    hierarchical_config,
                    artifact_root,
                    policy_seed,
                    task_edges,
                    capacities,
                )
            )
        return calibration_rows, policy_bank

    def load_frozen_shared_conditional_policy(
        self,
        hierarchical_config,
        artifact_root: str,
        policy_seed: int,
        task_edges: tuple[tuple[int, int], ...],
        capacities: list[float],
    ) -> tuple[list[CalibrationRow], dict]:
        """Load saved calibration and weights without running low-level training."""
        calibration_rows = list(read_calibration_manifest(artifact_root, policy_seed))
        if not calibration_rows:
            raise FileNotFoundError(
                "Evaluation-only mode requires a saved calibration manifest for "
                f"seed {policy_seed} under {artifact_root}."
            )

        expected_settings = set()
        for edge in task_edges:
            reset_options = _navigation_reset_options(
                self.args,
                edge,
                capacities[0],
            )
            for start_state in _flatten_navigation_states(reset_options):
                for capacity in capacities:
                    expected_settings.add(
                        OptionSettingKey(
                            subtask_edge=edge,
                            communication_capacity=capacity,
                            start_state=start_state,
                        )
                    )

        calibration_settings = {row.setting for row in calibration_rows}
        if calibration_settings != expected_settings:
            raise ValueError(
                "Saved calibration settings do not match the current task, "
                f"capacity, and start-state configuration for seed {policy_seed}: "
                f"missing={len(expected_settings - calibration_settings)}, "
                f"unexpected={len(calibration_settings - expected_settings)}."
            )

        option_artifacts = read_option_policy_manifest(
            artifact_root,
            policy_seed,
        )
        artifacts_by_setting = {}
        for artifact in option_artifacts:
            distribution = artifact.initial_state_distribution
            if (
                artifact.config_hash != "shared-conditional-v1"
                or len(distribution.states) != 1
                or len(distribution.probabilities) != 1
                or not np.isclose(distribution.probabilities[0], 1.0)
            ):
                continue
            setting = OptionSettingKey(
                subtask_edge=artifact.subtask_edge,
                communication_capacity=artifact.communication_capacity,
                start_state=distribution.states[0],
            )
            if setting not in expected_settings:
                continue
            existing = artifacts_by_setting.get(setting)
            if existing is None or artifact.timestep > existing.timestep:
                artifacts_by_setting[setting] = artifact

        missing_artifacts = expected_settings - set(artifacts_by_setting)
        if missing_artifacts:
            raise FileNotFoundError(
                "Saved option-policy weights are incomplete for "
                f"seed {policy_seed}: missing {len(missing_artifacts)} of "
                f"{len(expected_settings)} statewise settings."
            )

        shared_policy_weights = load_option_policy_weights_artifact(
            max(
                artifacts_by_setting.values(),
                key=lambda artifact: artifact.timestep,
            )
        )
        policy_bank = {}
        for setting in expected_settings:
            policy_bank[
                (
                    setting.subtask_edge[0],
                    setting.subtask_edge[1],
                    float(setting.communication_capacity),
                    setting.start_state,
                    policy_seed,
                )
            ] = shared_policy_weights

        candidate_args = SN(**vars(self.args))
        candidate_args.env_args = deepcopy(self.args.env_args)
        if not hasattr(candidate_args, "batch_size"):
            candidate_args.batch_size = 32
        candidate_args.env_args["seed"] = policy_seed
        candidate_args.seed = policy_seed
        candidate_args.save_model = False
        candidate_args.unique_policy_per_msg_budget = False
        candidate_args.condition_on_msg_budget = True
        candidate_args.condition_on_subtask = True
        candidate_args.subtask_contexts = [[edge[0], edge[1]] for edge in task_edges]
        candidate_args.msg_budget_per_agent = [int(capacity) for capacity in capacities]
        candidate_args.env_args["msg_budget_per_agent"] = [
            int(capacity) for capacity in capacities
        ]

        original_context = (
            self.args,
            self.runner,
            getattr(self.simulation, "buffer", None),
            getattr(self.simulation, "learner", None),
            getattr(self.simulation, "n_eval_eps", None),
        )
        numpy_state = np.random.get_state()
        torch_state = th.random.get_rng_state()
        cuda_states = th.cuda.get_rng_state_all() if th.cuda.is_available() else None
        try:
            np.random.seed(policy_seed)
            th.manual_seed(policy_seed)
            self.args, self.runner, buffer, learner = build_sim(
                candidate_args,
                self.logger,
            )
            self.simulation.buffer = buffer
            self.simulation.learner = learner
            self.simulation.n_eval_eps = max(
                1,
                candidate_args.test_nepisode // self.runner.batch_size,
            )
            self._shared_candidate_runner = self.runner
            self._shared_candidate_args = candidate_args
        finally:
            (
                self.args,
                self.runner,
                self.simulation.buffer,
                self.simulation.learner,
                self.simulation.n_eval_eps,
            ) = original_context
            np.random.set_state(numpy_state)
            th.random.set_rng_state(torch_state)
            if cuda_states is not None:
                th.cuda.set_rng_state_all(cuda_states)

        return calibration_rows, policy_bank

    def load_frozen_per_comms_level_policies(
        self,
        hierarchical_config,
        artifact_root: str,
        policy_seed: int,
        task_edges: tuple[tuple[int, int], ...],
        capacities: list[float],
    ) -> tuple[list[CalibrationRow], dict]:
        """Load task-conditioned policy weights trained separately per budget."""
        calibration_rows = list(read_calibration_manifest(artifact_root, policy_seed))
        if not calibration_rows:
            raise FileNotFoundError(
                "Evaluation-only mode requires a saved calibration manifest for "
                f"seed {policy_seed} under {artifact_root}."
            )

        expected_settings = set()
        for edge in task_edges:
            reset_options = _navigation_reset_options(
                self.args,
                edge,
                capacities[0],
            )
            for start_state in _flatten_navigation_states(reset_options):
                for capacity in capacities:
                    expected_settings.add(
                        OptionSettingKey(
                            subtask_edge=edge,
                            communication_capacity=capacity,
                            start_state=start_state,
                        )
                    )

        calibration_settings = {row.setting for row in calibration_rows}
        if calibration_settings != expected_settings:
            raise ValueError(
                "Saved calibration settings do not match the current task, "
                f"capacity, and start-state configuration for seed {policy_seed}: "
                f"missing={len(expected_settings - calibration_settings)}, "
                f"unexpected={len(calibration_settings - expected_settings)}."
            )

        artifacts_by_setting = {}
        for artifact in read_option_policy_manifest(artifact_root, policy_seed):
            distribution = artifact.initial_state_distribution
            if (
                artifact.config_hash
                != per_comms_level_policy_config_hash(artifact.communication_capacity)
                or len(distribution.states) != 1
                or len(distribution.probabilities) != 1
                or not np.isclose(distribution.probabilities[0], 1.0)
            ):
                continue
            setting = OptionSettingKey(
                subtask_edge=artifact.subtask_edge,
                communication_capacity=artifact.communication_capacity,
                start_state=distribution.states[0],
            )
            if setting not in expected_settings:
                continue
            existing = artifacts_by_setting.get(setting)
            if existing is None or artifact.timestep > existing.timestep:
                artifacts_by_setting[setting] = artifact

        missing_artifacts = expected_settings - set(artifacts_by_setting)
        if missing_artifacts:
            raise FileNotFoundError(
                "Saved per-communication-level policy weights are incomplete for "
                f"seed {policy_seed}: missing {len(missing_artifacts)} of "
                f"{len(expected_settings)} statewise settings."
            )

        weights_by_capacity = {}
        for capacity in capacities:
            matching_artifacts = [
                artifact
                for setting, artifact in artifacts_by_setting.items()
                if np.isclose(setting.communication_capacity, capacity)
            ]
            weights_by_capacity[float(capacity)] = load_option_policy_weights_artifact(
                max(matching_artifacts, key=lambda artifact: artifact.timestep)
            )

        policy_bank = {}
        for setting in expected_settings:
            policy_bank[
                (
                    setting.subtask_edge[0],
                    setting.subtask_edge[1],
                    float(setting.communication_capacity),
                    setting.start_state,
                    policy_seed,
                )
            ] = weights_by_capacity[float(setting.communication_capacity)]

        candidate_args = SN(**vars(self.args))
        candidate_args.env_args = deepcopy(self.args.env_args)
        if not hasattr(candidate_args, "batch_size"):
            candidate_args.batch_size = 32
        candidate_args.env_args["seed"] = policy_seed
        candidate_args.seed = policy_seed
        candidate_args.save_model = False
        candidate_args.unique_policy_per_msg_budget = True
        candidate_args.condition_on_msg_budget = False
        candidate_args.condition_on_subtask = True
        candidate_args.subtask_contexts = [[edge[0], edge[1]] for edge in task_edges]
        candidate_args.msg_budget_per_agent = [int(capacity) for capacity in capacities]
        candidate_args.env_args["msg_budget_per_agent"] = [
            int(capacity) for capacity in capacities
        ]

        original_context = (
            self.args,
            self.runner,
            getattr(self.simulation, "buffer", None),
            getattr(self.simulation, "learner", None),
            getattr(self.simulation, "n_eval_eps", None),
        )
        numpy_state = np.random.get_state()
        torch_state = th.random.get_rng_state()
        cuda_states = th.cuda.get_rng_state_all() if th.cuda.is_available() else None
        try:
            np.random.seed(policy_seed)
            th.manual_seed(policy_seed)
            self.args, self.runner, buffer, learner = build_sim(
                candidate_args,
                self.logger,
            )
            self.runner.mac.msg_budget_per_agent = int(capacities[0])
            self.simulation.buffer = buffer
            self.simulation.learner = learner
            self.simulation.n_eval_eps = max(
                1,
                candidate_args.test_nepisode // self.runner.batch_size,
            )
            self._shared_candidate_runner = self.runner
            self._shared_candidate_args = candidate_args
        finally:
            (
                self.args,
                self.runner,
                self.simulation.buffer,
                self.simulation.learner,
                self.simulation.n_eval_eps,
            ) = original_context
            np.random.set_state(numpy_state)
            th.random.set_rng_state(torch_state)
            if cuda_states is not None:
                th.cuda.set_rng_state_all(cuda_states)

        return calibration_rows, policy_bank

    def collect_real_option_library(
        self,
        hierarchical_config,
        artifact_root: str,
        policy_seed: int,
        task_edges: tuple[tuple[int, int], ...],
        capacities: list[float],
        n_calibration: int,
    ) -> tuple[list[CalibrationRow], dict]:
        """Train/freeze/evaluate every real `(edge, capacity, start-state)` setting."""
        if (
            hierarchical_config.low_level_policy_strategy
            == LowLevelPolicyStrategy.PER_COMMS_LEVEL
        ):
            return self.train_per_comms_level_policies(
                hierarchical_config,
                artifact_root,
                policy_seed,
                task_edges,
                capacities,
                n_calibration,
            )
        return self.train_shared_conditional_policy(
            hierarchical_config,
            artifact_root,
            policy_seed,
            task_edges,
            capacities,
            n_calibration,
        )

    def run_real_seed(
        self,
        hierarchical_config,
        artifact_root: str,
    ) -> dict:
        makedirs(artifact_root, exist_ok=True)
        task_edges = hierarchical_config.task_sequence
        capacities = self._capacities(self.args)
        policy_seeds = [int(self.args.seed)]
        n_calibration = hierarchical_config.n_calibration_episodes or int(
            getattr(self.args, "test_nepisode", 20)
        )
        root_state = task_edges[0][0]
        root_reset_options = _navigation_reset_options(
            self.args,
            task_edges[0],
            capacities[0],
        )
        root_support = _flatten_navigation_states(root_reset_options)
        root_initial_distribution = StateDistribution(
            root_support,
            tuple(1.0 / len(root_support) for _ in root_support),
        )

        calibration_rows = []
        policy_bank = {}

        for policy_seed in policy_seeds:
            frontier_rows = []
            real_iteration_rows = []
            mixed_distribution_rows = []
            policy_edge_flow_rows = []
            if hierarchical_config.low_level_mode == LowLevelMode.EVALUATION_ONLY:
                if (
                    hierarchical_config.low_level_policy_strategy
                    == LowLevelPolicyStrategy.PER_COMMS_LEVEL
                ):
                    seed_rows, seed_policy_bank = (
                        self.load_frozen_per_comms_level_policies(
                            hierarchical_config,
                            artifact_root,
                            policy_seed,
                            task_edges,
                            capacities,
                        )
                    )
                else:
                    seed_rows, seed_policy_bank = (
                        self.load_frozen_shared_conditional_policy(
                            hierarchical_config,
                            artifact_root,
                            policy_seed,
                            task_edges,
                            capacities,
                        )
                    )
            elif hierarchical_config.low_level_mode == LowLevelMode.TRAIN:
                seed_rows, seed_policy_bank = self.collect_real_option_library(
                    hierarchical_config,
                    artifact_root,
                    policy_seed,
                    task_edges,
                    capacities,
                    n_calibration,
                )
            else:
                raise NotImplementedError(
                    "The real unified runner supports low_level_mode=train or "
                    "evaluation_only; calibration_only is not implemented."
                )
            calibration_rows.extend(seed_rows)
            policy_bank.update(seed_policy_bank)
            loaded_rows = read_calibration_manifest(
                artifact_root,
                policy_seed,
            )
            selected_candidates = {}
            contexts = (
                list(hierarchical_config.contexts)
                if hierarchical_config.policy_scope.value == "per_context"
                else ["unified"]
            )

            for pg in hierarchical_config.pg_values:
                for context_id in contexts:

                    def solve_policy(
                        mixed_success_rates,
                        threshold,
                    ):
                        from gym_multigrid.envs.mdp import ProjectMDP

                        synthesis_mdp = ProjectMDP(
                            msg_budget_per_agent=list(capacities),
                            transitions=list(task_edges),
                            states=sorted(
                                {state for edge in task_edges for state in edge}
                            ),
                            initial_state=root_state,
                            goal_states=[task_edges[-1][1]],
                            add_post_goal_state=False,
                        )
                        return _solve_mixed_project_policy(
                            self.args,
                            synthesis_mdp,
                            mixed_success_rates,
                            threshold,
                        )

                    result = iterative_high_level_synthesis(
                        task_edges=task_edges,
                        goal_states=(task_edges[-1][1],),
                        root_state=root_state,
                        root_initial_distribution=root_initial_distribution,
                        communication_capacities=tuple(capacities),
                        calibration_rows=loaded_rows,
                        goal_probability_spec=pg,
                        epsilon_p=hierarchical_config.epsilon_p,
                        max_iterations=hierarchical_config.max_iterations,
                        context_key=ContextKey(
                            context_id=context_id,
                            policy_scope=hierarchical_config.policy_scope,
                            high_level_seed=policy_seed,
                        ),
                        cost_normalizer=len(task_edges),
                        solve_policy=solve_policy,
                    )
                    real_iteration_rows.extend(
                        {
                            "seed": policy_seed,
                            "pg": pg,
                            "context_id": context_id,
                            "iteration": candidate.iteration,
                            "status": candidate.status.value,
                            "empirical_goal_probability": (
                                candidate.empirical_goal_probability
                            ),
                            "empirical_cost": candidate.empirical_cost,
                        }
                        for candidate in result.candidates
                    )
                    selected = result.selected_candidate
                    if selected is not None:
                        selected_candidates[(pg, context_id)] = selected
                        if (
                            selected.task_policy is not None
                            and not selected.task_policy.empty
                        ):
                            for policy_row in selected.task_policy.to_dict(
                                orient="records"
                            ):
                                policy_edge_flow_rows.append(
                                    {
                                        "seed": policy_seed,
                                        "pg": float(pg),
                                        "context_id": context_id,
                                        "state": int(policy_row["state"]),
                                        "next_state": int(policy_row["next_state"]),
                                        "occupancy": float(policy_row["occupancy"]),
                                        "action_probability": float(
                                            policy_row["action_probability"]
                                        ),
                                    }
                                )
                    baseline_cost = float("nan")
                    for fixed_capacity in capacities:
                        task_action_probabilities = {}
                        for edge in task_edges:
                            task_action_probabilities[edge] = (
                                0.5 if edge in {(0, 1), (0, 2)} else 1.0
                            )
                        capacity_action_probabilities = {
                            (edge[0], edge[1], fixed_capacity): 1.0
                            for edge in task_edges
                        }
                        propagated = propagate_initial_state_distributions(
                            task_edges=task_edges,
                            goal_states=(task_edges[-1][1],),
                            root_state=root_state,
                            root_initial_distribution=root_initial_distribution,
                            task_action_probabilities=task_action_probabilities,
                            capacity_action_probabilities=(
                                capacity_action_probabilities
                            ),
                            communication_capacities=(fixed_capacity,),
                            calibration_rows=loaded_rows,
                            cost_normalizer=len(task_edges),
                        )
                        if (
                            propagated.goal_probability
                            >= pg + hierarchical_config.epsilon_p - 1e-12
                        ):
                            baseline_cost = (
                                propagated.expected_communication_cost
                                if np.isnan(baseline_cost)
                                else min(
                                    baseline_cost,
                                    propagated.expected_communication_cost,
                                )
                            )
                    task_greedy_model, comms_greedy_model = greedy_project_baselines(
                        task_edges=task_edges,
                        goal_states=(task_edges[-1][1],),
                        root_state=root_state,
                        root_initial_distribution=root_initial_distribution,
                        communication_capacities=tuple(capacities),
                        calibration_rows=tuple(loaded_rows),
                        pg=pg,
                        cost_normalizer=len(task_edges),
                    )
                    ours_candidate = _best_ours_candidate(result)
                    ours_outcome = _ours_outcome_label(
                        (
                            float(ours_candidate.empirical_goal_probability)
                            if ours_candidate is not None
                            else None
                        ),
                        pg,
                        hierarchical_config.epsilon_p,
                        result.status.value,
                    )
                    frontier_rows.append(
                        {
                            "seed": policy_seed,
                            "pg": pg,
                            "context_id": context_id,
                            "status": result.status.value,
                            "ours_outcome": ours_outcome,
                            "search_error": result.search_error,
                            "ours_cost": (
                                ours_candidate.empirical_cost
                                if ours_candidate is not None
                                else np.nan
                            ),
                            "baseline_cost": baseline_cost,
                            "empirical_goal_probability": (
                                ours_candidate.empirical_goal_probability
                                if ours_candidate is not None
                                else np.nan
                            ),
                            "empirical_cost": (
                                ours_candidate.empirical_cost
                                if ours_candidate is not None
                                else np.nan
                            ),
                            "candidate_count": len(result.candidates),
                            "task_greedy_cost": (
                                task_greedy_model.expected_communication_cost
                            ),
                            "comms_greedy_cost": (
                                comms_greedy_model.expected_communication_cost
                            ),
                            "task_greedy_success": (task_greedy_model.goal_probability),
                            "comms_greedy_success": (
                                comms_greedy_model.goal_probability
                            ),
                        }
                    )

            makedirs(join(artifact_root, f"seed_{policy_seed}"), exist_ok=True)
            frontier_df = pd.DataFrame.from_records(frontier_rows)
            seed_frontier_path = join(
                artifact_root,
                f"seed_{policy_seed}",
                "pg_frontier.csv",
            )
            frontier_df.to_csv(
                seed_frontier_path,
                index=False,
            )
            frontier_paths = plot_success_vs_cost_frontier(
                frontier_df,
                join(
                    artifact_root,
                    f"seed_{policy_seed}",
                    "high_level",
                ),
                epsilon_p=hierarchical_config.epsilon_p,
            )
            shared_candidate_runner = getattr(
                self,
                "_shared_candidate_runner",
                None,
            )
            t_env = int(
                getattr(
                    shared_candidate_runner,
                    "t_env",
                    getattr(self.runner, "t_env", 0),
                )
            )
            policy_edge_flow_df = pd.DataFrame.from_records(policy_edge_flow_rows)
            if not policy_edge_flow_df.empty:
                policy_paths = plot_high_level_policy_by_pg(
                    policy_edge_flow_df,
                    join(
                        artifact_root,
                        f"seed_{policy_seed}",
                        "high_level",
                    ),
                    pg_values=hierarchical_config.pg_values,
                )
                _log_wandb_table(
                    self.logger,
                    f"high_level_tables/policy_edge_flows/seed_{policy_seed}",
                    policy_edge_flow_df,
                    t_env,
                )
                _log_wandb_plot_paths(
                    self.logger,
                    policy_paths,
                    t_env,
                    f"high_level_figs/seed_{policy_seed}/policy_edge_flows",
                )
            _log_wandb_table(
                self.logger,
                "high_level_tables/pg_frontier",
                frontier_df,
                t_env,
            )
            _log_wandb_plot_paths(
                self.logger,
                frontier_paths,
                t_env,
                f"high_level_figs/seed_{policy_seed}/success_vs_cost",
            )
            if real_iteration_rows:
                real_iteration_df = pd.DataFrame.from_records(real_iteration_rows)
                iteration_paths = plot_pg_iteration_verification(
                    real_iteration_df,
                    join(
                        artifact_root,
                        f"seed_{policy_seed}",
                        "high_level",
                    ),
                )
                _log_wandb_table(
                    self.logger,
                    f"high_level_tables/pg_iterations/seed_{policy_seed}",
                    real_iteration_df,
                    t_env,
                )
                _log_wandb_plot_paths(
                    self.logger,
                    iteration_paths,
                    t_env,
                    f"high_level_figs/seed_{policy_seed}/pg_iterations",
                )
            if mixed_distribution_rows:
                mixed_distribution_df = pd.DataFrame.from_records(
                    mixed_distribution_rows
                )
                mixed_paths = plot_mixed_initial_distributions(
                    mixed_distribution_df,
                    join(
                        artifact_root,
                        f"seed_{policy_seed}",
                        "high_level",
                    ),
                )
                _log_wandb_table(
                    self.logger,
                    f"high_level_tables/mixed_initial_distributions/seed_{policy_seed}",
                    mixed_distribution_df,
                    t_env,
                )
                _log_wandb_plot_paths(
                    self.logger,
                    mixed_paths,
                    t_env,
                    f"high_level_figs/seed_{policy_seed}/mixed_initial_distributions",
                )

            held_out_rows = []
            held_out_episodes = hierarchical_config.held_out_episodes or getattr(
                self.args, "test_nepisode", 20
            )
            for pg in hierarchical_config.pg_values:
                for context_id in contexts:
                    row = next(
                        (
                            frontier_row
                            for frontier_row in frontier_rows
                            if (
                                frontier_row["seed"] == policy_seed
                                and frontier_row["pg"] == pg
                                and frontier_row["context_id"] == context_id
                            )
                        ),
                        None,
                    )
                    selected = selected_candidates.get((pg, context_id))
                    if selected is not None:
                        context_dir = (
                            context_id
                            if hierarchical_config.policy_scope.value == "per_context"
                            else "unified"
                        )
                        candidate_dir = join(
                            artifact_root,
                            f"seed_{policy_seed}",
                            f"context_{context_dir}",
                            f"pg_{pg:.2f}",
                        )
                        makedirs(candidate_dir, exist_ok=True)
                        candidate_manifest = {
                            "seed": policy_seed,
                            "pg": pg,
                            "status": selected.status.value,
                            "iteration": selected.iteration,
                            "empirical_goal_probability": (
                                selected.empirical_goal_probability
                            ),
                            "empirical_cost": selected.empirical_cost,
                            "context_id": context_id,
                            "policy_scope": (hierarchical_config.policy_scope.value),
                            "caveats": [
                                "Iterative synthesis does not establish global optimality.",
                                "An iteration bound is not proof of no-feasible-policy.",
                            ],
                        }
                        with open(
                            join(candidate_dir, "candidate_manifest.json"),
                            "w",
                            encoding="utf-8",
                        ) as manifest_file:
                            json.dump(candidate_manifest, manifest_file, indent=2)
                        if selected.task_policy is not None:
                            selected.task_policy.to_csv(
                                join(candidate_dir, "task_policy.csv"),
                                index=False,
                            )
                        if selected.comms_budget_policy is not None:
                            selected.comms_budget_policy.to_csv(
                                join(candidate_dir, "comms_budget_policy.csv"),
                                index=False,
                            )
                        held_out_results, held_out_summaries = (
                            _evaluate_real_candidate_held_out(
                                self,
                                seed=policy_seed,
                                pg=pg,
                                candidate=selected,
                                context_id=context_id,
                                task_edges=task_edges,
                                capacities=tuple(capacities),
                                calibration_rows=tuple(loaded_rows),
                                policy_bank=policy_bank,
                                root_state=root_state,
                                goal_states=(task_edges[-1][1],),
                                n_episodes=int(held_out_episodes),
                            )
                        )
                        pd.DataFrame.from_records(
                            [
                                {
                                    "seed": result.row_key.low_level_seed,
                                    "pg": pg,
                                    "context_id": context_id,
                                    "edge": list(result.row_key.subtask_edge),
                                    "communication_capacity": (
                                        result.row_key.communication_capacity
                                    ),
                                    "start_state": list(result.row_key.start_state),
                                    "episode_index": result.row_key.episode_index,
                                    "project_success": result.project_success,
                                    "communication_cost": result.communication_cost,
                                    "successful_terminal_state": (
                                        list(result.successful_terminal_state)
                                        if result.successful_terminal_state is not None
                                        else None
                                    ),
                                }
                                for result in held_out_results
                            ]
                        ).to_csv(
                            join(candidate_dir, "held_out_episode_results.csv"),
                            index=False,
                        )
                        pd.DataFrame.from_records(held_out_summaries).to_csv(
                            join(candidate_dir, "held_out_results.csv"),
                            index=False,
                        )
                    held_out_rows.append(
                        {
                            "seed": policy_seed,
                            "pg": pg,
                            "context_id": context_id,
                            "status": (
                                row["status"] if row is not None else "search_failed"
                            ),
                            "n_episodes": int(held_out_episodes),
                            "project_success_probability": (
                                row["empirical_goal_probability"]
                                if row is not None
                                else np.nan
                            ),
                            "empirical_cost": (
                                row["empirical_cost"] if row is not None else np.nan
                            ),
                        }
                    )
            held_out_df = pd.DataFrame.from_records(held_out_rows)
            held_out_df.to_csv(
                join(
                    artifact_root,
                    f"seed_{policy_seed}",
                    "held_out_results.csv",
                ),
                index=False,
            )
            _log_wandb_table(
                self.logger,
                f"high_level_tables/held_out/seed_{policy_seed}",
                held_out_df,
                t_env,
            )

            shared_candidate_runner = getattr(
                self,
                "_shared_candidate_runner",
                None,
            )
            if shared_candidate_runner is not None:
                shared_candidate_runner.close_env()
                delattr(self, "_shared_candidate_runner")

        summary = {
            "status": "real_seed_runner_completed",
            "artifact_root": artifact_root,
            "seed": int(self.args.seed),
            "calibration_manifest_count": len(calibration_rows),
            "pg_values": list(hierarchical_config.pg_values),
        }
        with open(
            join(artifact_root, "unified_seed_summary.json"),
            "w",
            encoding="utf-8",
        ) as summary_file:
            json.dump(summary, summary_file, indent=2)
        if getattr(self.args, "use_wandb", False) and getattr(
            self.args, "wandb_save_model", False
        ):
            self.logger.log_directory_artifact(
                artifact_root,
                name="hierarchical-policy",
                artifact_type="model",
                metadata={
                    "seed": int(self.args.seed),
                    "low_level_policy_strategy": (
                        hierarchical_config.low_level_policy_strategy.value
                    ),
                    "pg_values": list(hierarchical_config.pg_values),
                },
            )
        self.logger.info(
            f"Unified seed runner completed; wrote results to {artifact_root}",
            log_header=True,
        )
        return summary
