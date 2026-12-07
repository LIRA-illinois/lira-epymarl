"""Run a trained or mock hierarchical policy through a Gymnasium project."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol

import numpy as np
import pandas as pd
import torch as th
import yaml

from src.components.mapf_planner import PrioritizedBFSPlanner
from src.simulation.build import build_sim
from src.simulation.hierarchical_config import LowLevelPolicyStrategy
from src.simulation.hierarchical_types import LowLevelPolicyArtifact
from src.simulation.policy_artifacts import (
    PER_COMMS_LEVEL_POLICY_CONFIG_PREFIX,
    SHARED_CONDITIONAL_POLICY_CONFIG_HASH,
    load_option_policy_weights_artifact,
    read_option_policy_manifest,
)
from src.simulation.unified_hierarchical_runner import _navigation_reset_options


@dataclass(frozen=True)
class ProjectDecision:
    state: int
    task_edge: tuple[int, int]
    communication_capacity: float


@dataclass(frozen=True)
class OptionRollout:
    succeeded: bool
    final_state: tuple[int, ...] | None
    actions: tuple[tuple[int, ...], ...]
    checkpoint_path: str
    videos: tuple[str, ...] = ()
    route_hazard_checked: bool = False


class ProjectRolloutAdapter(Protocol):
    def sample_initial_state(
        self,
        task_edge: tuple[int, int],
        communication_capacity: float,
        rng: np.random.Generator,
    ) -> tuple[int, ...]: ...

    def run_option(
        self,
        task_edge: tuple[int, int],
        communication_capacity: float,
        initial_state: tuple[int, ...],
        step_index: int,
        project_route_hazard_checked: bool = False,
    ) -> OptionRollout: ...


class ProjectPolicyController:
    """Samples task and communication actions from a synthesized policy."""

    def __init__(
        self,
        task_policy: pd.DataFrame,
        communication_policy: pd.DataFrame,
        rollout_seed: int,
    ) -> None:
        required_task_columns = {"state", "next_state", "action_probability"}
        required_capacity_columns = {
            "state",
            "next_state",
            "msg_budget_per_agent",
            "action_probability",
        }
        missing_task = required_task_columns - set(task_policy.columns)
        missing_capacity = required_capacity_columns - set(communication_policy.columns)
        if missing_task or missing_capacity:
            raise ValueError(
                "Synthesized policy is missing required columns: "
                f"task={sorted(missing_task)}, "
                f"communication={sorted(missing_capacity)}."
            )
        if task_policy.empty or communication_policy.empty:
            raise ValueError(
                "Synthesized task and communication policies cannot be empty."
            )

        self.task_policy = task_policy.copy()
        self.communication_policy = communication_policy.copy()
        source_states = set(pd.to_numeric(task_policy["state"]).astype(int))
        destination_states = set(pd.to_numeric(task_policy["next_state"]).astype(int))
        roots = source_states - destination_states
        goals = destination_states - source_states
        if len(roots) != 1 or not goals:
            raise ValueError(
                "Synthesized task policy must have one root and at least one goal."
            )
        self.root_state = next(iter(roots))
        self.goal_states = frozenset(goals)
        self.rng = np.random.default_rng(rollout_seed)

    def choose(self, state: int) -> ProjectDecision:
        task_rows = self.task_policy.loc[
            pd.to_numeric(self.task_policy["state"]).astype(int) == int(state)
        ]
        task_row = _sample_policy_row(task_rows, self.rng, "task")
        edge = (int(task_row["state"]), int(task_row["next_state"]))

        capacity_rows = self.communication_policy.loc[
            (pd.to_numeric(self.communication_policy["state"]).astype(int) == edge[0])
            & (
                pd.to_numeric(self.communication_policy["next_state"]).astype(int)
                == edge[1]
            )
        ]
        capacity_row = _sample_policy_row(capacity_rows, self.rng, "communication")
        return ProjectDecision(
            state=int(state),
            task_edge=edge,
            communication_capacity=float(capacity_row["msg_budget_per_agent"]),
        )


def _build_mock_project_controller(
    args,
    rollout_seed: int,
) -> tuple[ProjectPolicyController, list[tuple[int, int]], float]:
    raw_task_edges = getattr(args, "subtask_contexts", None)
    if not raw_task_edges:
        raise ValueError("Mock project policy requires configured task edges.")
    task_edges = [tuple(int(state) for state in edge) for edge in raw_task_edges]
    sources = {start for start, _ in task_edges}
    destinations = {end for _, end in task_edges}
    roots = sources - destinations
    goals = destinations - sources
    if len(roots) != 1 or not goals:
        raise ValueError(
            "Mock project policy requires one root and at least one goal state."
        )

    adjacency: dict[int, list[int]] = {}
    for start, end in task_edges:
        adjacency.setdefault(start, []).append(end)

    root = next(iter(roots))
    parents: dict[int, int | None] = {root: None}
    pending = deque([root])
    goal = None
    while pending:
        state = pending.popleft()
        if state in goals:
            goal = state
            break
        for successor in adjacency.get(state, ()):
            if successor not in parents:
                parents[successor] = state
                pending.append(successor)
    if goal is None:
        raise ValueError("Mock project policy found no path from root to a goal.")

    route = []
    state = goal
    while parents[state] is not None:
        predecessor = parents[state]
        route.append((predecessor, state))
        state = predecessor
    route.reverse()

    capacities = getattr(args, "msg_budget_per_agent", ())
    if not capacities:
        raise ValueError(
            "Mock project policy requires at least one communication budget."
        )
    capacity = float(max(capacities))
    task_policy = pd.DataFrame(
        [
            {"state": start, "next_state": end, "action_probability": 1.0}
            for start, end in route
        ]
    )
    communication_policy = pd.DataFrame(
        [
            {
                "state": start,
                "next_state": end,
                "msg_budget_per_agent": capacity,
                "action_probability": 1.0,
            }
            for start, end in route
        ]
    )
    controller = ProjectPolicyController(
        task_policy,
        communication_policy,
        rollout_seed=rollout_seed,
    )
    return controller, route, capacity


def _sample_policy_row(
    rows: pd.DataFrame,
    rng: np.random.Generator,
    label: str,
) -> pd.Series:
    if rows.empty:
        raise ValueError(f"Synthesized policy has no {label} action for this state.")
    probabilities = pd.to_numeric(
        rows["action_probability"],
        errors="coerce",
    ).to_numpy(dtype=float)
    if (
        not np.isfinite(probabilities).all()
        or (probabilities < 0.0).any()
        or not np.isclose(probabilities.sum(), 1.0, atol=1e-6, rtol=0.0)
    ):
        raise ValueError(
            f"Synthesized {label} action probabilities must be finite, "
            "non-negative, and sum to 1."
        )
    index = int(rng.choice(len(rows), p=probabilities / probabilities.sum()))
    return rows.iloc[index]


def load_project_policy(
    artifact_root: str | Path,
    seed: int,
    pg: float,
    context_id: str = "unified",
) -> tuple[ProjectPolicyController, dict, Path]:
    """Load one certified high-level candidate from existing run artifacts."""
    root = Path(artifact_root).resolve()
    if not context_id or Path(context_id).name != context_id:
        raise ValueError("context_id must be a non-empty path component.")
    candidate_dir = (
        root / f"seed_{int(seed)}" / f"context_{context_id}" / f"pg_{float(pg):.2f}"
    ).resolve()
    if not candidate_dir.is_relative_to(root):
        raise ValueError("Resolved high-level candidate path escapes artifact_root.")

    manifest_path = candidate_dir / "candidate_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"No synthesized candidate was found at {manifest_path}."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "certified":
        raise ValueError(
            f"Candidate at {candidate_dir} is not certified: "
            f"{manifest.get('status')!r}."
        )
    if int(manifest.get("seed", -1)) != int(seed):
        raise ValueError("Candidate manifest seed does not match the requested seed.")
    if manifest.get("context_id") != context_id:
        raise ValueError(
            "Candidate manifest context does not match the requested context."
        )
    if not np.isclose(float(manifest.get("pg", np.nan)), float(pg)):
        raise ValueError("Candidate manifest p_g does not match the requested p_g.")

    task_path = candidate_dir / "task_policy.csv"
    capacity_path = candidate_dir / "comms_budget_policy.csv"
    if not task_path.is_file() or not capacity_path.is_file():
        raise FileNotFoundError(
            f"Candidate policy tables are incomplete under {candidate_dir}."
        )
    controller = ProjectPolicyController(
        pd.read_csv(task_path),
        pd.read_csv(capacity_path),
        rollout_seed=0,
    )
    return controller, manifest, candidate_dir


def run_project_rollout(
    controller: ProjectPolicyController,
    adapter: ProjectRolloutAdapter,
    *,
    trace_path: str | Path,
    rollout_seed: int,
    metadata: dict | None = None,
) -> dict:
    """Execute one project, persisting a JSONL decision/action trace."""
    trace_path = Path(trace_path)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    controller.rng = np.random.default_rng(rollout_seed)

    def write_record(trace_file, record: dict) -> None:
        trace_file.write(json.dumps(record, sort_keys=True) + "\n")
        trace_file.flush()

    state = controller.root_state
    initial_state = None
    final_joint_state = None
    route_hazard_checked = False
    records = []
    with trace_path.open("w", encoding="utf-8") as trace_file:
        write_record(
            trace_file,
            {
                "event": "project_started",
                "root_state": state,
                "goal_states": sorted(controller.goal_states),
                "rollout_seed": int(rollout_seed),
                "route_hazard_checked": route_hazard_checked,
                "metadata": metadata or {},
            },
        )
        for step_index in range(len(controller.task_policy) + 1):
            if state in controller.goal_states:
                summary = {
                    "status": "success",
                    "final_project_state": state,
                    "final_joint_state": (
                        list(final_joint_state)
                        if final_joint_state is not None
                        else None
                    ),
                    "n_subtasks": len(records),
                    "rollout_seed": int(rollout_seed),
                    "route_hazard_checked": route_hazard_checked,
                    "trace_path": str(trace_path),
                }
                write_record(trace_file, {"event": "project_finished", **summary})
                return summary

            decision = controller.choose(state)
            if initial_state is None:
                initial_state = adapter.sample_initial_state(
                    decision.task_edge,
                    decision.communication_capacity,
                    controller.rng,
                )
            outcome = adapter.run_option(
                decision.task_edge,
                decision.communication_capacity,
                initial_state,
                step_index,
                project_route_hazard_checked=route_hazard_checked,
            )
            route_hazard_checked = (
                route_hazard_checked or outcome.route_hazard_checked
            )
            record = {
                "event": "subtask_finished",
                "step_index": step_index,
                "state": state,
                "task_edge": list(decision.task_edge),
                "communication_capacity": decision.communication_capacity,
                "initial_state": list(initial_state),
                "succeeded": outcome.succeeded,
                "route_hazard_checked": route_hazard_checked,
                "final_state": (
                    list(outcome.final_state)
                    if outcome.final_state is not None
                    else None
                ),
                "actions": [list(actions) for actions in outcome.actions],
                "checkpoint_path": outcome.checkpoint_path,
                "videos": list(outcome.videos),
            }
            records.append(record)
            write_record(trace_file, record)

            if not outcome.succeeded:
                summary = {
                    "status": "failure",
                    "final_project_state": state,
                    "final_joint_state": (
                        list(outcome.final_state)
                        if outcome.final_state is not None
                        else None
                    ),
                    "n_subtasks": len(records),
                    "rollout_seed": int(rollout_seed),
                    "route_hazard_checked": route_hazard_checked,
                    "trace_path": str(trace_path),
                }
                write_record(trace_file, {"event": "project_finished", **summary})
                return summary
            if outcome.final_state is None:
                raise RuntimeError(
                    "A successful subtask rollout did not return its final state."
                )
            state = decision.task_edge[1]
            final_joint_state = outcome.final_state
            initial_state = outcome.final_state

    raise RuntimeError(
        "Synthesized project policy did not reach a goal or failure state within "
        f"{len(controller.task_policy) + 1} subtasks."
    )


class _DemoLogger:
    def __init__(self, output_dir: Path) -> None:
        self.dir = str(output_dir)
        self._video_dir = output_dir / "videos"
        self._video_dir.mkdir(parents=True, exist_ok=True)
        self.video_paths: list[str] = []
        self.data_tables = {}

    def info(self, *_args, **_kwargs) -> None:
        return None

    def log_stat(self, *_args, **_kwargs) -> None:
        return None

    def log_table(self, *_args, **_kwargs) -> None:
        return None

    def log_videos(self, dir: str, t: int, video_prefix: str) -> None:
        del t, video_prefix
        for path in sorted(Path(dir).glob("*.mp4")):
            destination = self._video_dir / f"{len(self.video_paths):03d}_{path.name}"
            shutil.copy2(path, destination)
            self.video_paths.append(str(destination))


def _merge_project_videos(
    video_paths: list[str],
    output_path: str | Path,
) -> Path | None:
    if not video_paths:
        return None

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to merge project rollout videos.")
    inputs = [Path(path) for path in video_paths]
    for path in inputs:
        if not path.is_file():
            raise FileNotFoundError(f"Project video segment was not found: {path}")

    output = Path(output_path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    filters = []
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
    ]
    for index, video in enumerate(inputs):
        command.extend(["-i", str(video)])
        filters.append(
            f"[{index}:v]setpts=PTS-STARTPTS,fps=30,format=yuv420p[v{index}]"
        )
    video_streams = "".join(f"[v{index}]" for index in range(len(inputs)))
    filters.append(f"{video_streams}concat=n={len(inputs)}:v=1:a=0[outv]")
    command.extend(
        [
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[outv]",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output),
        ]
    )
    result = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"ffmpeg could not merge rollout videos: {detail}")
    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError(f"ffmpeg did not create a merged video at {output}.")
    return output


class GymnasiumProjectAdapter:
    """Runs options with one frozen MAIC network shared across all agents."""

    def __init__(
        self,
        args,
        runner,
        artifacts: tuple[LowLevelPolicyArtifact, ...],
        logger: _DemoLogger,
        *,
        record_video: bool = True,
        mock_policy: bool = False,
        mock_seed: int = 0,
        mock_fail_after: int | None = None,
        mock_failure_delay_steps: int = 3,
    ) -> None:
        if mock_fail_after is not None and mock_fail_after < 0:
            raise ValueError("mock_fail_after must be non-negative.")
        if mock_failure_delay_steps < 1:
            raise ValueError("mock_failure_delay_steps must be positive.")
        if mock_fail_after is not None and not mock_policy:
            raise ValueError("Mock failure injection requires mock_policy.")
        self.args = args
        self.runner = runner
        self.logger = logger
        self.record_video = record_video
        self.mock_fail_after = mock_fail_after
        self.mock_failure_delay_steps = mock_failure_delay_steps
        self.per_comms_level_policies = (
            getattr(args, "low_level_policy_strategy", None)
            == LowLevelPolicyStrategy.PER_COMMS_LEVEL.value
        )
        self.artifacts: dict[
            tuple[tuple[int, int], float, tuple[int, ...]], LowLevelPolicyArtifact
        ] = {}
        for artifact in artifacts:
            is_compatible = (
                artifact.config_hash.startswith(PER_COMMS_LEVEL_POLICY_CONFIG_PREFIX)
                if self.per_comms_level_policies
                else artifact.config_hash == SHARED_CONDITIONAL_POLICY_CONFIG_HASH
            )
            if not is_compatible:
                continue
            start_states = artifact.initial_state_distribution.states
            if len(start_states) != 1:
                continue
            key = (
                artifact.subtask_edge,
                float(artifact.communication_capacity),
                tuple(int(value) for value in start_states[0]),
            )
            previous = self.artifacts.get(key)
            if previous is None or artifact.timestep > previous.timestep:
                self.artifacts[key] = artifact
        self.mock_policy = mock_policy
        self.mock_planner = _MockShortestPathPlanner(mock_seed) if mock_policy else None
        if not self.artifacts and not mock_policy:
            raise FileNotFoundError("No compatible MAIC policy artifacts were found.")
        self.shared_policy_artifact: LowLevelPolicyArtifact | None = None
        self._previous_termination = getattr(
            getattr(runner, "env", None),
            "terminate_on_task_completed",
            False,
        )
        if hasattr(runner, "set_env_attr"):
            runner.set_env_attr("terminate_on_task_completed", True)
        elif hasattr(getattr(runner, "env", None), "terminate_on_task_completed"):
            runner.env.terminate_on_task_completed = True

    def sample_initial_state(
        self,
        task_edge: tuple[int, int],
        communication_capacity: float,
        rng: np.random.Generator,
    ) -> tuple[int, ...]:
        options = _navigation_reset_options(
            self.args,
            task_edge,
            communication_capacity,
        )
        distribution = options.get("navigation_init_state_dist", {})
        states = distribution.get("states", ())
        probabilities = np.asarray(
            distribution.get("probs", ()),
            dtype=float,
        )
        if not states or probabilities.shape != (len(states),):
            raise ValueError(
                f"Invalid initial-state distribution for task {task_edge}."
            )
        if (
            not np.isfinite(probabilities).all()
            or (probabilities < 0.0).any()
            or not np.isclose(probabilities.sum(), 1.0, atol=1e-6, rtol=0.0)
        ):
            raise ValueError(
                f"Initial-state probabilities for task {task_edge} must sum to 1."
            )
        index = int(rng.choice(len(states), p=probabilities / probabilities.sum()))
        return tuple(
            int(value) for value in np.asarray(states[index]).reshape(-1).tolist()
        )

    def run_option(
        self,
        task_edge: tuple[int, int],
        communication_capacity: float,
        initial_state: tuple[int, ...],
        step_index: int,
        project_route_hazard_checked: bool = False,
    ) -> OptionRollout:
        artifact_key = (
            task_edge,
            float(communication_capacity),
            tuple(int(value) for value in initial_state),
        )
        artifact = None
        if not self.mock_policy:
            artifact = self.artifacts.get(artifact_key)
            if artifact is None:
                raise FileNotFoundError(
                    "No trained low-level option setting matches "
                    f"task={task_edge}, capacity={communication_capacity:g}, "
                    f"start_state={initial_state}."
                )
            if (
                self.shared_policy_artifact is None
                or self.shared_policy_artifact.checkpoint_path
                != artifact.checkpoint_path
            ):
                self.runner.mac.load_models(
                    load_option_policy_weights_artifact(artifact)
                )
                self.shared_policy_artifact = artifact
            if self.per_comms_level_policies:
                self.runner.mac.msg_budget_per_agent = int(communication_capacity)

        options = _navigation_reset_options(
            self.args,
            task_edge,
            communication_capacity,
        )
        options["navigation_init_state_dist"] = {
            "states": [_unflatten_joint_state(initial_state)],
            "probs": [1.0],
        }
        options["project_route_hazard_checked"] = project_route_hazard_checked
        if self.mock_planner is not None:
            failure_delay_steps = (
                self.mock_failure_delay_steps
                if self.mock_fail_after is not None
                and step_index >= self.mock_fail_after
                else None
            )
            self.mock_planner.reset(
                failure_delay_steps=failure_delay_steps,
            )

        action_trace: list[tuple[int, ...]] = []
        original_step = self.runner._step

        hl_action_rendered = False

        def capture_step(actions):
            nonlocal hl_action_rendered
            if self.record_video and not hl_action_rendered:
                if not self.runner.env.set_wrapper_attr(
                    "_pre_step_hl_actions",
                    {
                        "chosen_next_state": int(task_edge[1]),
                        "comms_budget": float(communication_capacity),
                    },
                ):
                    raise RuntimeError(
                        "Project rollout environment does not expose high-level "
                        "action rendering."
                    )
                hl_action_rendered = True
            action_values = (
                actions.detach().cpu().numpy()
                if isinstance(actions, th.Tensor)
                else np.asarray(actions)
            )
            action_values = np.asarray(action_values)
            if action_values.ndim > 1:
                action_values = action_values[0]
            action_trace.append(tuple(int(value) for value in action_values.tolist()))
            return original_step(actions)

        video_start = len(self.logger.video_paths)
        video_prefix = (
            f"project-segment-{step_index}-task-{task_edge[0]}-{task_edge[1]}"
            f"-comms-{communication_capacity:g}"
        )
        original_select_actions = None
        if self.mock_policy:
            original_select_actions = getattr(
                self.runner.mac,
                "select_actions",
                None,
            )
            if original_select_actions is None:
                raise AttributeError(
                    "The mock rollout runner MAC must define select_actions."
                )
        if self.record_video:
            self.runner.start_recording(
                n_test_replays_save=1,
                video_prefix=video_prefix,
                t_env=step_index,
            )
        if self.mock_policy:

            def select_mock_actions(*_args, **_kwargs):
                if self.mock_planner is None:
                    raise RuntimeError("The mock shortest-path planner was not set.")
                navigation_env = _team_navigation_env(self.runner.env)
                actions = self.mock_planner.actions(navigation_env)
                return th.as_tensor(
                    actions,
                    device=self.args.device,
                    dtype=th.long,
                ).unsqueeze(0)

            self.runner.mac.select_actions = select_mock_actions
        self.runner._step = capture_step
        try:
            result = self.runner.run(
                test_mode=True,
                return_log_stats=False,
                reset_options=options,
            )
        finally:
            self.runner._step = original_step
            if original_select_actions is not None:
                self.runner.mac.select_actions = original_select_actions
            if self.record_video:
                self.runner.stop_recording(
                    t_env=step_index,
                    video_prefix=video_prefix,
                )

        final_info = result.get("final_info")
        if final_info is None:
            final_infos = result.get("final_infos", ())
            final_info = final_infos[-1] if final_infos else None
        if final_info is None:
            raise RuntimeError("Gymnasium runner returned no terminal episode info.")
        route_hazard_checked = final_info.get("route_hazard_checked")
        if not isinstance(route_hazard_checked, (bool, np.bool_)):
            raise TypeError(
                "Gymnasium runner terminal info did not report "
                "route_hazard_checked as a boolean."
            )
        final_state = final_info.get("final_state")
        if final_state is not None:
            final_state = tuple(
                int(value) for value in np.asarray(final_state).reshape(-1).tolist()
            )
        succeeded = bool(final_info.get("task_completed", False))
        if self.mock_policy and not succeeded:
            succeeded = _all_agents_at_current_goals(
                _team_navigation_env(self.runner.env)
            )
        return OptionRollout(
            succeeded=succeeded,
            final_state=final_state,
            actions=tuple(action_trace),
            checkpoint_path=(
                self.shared_policy_artifact.checkpoint_path
                if self.shared_policy_artifact is not None
                else "mock_policy:prioritized_bfs"
            ),
            videos=tuple(self.logger.video_paths[video_start:]),
            route_hazard_checked=bool(route_hazard_checked),
        )

    def close(self) -> None:
        if hasattr(self.runner, "set_env_attr"):
            self.runner.set_env_attr(
                "terminate_on_task_completed",
                self._previous_termination,
            )
        elif hasattr(getattr(self.runner, "env", None), "terminate_on_task_completed"):
            self.runner.env.terminate_on_task_completed = self._previous_termination
        self.runner.close_env()


def _unflatten_joint_state(state: tuple[int, ...]) -> list[list[int]]:
    if not state or len(state) % 2:
        raise ValueError(
            "A team-navigation joint state must contain two coordinates per agent."
        )
    return [
        [int(state[index]), int(state[index + 1])] for index in range(0, len(state), 2)
    ]


def _team_navigation_env(env):
    pending = [env]
    visited = set()
    while pending:
        current = pending.pop()
        if id(current) in visited:
            continue
        visited.add(id(current))
        if all(
            hasattr(current, attribute)
            for attribute in ("agents", "current_task", "grid", "actions")
        ):
            return current
        for attribute in ("env", "_env"):
            nested = getattr(current, attribute, None)
            if nested is not None:
                pending.append(nested)
    raise RuntimeError(
        "The mock shortest-path policy requires a wrapped TeamNavigationEnv."
    )


def _all_agents_at_current_goals(env) -> bool:
    if getattr(env, "_active_goal_assignment", "per_agent") == "one_to_one":
        agent_positions = {tuple(agent.pos) for agent in env.agents}
        goal_positions = {
            tuple(position) for position in env._active_navigation_goal_positions
        }
        return (
            len(env.agents) == len(env._active_navigation_goal_positions)
            and agent_positions == goal_positions
        )
    return all(agent.in_goal_set(env.current_task) for agent in env.agents)


class _MockShortestPathPlanner:
    def __init__(self, seed: int) -> None:
        self.planner = PrioritizedBFSPlanner(seed)
        self._assigned_task = None
        self._failure_delay_steps: int | None = None
        self._failure_steps = 0

    def reset(self, *, failure_delay_steps: int | None = None) -> None:
        if failure_delay_steps is not None and failure_delay_steps < 1:
            raise ValueError("failure_delay_steps must be positive.")
        self._assigned_task = None
        self._failure_delay_steps = failure_delay_steps
        self._failure_steps = 0

    def actions(self, env):
        if self._assigned_task != env.current_task:
            self._assign_goals(env)
            self._assigned_task = env.current_task
        if (
            self._failure_delay_steps is not None
            and self._failure_steps >= self._failure_delay_steps
        ):
            return [int(env.actions.STAY) for _ in env.agents]

        actions = self.planner.actions(env)
        if self._failure_delay_steps is not None:
            actions = self._avoid_goal_arrivals(env, actions)
            self._failure_steps += 1
        return actions

    @staticmethod
    def _avoid_goal_arrivals(env, actions: list[int]) -> list[int]:
        action_deltas = {}
        for action_name, delta in (
            ("LEFT", (-1, 0)),
            ("RIGHT", (1, 0)),
            ("UP", (0, -1)),
            ("DOWN", (0, 1)),
        ):
            if hasattr(env.actions, action_name):
                action_deltas[int(getattr(env.actions, action_name))] = delta

        safe_actions = list(actions)
        for agent_index, (agent, action) in enumerate(zip(env.agents, actions)):
            goals = agent.task_goals.get(env.current_task, ())
            goal_positions = np.asarray(goals)
            if goal_positions.size == 0:
                continue
            goal = tuple(
                int(value) for value in goal_positions.reshape(-1, 2)[0].tolist()
            )
            dx, dy = action_deltas.get(int(action), (0, 0))
            next_position = (int(agent.pos[0]) + dx, int(agent.pos[1]) + dy)
            if next_position == goal:
                safe_actions[agent_index] = int(env.actions.STAY)
        return safe_actions

    def _assign_goals(self, env) -> None:
        one_to_one = (
            getattr(env, "_active_goal_assignment", "per_agent") == "one_to_one"
        )
        remaining_goals = (
            list(env._active_navigation_goal_positions) if one_to_one else []
        )
        for agent in env.agents:
            raw_goals = (
                remaining_goals
                if one_to_one
                else agent.task_goals.get(env.current_task, ())
            )
            goals = [
                tuple(int(coordinate) for coordinate in goal) for goal in raw_goals
            ]
            if not goals:
                goals = [tuple(int(coordinate) for coordinate in agent.pos)]

            candidate_distances = []
            for goal in goals:
                path = self.planner._bfs(
                    env,
                    tuple(agent.pos),
                    goal,
                    set(),
                    set(),
                )
                if path is not None:
                    distance = len(path)
                else:
                    distance = (
                        abs(agent.pos[0] - goal[0])
                        + abs(agent.pos[1] - goal[1])
                        + env.width * env.height
                    )
                candidate_distances.append((distance, goal))

            selected_goal = min(candidate_distances, key=lambda item: item[0])[1]
            agent.task_goals[env.current_task] = np.asarray(
                [selected_goal],
                dtype=np.int_,
            )
            if one_to_one:
                remaining_goals.remove(selected_goal)


def _load_run_args(
    config_path: str | Path,
    rollout_seed: int,
    device: str,
    low_level_policy_strategy: str = LowLevelPolicyStrategy.FULL_CONDITIONAL.value,
):
    with Path(config_path).open("r", encoding="utf-8") as config_file:
        raw_config = yaml.safe_load(config_file)
    if not isinstance(raw_config, dict):
        raise TypeError("Run config must contain a YAML mapping.")
    values = {}
    for key, entry in raw_config.items():
        if str(key).startswith("_"):
            continue
        values[key] = (
            entry["value"] if isinstance(entry, dict) and "value" in entry else entry
        )
    for key in ("lr", "optim_alpha", "optim_eps"):
        value = values.get(key)
        if isinstance(value, str):
            try:
                values[key] = float(value)
            except ValueError as error:
                raise ValueError(
                    f"Saved run config {key} must be numeric, got {value!r}."
                ) from error
    args = SimpleNamespace(**values)
    if not isinstance(getattr(args, "env_args", None), dict):
        raise TypeError("Saved run config must include an env_args mapping.")
    hierarchical = getattr(args, "hierarchical", None)
    if not isinstance(hierarchical, dict):
        raise TypeError("Saved run config must include a hierarchical mapping.")
    raw_task_edges = hierarchical.get("task_sequence")
    if not isinstance(raw_task_edges, (list, tuple)) or not raw_task_edges:
        raise ValueError("Hierarchical config must include a non-empty task_sequence.")
    task_edges = []
    for edge in raw_task_edges:
        if (
            not isinstance(edge, (list, tuple))
            or len(edge) != 2
            or any(not isinstance(state, (int, np.integer)) for state in edge)
        ):
            raise ValueError("Each hierarchical task edge must be a pair of integers.")
        task_edges.append([int(state) for state in edge])
    raw_capacities = getattr(args, "msg_budget_per_agent", None)
    if not isinstance(raw_capacities, (list, tuple)) or not raw_capacities:
        raise ValueError(
            "Saved run config must include msg_budget_per_agent as a non-empty list."
        )
    if any(
        isinstance(capacity, bool) or not isinstance(capacity, (int, np.integer))
        for capacity in raw_capacities
    ):
        raise TypeError("Communication capacities must be integer message budgets.")
    capacities = [int(capacity) for capacity in raw_capacities]
    n_agents = args.env_args.get("n_agents")
    if not isinstance(n_agents, (int, np.integer)) or isinstance(n_agents, bool):
        raise TypeError("Saved run config env_args must include integer n_agents.")
    if any(capacity < 0 or capacity >= n_agents for capacity in capacities):
        raise ValueError(
            "Communication capacities must be between zero and n_agents - 1."
        )

    args.env_args = dict(args.env_args)
    if "key" not in args.env_args:
        env_name = getattr(args, "env", None)
        if not isinstance(env_name, str) or not env_name:
            raise ValueError(
                "Saved run config must include env_args.key or a top-level env."
            )
        args.env_args["key"] = env_name
    args.env_args["msg_budget_per_agent"] = capacities
    args.seed = int(rollout_seed)
    args.env_args["seed"] = int(rollout_seed)
    args.runner = "episode"
    args.batch_size_run = 1
    args.test_nepisode = 1
    args.device = device
    args.use_cuda = device == "cuda"
    args.use_wandb = False
    args.use_sacred = False
    args.save_model = False
    args.save_test_replays = False
    args.n_test_replays_save = 0
    args.render = False
    args.live_render = False
    try:
        policy_strategy = LowLevelPolicyStrategy(low_level_policy_strategy)
    except ValueError as error:
        raise ValueError(
            f"Unsupported low-level policy strategy: {low_level_policy_strategy!r}."
        ) from error
    args.low_level_policy_strategy = policy_strategy.value
    args.condition_on_msg_budget = (
        policy_strategy == LowLevelPolicyStrategy.FULL_CONDITIONAL
    )
    args.condition_on_subtask = True
    args.subtask_contexts = task_edges
    args.unique_policy_per_msg_budget = (
        policy_strategy == LowLevelPolicyStrategy.PER_COMMS_LEVEL
    )
    return args


def _load_low_level_policy_strategy(
    artifact_root: str | Path | None,
) -> LowLevelPolicyStrategy:
    if artifact_root is None:
        return LowLevelPolicyStrategy.FULL_CONDITIONAL
    config_path = Path(artifact_root) / "hierarchical_config.json"
    if not config_path.is_file():
        return LowLevelPolicyStrategy.FULL_CONDITIONAL
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise TypeError("Saved hierarchical config must contain a JSON object.")
    return LowLevelPolicyStrategy(
        config.get(
            "low_level_policy_strategy",
            LowLevelPolicyStrategy.FULL_CONDITIONAL.value,
        )
    )


def _seed_rollout_randomness(seed: int) -> None:
    if seed < 0:
        raise ValueError("rollout_seed must be non-negative.")
    random.seed(seed)
    np.random.seed(seed % (2**32))
    th.manual_seed(seed)


def run_gymnasium_project_demo(
    *,
    config_path: str | Path,
    artifact_root: str | Path | None,
    seed: int,
    pg: float | None,
    context_id: str,
    rollout_seed: int,
    output_dir: str | Path,
    device: str = "cpu",
    record_video: bool = True,
    mock_policy: bool = False,
    mock_fail_after: int | None = None,
    mock_failure_delay_steps: int = 3,
) -> dict:
    if mock_fail_after is not None and mock_fail_after < 0:
        raise ValueError("mock_fail_after must be non-negative.")
    if mock_failure_delay_steps < 1:
        raise ValueError("mock_failure_delay_steps must be positive.")
    if mock_fail_after is not None and not mock_policy:
        raise ValueError("Mock failure injection requires mock_policy.")
    _seed_rollout_randomness(rollout_seed)
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    policy_strategy = (
        _load_low_level_policy_strategy(artifact_root)
        if not mock_policy
        else LowLevelPolicyStrategy.FULL_CONDITIONAL
    )
    run_args = _load_run_args(
        config_path,
        rollout_seed,
        device,
        policy_strategy.value,
    )
    if mock_policy:
        controller, task_route, mock_capacity = _build_mock_project_controller(
            run_args,
            rollout_seed,
        )
        manifest = None
        candidate_dir = None
    else:
        if artifact_root is None or pg is None:
            raise ValueError(
                "artifact_root and pg are required unless mock_policy is enabled."
            )
        controller, manifest, candidate_dir = load_project_policy(
            artifact_root,
            seed,
            pg,
            context_id,
        )
        task_route = []
        mock_capacity = None
    logger = _DemoLogger(output)
    run_args.local_results_path = str(output)
    run_args.unique_token = (
        f"project-rollout-mock-seed-{seed}-rollout-{rollout_seed}"
        if mock_policy
        else f"project-rollout-seed-{seed}-pg-{pg:.2f}"
    )
    run_args.run_name = run_args.unique_token

    artifacts = () if mock_policy else read_option_policy_manifest(artifact_root, seed)
    if not mock_policy and not artifacts:
        raise FileNotFoundError(
            f"No low-level option-policy artifacts found for seed {seed} "
            f"under {artifact_root}."
        )
    run_args, runner, _, _ = build_sim(run_args, logger)
    adapter = GymnasiumProjectAdapter(
        run_args,
        runner,
        artifacts,
        logger,
        record_video=record_video,
        mock_policy=mock_policy,
        mock_seed=rollout_seed,
        mock_fail_after=mock_fail_after,
        mock_failure_delay_steps=mock_failure_delay_steps,
    )
    try:
        summary = run_project_rollout(
            controller,
            adapter,
            trace_path=output / "project_rollout.jsonl",
            rollout_seed=rollout_seed,
            metadata={
                "artifact_root": (
                    str(Path(artifact_root).resolve())
                    if artifact_root is not None
                    else None
                ),
                "seed": int(seed),
                "pg": float(pg) if pg is not None else None,
                "context_id": "mock" if mock_policy else context_id,
                "candidate_dir": (
                    str(candidate_dir) if candidate_dir is not None else None
                ),
                "candidate_status": (
                    "mock_policy" if manifest is None else manifest["status"]
                ),
                "policy_source": (
                    "mock_shortest_path" if mock_policy else "synthesized"
                ),
                "task_edges": [list(edge) for edge in task_route],
                "communication_capacity": mock_capacity,
                "mock_fail_after": mock_fail_after,
                "mock_failure_delay_steps": (
                    mock_failure_delay_steps if mock_fail_after is not None else None
                ),
            },
        )
    finally:
        adapter.close()
    summary["video_paths"] = logger.video_paths
    merged_video = (
        _merge_project_videos(
            logger.video_paths,
            output / "project_rollout.mp4",
        )
        if record_video
        else None
    )
    summary["merged_video_path"] = (
        str(merged_video) if merged_video is not None else None
    )
    summary_path = output / "project_rollout_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Saved W&B run config.yaml.")
    parser.add_argument("--artifact-root")
    parser.add_argument("--seed", required=True, type=int, help="Experiment seed.")
    parser.add_argument("--pg", type=float)
    parser.add_argument("--context-id", default="unified")
    parser.add_argument("--rollout-seed", type=int, default=0)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument(
        "--mock-policy",
        action="store_true",
        help="Use a shortest-path policy instead of synthesized policy artifacts.",
    )
    parser.add_argument(
        "--mock-fail-after",
        type=int,
        help="After this many successful mock subtasks, force the next subtask to time out.",
    )
    parser.add_argument(
        "--mock-failure-delay-steps",
        type=int,
        help="Take this many safe mock-policy steps before stalling (default: 3).",
    )
    args = parser.parse_args(argv)
    if args.device == "cuda" and not th.cuda.is_available():
        raise RuntimeError("CUDA was requested for the rollout but is unavailable.")
    if not args.mock_policy and (args.artifact_root is None or args.pg is None):
        parser.error("--artifact-root and --pg are required without --mock-policy.")
    if args.mock_fail_after is not None and not args.mock_policy:
        parser.error("--mock-fail-after requires --mock-policy.")
    if args.mock_failure_delay_steps is not None and args.mock_fail_after is None:
        parser.error("--mock-failure-delay-steps requires --mock-fail-after.")
    if args.mock_fail_after is not None and args.mock_fail_after < 0:
        parser.error("--mock-fail-after must be non-negative.")
    if args.mock_failure_delay_steps is not None and args.mock_failure_delay_steps < 1:
        parser.error("--mock-failure-delay-steps must be positive.")
    summary = run_gymnasium_project_demo(
        config_path=args.config,
        artifact_root=args.artifact_root,
        seed=args.seed,
        pg=args.pg,
        context_id=args.context_id,
        rollout_seed=args.rollout_seed,
        output_dir=args.output_dir,
        device=args.device,
        record_video=not args.no_video,
        mock_policy=args.mock_policy,
        mock_fail_after=args.mock_fail_after,
        mock_failure_delay_steps=(
            args.mock_failure_delay_steps
            if args.mock_failure_delay_steps is not None
            else 3
        ),
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
