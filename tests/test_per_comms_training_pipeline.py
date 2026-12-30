import json
from concurrent.futures import Future
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml


class _InlineExecutor:
    def __init__(self, **_kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc_value, _traceback):
        return False

    def submit(self, function, *args, **kwargs):
        future = Future()
        try:
            future.set_result(function(*args, **kwargs))
        except Exception as exc:  # noqa: BLE001 - mimic executor Future behavior.
            future.set_exception(exc)
        return future


@pytest.mark.parametrize(
    ("resume_mode", "resume_timestep", "expected_timestep"),
    [
        ("latest", None, 20),
        ("specific_timestep", 10, 10),
    ],
)
def test_per_comms_resume_selects_latest_or_exact_timestep(
    tmp_path,
    resume_mode,
    resume_timestep,
    expected_timestep,
):
    from src.simulation.unified_hierarchical_runner import (
        _load_per_comms_resume_checkpoint,
    )

    source_root = tmp_path / "source"
    checkpoint_root = source_root / "per_comms_level" / "budget_1" / "resume_checkpoints"
    for timestep in (10, 20):
        checkpoint_dir = checkpoint_root / f"t_env_{timestep}"
        checkpoint_dir.mkdir(parents=True)
        (checkpoint_dir / "resume_metadata.json").write_text(
            json.dumps(
                {
                    "version": 1,
                    "t_env": timestep,
                    "seed": 41,
                    "capacity": 1.0,
                    "policy_config_hash": "budget-1",
                    "resume_config_hash": "config-hash",
                }
            ),
            encoding="utf-8",
        )

    class Learner:
        def load_models(self, path):
            self.loaded_path = path

    class Runner:
        t_env = 0

    learner = Learner()
    runner = Runner()
    loaded_timestep = _load_per_comms_resume_checkpoint(
        learner=learner,
        runner=runner,
        source_root=str(source_root),
        budget_token="1",
        resume_mode=resume_mode,
        resume_timestep=resume_timestep,
        policy_seed=41,
        capacity=1.0,
        policy_config_hash="budget-1",
        resume_config_hash="config-hash",
    )

    assert loaded_timestep == expected_timestep
    assert runner.t_env == expected_timestep
    assert learner.loaded_path.endswith(f"t_env_{expected_timestep}")


def test_per_comms_resume_rejects_incompatible_policy_configuration(tmp_path):
    from src.simulation.unified_hierarchical_runner import (
        _load_per_comms_resume_checkpoint,
    )

    checkpoint_dir = (
        tmp_path
        / "source"
        / "per_comms_level"
        / "budget_1"
        / "resume_checkpoints"
        / "t_env_20"
    )
    checkpoint_dir.mkdir(parents=True)
    (checkpoint_dir / "resume_metadata.json").write_text(
        json.dumps(
            {
                "version": 1,
                "t_env": 20,
                "seed": 41,
                "capacity": 1.0,
                "policy_config_hash": "budget-1",
                "resume_config_hash": "old-config",
            }
        ),
        encoding="utf-8",
    )

    class Learner:
        def load_models(self, _path):
            pytest.fail("incompatible checkpoints must not be loaded")

    class Runner:
        t_env = 0

    with pytest.raises(ValueError, match="resume_config_hash"):
        _load_per_comms_resume_checkpoint(
            learner=Learner(),
            runner=Runner(),
            source_root=str(tmp_path / "source"),
            budget_token="1",
            resume_mode="latest",
            resume_timestep=None,
            policy_seed=41,
            capacity=1.0,
            policy_config_hash="budget-1",
            resume_config_hash="current-config",
        )


@pytest.mark.parametrize(
    ("algorithm_config", "runner"),
    [
        ("maic", "episode"),
        ("maic_jax", "episode"),
        ("maic_jax", "jax_vmap"),
    ],
)
def test_tiny_real_per_comms_pipeline_trains_logs_replays_and_calibrates(
    algorithm_config, runner, tmp_path, monkeypatch
):
    monkeypatch.setattr(torch, "compile", lambda model, **_kwargs: model)
    from src.main import experiment_main, get_run_config
    from src.simulation import unified_hierarchical_runner
    from src.utils.logging import get_logger

    monkeypatch.setattr(
        unified_hierarchical_runner,
        "ProcessPoolExecutor",
        _InlineExecutor,
    )
    logged_plot_prefixes = []
    log_wandb_plot_paths = unified_hierarchical_runner._log_wandb_plot_paths

    def record_plot_prefix(logger, paths, t_env, key_prefix):
        logged_plot_prefixes.append(key_prefix)
        log_wandb_plot_paths(logger, paths, t_env, key_prefix)

    monkeypatch.setattr(
        unified_hierarchical_runner,
        "_log_wandb_plot_paths",
        record_plot_prefix,
    )
    seed = 41
    artifact_root = tmp_path / "hierarchical_artifacts"
    navigation_config = tmp_path / "tiny_navigation.yaml"
    navigation_config.write_text(
        yaml.safe_dump(
            {
                "n_agents": 3,
                "exchangeable_agents": True,
                "mdp": {
                    "initial_state": 0,
                    "states": [0, 1, 2],
                    "goal_states": [2],
                    "transitions": [
                        {"from_state": 0, "to_state": 1},
                        {"from_state": 1, "to_state": 2},
                    ],
                },
                "tasks": [
                    {
                        "id": "0_to_1",
                        "from_state": 0,
                        "to_state": 1,
                        "goal_assignment": "one_to_one",
                        "goal_positions": [[3, 1], [3, 2], [3, 3]],
                        "init_state_dist": {
                            "states": [[[1, 1], [1, 2], [1, 3]]],
                            "probs": [1.0],
                        },
                        "near_goal_init_state_dist": {
                            "states": [[[2, 1], [2, 2], [2, 3]]],
                            "probs": [1.0],
                        },
                    },
                    {
                        "id": "1_to_2",
                        "from_state": 1,
                        "to_state": 2,
                        "goal_assignment": "one_to_one",
                        "goal_positions": [[4, 1], [4, 2], [4, 3]],
                        "init_state_dist": {
                            "states": [[[3, 1], [3, 2], [3, 3]]],
                            "probs": [1.0],
                        },
                        "near_goal_init_state_dist": {
                            "states": [[[3, 1], [3, 2], [3, 3]]],
                            "probs": [1.0],
                        },
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    config = get_run_config(
        [
            "src/main.py",
            f"--config={algorithm_config}",
            "--env-config=team-nav-v0",
        ]
    )
    config.update(
        {
            "seed": seed,
            "use_wandb": False,
            "runner": runner,
            "batch_size_run": 1,
            "batch_size": 1,
            "buffer_size": 8,
            "t_max": 1,
            "test_interval": 100,
            "test_nepisode": 1,
            "n_test_replays_save": 1,
            "save_test_replays": True,
            "save_model": algorithm_config == "maic" and runner == "episode",
            "learner_log_interval": 1,
            "runner_log_interval": 1,
            "artifact_root": str(artifact_root),
            "msg_budget_per_agent": [0, 1],
            "hierarchical": {
                "policy_scope": "shared_across_contexts",
                "low_level_policy_strategy": "per_comms_level",
                "per_comms_level_workers": 2,
                "task_sequence": [[0, 1], [1, 2]],
                "pg_values": [0.1],
                "epsilon_est": 0.1,
                "beta": 0.95,
                "epsilon_p": 0.2,
                "n_calibration_episodes": 2,
                "held_out_episodes": 1,
                "max_iterations": 1,
            },
        }
    )
    env_navigation_config = navigation_config
    map_name = None
    if runner == "jax_vmap":
        env_navigation_config = (
            Path(__file__).parents[1]
            / "submodules"
            / "gym-multigrid"
            / "gym_multigrid"
            / "envs"
            / "maps"
            / "team_navigation"
            / "navigation_two_hallway_merge_3_agents.yaml"
        )
        map_name = "2h_merge_project_goal_3_agents"
    config["env_args"].update(
        {
            "key": "team-nav-v0",
            "hierarchical": True,
            "navigation_config": str(env_navigation_config),
            "map_name": map_name,
            "n_agents": 3,
            "n_agents_delay": 1,
            "team_delay_prob": 0.5,
            "width": 6,
            "height": 5,
            "max_episode_steps": 2,
            "goal_type": "simultaneous_arrival",
            "terminate_on_task_completed": True,
            "msg_budget_per_agent": [0, 1],
            "navigation_start_curriculum": {
                "enabled": True,
                "initial_near_goal_probability": 1.0,
                "final_near_goal_probability": 1.0,
            },
        }
    )
    if runner == "jax_vmap":
        config["env_args"]["reward_config"] = {
            "simultaneous_goal_reward_type": "per_step_arrival_group_size"
        }

    experiment_main(config, get_logger("tiny-per-comms-pipeline-smoke"))

    budget_roots = list((artifact_root / "per_comms_level").glob("budget_*"))
    assert len(budget_roots) == 2
    for budget_root in budget_roots:
        metrics = pd.read_csv(budget_root / "training_metrics.csv")
        budget_token = budget_root.name.removeprefix("budget_")
        loss_metrics = metrics.loc[
            metrics["key"] == f"metrics/loss/comms_level_{float(budget_token)}",
            "value",
        ]
        assert not loss_metrics.empty
        assert np.isfinite(loss_metrics.to_numpy()).all()

        evaluation_metric_keys = set(
            metrics.loc[metrics["key"].str.startswith("metrics/test_"), "key"]
        )
        training_near_goal_key = (
            f"metrics/near_goal_start_mean/comms_level_{float(budget_token)}"
        )
        training_near_goal = metrics.loc[
            metrics["key"] == training_near_goal_key,
            "value",
        ]
        assert not training_near_goal.empty
        assert training_near_goal.eq(1.0).all()
        evaluation_near_goal = metrics.loc[
            metrics["key"].str.startswith("metrics/test_near_goal_start_mean/"),
            "value",
        ]
        assert not evaluation_near_goal.empty
        assert evaluation_near_goal.eq(0.0).all()
        assert any(
            key.startswith("metrics/test_return_mean/subtask_")
            and key.endswith(f"/comms_level_{float(budget_token)}")
            for key in evaluation_metric_keys
        )
        assert any(
            key.startswith("metrics/test_task_completed_mean/subtask_")
            and key.endswith(f"/comms_level_{float(budget_token)}")
            for key in evaluation_metric_keys
        )
        aggregate_return_key = (
            f"metrics/test_return_mean/comms_level_{float(budget_token)}"
        )
        assert aggregate_return_key in evaluation_metric_keys
        aggregate_returns = metrics.loc[metrics["key"] == aggregate_return_key]
        assert not aggregate_returns.empty
        for _, aggregate_row in aggregate_returns.iterrows():
            context_returns = metrics.loc[
                metrics["key"].str.startswith("metrics/test_return_mean/subtask_")
                & metrics["t_env"].eq(aggregate_row["t_env"]),
                "value",
            ].to_numpy()
            assert len(context_returns) == 2
            assert np.isclose(aggregate_row["value"], context_returns.mean())
        assert any(
            key.startswith("metrics/test_episode_had_delay_mean/subtask_")
            and key.endswith(f"/comms_level_{float(budget_token)}")
            for key in evaluation_metric_keys
        )

        context_samples = pd.read_csv(
            budget_root / f"training_context_samples_seed_{seed}.csv"
        )
        assert context_samples["n_training_episodes"].sum() >= 1
        assert set(
            context_samples["hl_task"].map(lambda value: tuple(json.loads(value)))
        ) <= {
            (0, 1),
            (1, 2),
        }

        checkpoint_evaluations = pd.read_csv(
            budget_root / f"training_checkpoint_eval_seed_{seed}.csv"
        )
        assert set(checkpoint_evaluations["hl_task"]) == {"[0, 1]", "[1, 2]"}
        assert set(checkpoint_evaluations["test_n_episodes"]) == {1}
        assert "test_return_mean" in checkpoint_evaluations
        assert "test_return_std" in checkpoint_evaluations
        assert list((budget_root / "replays_saved").rglob("*.mp4"))
        assert (
            budget_root / "option_calibration" / f"seed_{seed}" / "calibration.json"
        ).is_file()

    high_level_root = artifact_root / f"seed_{seed}" / "high_level"
    assert (artifact_root / f"seed_{seed}" / "pg_frontier.csv").is_file()
    assert (high_level_root / "frontier.csv").is_file()
    merged_training_eval = pd.read_csv(
        artifact_root / f"training_checkpoint_eval_seed_{seed}.csv"
    )
    assert set(merged_training_eval["msg_budget_per_agent"]) == {0, 1}
    assert (
        artifact_root
        / "comms_eval"
        / f"seed_{seed}"
        / "per_comms_level"
        / "training"
        / "test_task_completed_mean.png"
    ).is_file()
    assert (
        artifact_root
        / "comms_eval"
        / f"seed_{seed}"
        / "per_comms_level"
        / "training"
        / "test_return_mean.png"
    ).is_file()
    assert logged_plot_prefixes.count(f"comms_eval_figs/seed_{seed}/training") == 1
    assert logged_plot_prefixes.count(f"comms_eval_figs/seed_{seed}/final") == 1
    assert not any("/comms_level_" in prefix for prefix in logged_plot_prefixes)
    budget_root = budget_roots[0]
    phase_manifest = json.loads(
        (budget_root / "seed_41" / "run_phase.json").read_text(encoding="utf-8")
    )
    assert phase_manifest["phase"] == "per_comms_level_policy_frozen"

    if algorithm_config == "maic" and runner == "episode":
        source_budget_root = budget_roots[0]
        source_checkpoints = sorted(
            (source_budget_root / "resume_checkpoints").glob("t_env_*")
        )
        assert source_checkpoints
        source_timestep = json.loads(
            (source_checkpoints[-1] / "resume_metadata.json").read_text(
                encoding="utf-8"
            )
        )["t_env"]

        resumed_config = deepcopy(config)
        resumed_root = tmp_path / "resumed_hierarchical_artifacts"
        resumed_config.update(
            {
                "artifact_root": str(resumed_root),
                "resume_artifact_root": str(artifact_root),
                "t_max": source_timestep + 1,
            }
        )
        resumed_config["hierarchical"]["resume"] = "latest"
        experiment_main(
            resumed_config,
            get_logger("tiny-per-comms-pipeline-resume-smoke"),
        )

        resumed_budget_roots = list((resumed_root / "per_comms_level").glob("budget_*"))
        assert len(resumed_budget_roots) == 2
        for resumed_budget_root in resumed_budget_roots:
            samples = pd.read_csv(
                resumed_budget_root / f"training_context_samples_seed_{seed}.csv"
            )
            assert not samples.empty
            assert set(samples["window_start_t_env"]) == {source_timestep}
