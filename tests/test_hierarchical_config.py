from types import SimpleNamespace

import pandas as pd
import pytest

from src.simulation.hierarchical_config import (
    HierarchicalPolicyScope,
    HierarchicalResumeMode,
    LowLevelPolicyStrategy,
    UnifiedHierarchicalConfig,
    UnifiedRunIdentity,
    extract_unified_hierarchical_config,
)
from src.simulation.hierarchical_types import (
    CalibrationOutcome,
    CalibrationRow,
    CertificateStatus,
    ContextKey,
    HighLevelCandidate,
    OptionSettingKey,
    PolicyScope,
)
from src.simulation.run import Simulation, UnifiedHierarchicalSeedRunner


def test_ours_outcome_label_exposes_infeasible_and_failed_searches():
    from src.simulation.unified_hierarchical_runner import _ours_outcome_label

    assert _ours_outcome_label(None, 0.9, 0.05, "infeasible") == ("N/A (infeasible)")
    assert _ours_outcome_label(None, 0.9, 0.05, "search_failed") == (
        "N/A (search failed)"
    )


def test_navigation_state_support_can_be_aggregated_explicitly():
    from src.simulation.unified_hierarchical_runner import (
        _flatten_navigation_states,
    )

    reset_options = {
        "aggregate_initial_states": True,
        "navigation_init_state_dist": {
            "states": [
                [[2, 2], [1, 1]],
                [[1, 1], [2, 2]],
                [[1, 1], [3, 3]],
            ],
            "probs": [1 / 3, 1 / 3, 1 / 3],
        },
    }
    assert _flatten_navigation_states(reset_options) == (
        (1, 1, 2, 2),
        (1, 1, 3, 3),
    )
    reset_options["aggregate_initial_states"] = False
    assert len(_flatten_navigation_states(reset_options)) == 3


def test_per_comms_level_worker_limit_is_validated_and_serialized():
    config = UnifiedHierarchicalConfig.from_mapping(
        {
            "task_sequence": [[0, 1]],
            "per_comms_level_workers": 2,
        }
    )

    assert config.per_comms_level_workers == 2
    assert config.to_dict()["per_comms_level_workers"] == 2
    assert config.resolve_per_comms_level_workers(3) == 2
    default_config = UnifiedHierarchicalConfig.from_mapping(
        {
            "task_sequence": [[0, 1]],
            "low_level_policy_strategy": "per_comms_level",
        }
    )
    assert default_config.per_comms_level_workers is None
    assert default_config.to_dict()["per_comms_level_workers"] is None
    assert default_config.resolve_per_comms_level_workers(3) == 3
    assert default_config.resolve_per_comms_level_workers(1) == 1
    with pytest.raises(TypeError, match="per_comms_level_workers"):
        UnifiedHierarchicalConfig(
            task_sequence=((0, 1),),
            per_comms_level_workers=0,
        )


def test_per_comms_worker_default_resolves_to_available_capacity_count(tmp_path):
    import json

    simulation = SimpleNamespace(
        args=SimpleNamespace(
            env="team-nav-v0",
            env_args={},
            msg_budget_per_agent=[0, 1, 2],
        ),
        runner=SimpleNamespace(),
        logger=SimpleNamespace(),
    )
    runner = UnifiedHierarchicalSeedRunner(simulation)
    runner.run_real_seed = lambda config, _root: config.per_comms_level_workers
    config = UnifiedHierarchicalConfig.from_mapping(
        {
            "task_sequence": [[0, 1]],
            "low_level_policy_strategy": "per_comms_level",
        }
    )

    resolved_workers = runner.run(config, str(tmp_path))

    assert resolved_workers == 3
    saved_config = json.loads(
        (tmp_path / "hierarchical_config.json").read_text(encoding="utf-8")
    )
    assert saved_config["per_comms_level_workers"] == 3


def test_unified_simulation_defers_runner_build(monkeypatch):
    build_calls = []

    monkeypatch.setattr(
        "src.simulation.run_legacy.build_sim",
        lambda *args, **kwargs: build_calls.append((args, kwargs)),
    )

    logger = SimpleNamespace()
    simulation = object.__new__(Simulation)
    simulation._dependent_cm_total_t_env = 0
    simulation._parse_config = lambda _config, _log: SimpleNamespace(
        hierarchical={"task_sequence": [[0, 1]]},
        test_nepisode=50,
    )
    simulation._build_logger = lambda _args, _config, _log: logger

    Simulation.__init__(simulation, {}, logger)

    assert build_calls == []
    assert simulation.runner.t_env == 0
    assert simulation.buffer is None
    assert simulation.learner is None


def test_legacy_simulation_still_builds_runner(monkeypatch):
    build_calls = []
    runner = SimpleNamespace(t_env=0, batch_size=10)
    buffer = SimpleNamespace()
    learner = SimpleNamespace()

    def fake_build(_args, _logger):
        build_calls.append("built")
        return _args, runner, buffer, learner

    monkeypatch.setattr("src.simulation.run_legacy.build_sim", fake_build)

    simulation = object.__new__(Simulation)
    simulation._parse_config = lambda _config, _log: SimpleNamespace(
        hierarchical=None,
        test_nepisode=50,
        batch_size_run=10,
    )
    simulation._build_logger = lambda _args, _config, _log: SimpleNamespace()

    Simulation.__init__(simulation, {}, SimpleNamespace())

    assert build_calls == ["built"]
    assert simulation.runner is runner
    assert simulation.buffer is buffer
    assert simulation.learner is learner
    assert simulation.n_eval_eps == 5


def test_best_ours_candidate_falls_back_to_lowest_cost_candidate():
    from src.simulation.hierarchical_types import (
        CertificateStatus,
        ContextKey,
        HighLevelCandidate,
        PolicyScope,
    )
    from src.simulation.unified_hierarchical_runner import _best_ours_candidate

    context = ContextKey("unified", PolicyScope.SHARED_ACROSS_CONTEXTS, 101)
    candidates = (
        HighLevelCandidate(
            context_key=context,
            goal_probability_spec=0.85,
            empirical_goal_probability=0.70,
            empirical_cost=0.80,
            status=CertificateStatus.NO_CERTIFIED_CANDIDATE,
            iteration=0,
        ),
        HighLevelCandidate(
            context_key=context,
            goal_probability_spec=0.85,
            empirical_goal_probability=0.75,
            empirical_cost=0.60,
            status=CertificateStatus.NO_CERTIFIED_CANDIDATE,
            iteration=1,
        ),
    )

    result = SimpleNamespace(
        selected_candidate=None,
        candidates=candidates,
    )

    fallback = _best_ours_candidate(result)

    assert fallback is candidates[1]


def test_wandb_logging_helpers_log_tables_and_pngs(tmp_path):
    from src.simulation.unified_hierarchical_runner import (
        _log_wandb_plot_paths,
        _log_wandb_table,
    )

    calls = []
    logger = SimpleNamespace(
        log_table=lambda **kwargs: calls.append(("table", kwargs)),
        log_image=lambda path, t, key: calls.append(("image", path, t, key)),
    )
    frame = pd.DataFrame([{"seed": 101, "pg": 0.55}])
    png_path = tmp_path / "frontier.png"
    png_path.write_bytes(b"png")

    _log_wandb_table(logger, "high_level_tables/frontier", frame, 100)
    _log_wandb_plot_paths(
        logger,
        [str(png_path), str(tmp_path / "frontier.pdf")],
        100,
        "high_level_figs/seed_101/success_vs_cost",
    )

    assert calls[0][0] == "table"
    assert calls[0][1]["key"] == "high_level_tables/frontier"
    assert calls[1][0:4] == (
        "image",
        str(png_path),
        100,
        "high_level_figs/seed_101/success_vs_cost/frontier",
    )


def test_unified_hierarchical_config_validates_merge_dag_and_margin():
    config = UnifiedHierarchicalConfig(
        task_sequence=((0, 1), (0, 2), (1, 3), (2, 3), (3, 4)),
        policy_scope=HierarchicalPolicyScope.SHARED_ACROSS_CONTEXTS,
        pg_values=(0.65, 0.60),
        epsilon_est=0.05,
        beta=0.95,
        epsilon_p=0.20,
        n_calibration_episodes=100,
        max_iterations=3,
        resume=HierarchicalResumeMode.NONE,
    )

    assert config.pg_values == (0.60, 0.65)
    assert config.n_max == 3
    assert config.delta_p == pytest.approx(1 - 0.95**3)
    assert config.policy_scope == HierarchicalPolicyScope.SHARED_ACROSS_CONTEXTS


def test_n_max_is_derived_from_task_sequence_and_rejects_underestimates():
    task_sequence = [[0, 1], [0, 3], [1, 2], [3, 2], [2, 4]]
    config = UnifiedHierarchicalConfig.from_mapping(
        {
            "task_sequence": task_sequence,
            "epsilon_est": 0.01,
            "epsilon_p": 0.05,
        }
    )

    assert config.n_max == 3
    assert config.delta_p == pytest.approx(1 - 0.99**3)
    with pytest.raises(ValueError, match="longest path"):
        UnifiedHierarchicalConfig.from_mapping(
            {
                "task_sequence": task_sequence,
                "n_max": 2,
                "epsilon_est": 0.01,
                "epsilon_p": 0.05,
            }
        )


def test_low_level_policy_strategy_defaults_to_full_conditional_and_is_configurable():
    default_config = UnifiedHierarchicalConfig(task_sequence=((0, 1),))
    assert (
        default_config.low_level_policy_strategy
        == LowLevelPolicyStrategy.FULL_CONDITIONAL
    )

    config = extract_unified_hierarchical_config(
        {
            "hierarchical": {
                "task_sequence": [[0, 1]],
                "low_level_policy_strategy": "per_comms_level",
            }
        }
    )

    assert config is not None
    assert config.low_level_policy_strategy == LowLevelPolicyStrategy.PER_COMMS_LEVEL
    assert config.to_dict()["low_level_policy_strategy"] == "per_comms_level"


def test_low_level_modes_require_artifact_resume():
    for mode in ("calibration_only", "evaluation_only"):
        with pytest.raises(ValueError, match="loaded option artifact"):
            UnifiedHierarchicalConfig(
                task_sequence=((0, 1),),
                resume=HierarchicalResumeMode.NONE,
                low_level_mode=mode,
                epsilon_p=0.20,
            )

    for mode in ("train", "calibration_only", "evaluation_only"):
        config = UnifiedHierarchicalConfig(
            task_sequence=((0, 1),),
            resume=(
                HierarchicalResumeMode.LATEST
                if mode != "train"
                else HierarchicalResumeMode.NONE
            ),
            low_level_mode=mode,
            epsilon_p=0.20,
        )
        assert config.to_dict()["low_level_mode"] == mode


def test_unified_hierarchical_config_validates_specific_resume():
    config = UnifiedHierarchicalConfig(
        task_sequence=((0, 1),),
        resume=HierarchicalResumeMode.SPECIFIC_TIMESTEP,
        resume_timestep=50,
        epsilon_p=0.20,
    )

    assert config.resume_timestep == 50
    assert config.to_dict()["resume_timestep"] == 50

    with pytest.raises(ValueError, match="resume_timestep"):
        UnifiedHierarchicalConfig(
            task_sequence=((0, 1),),
            resume=HierarchicalResumeMode.SPECIFIC_TIMESTEP,
        )


def test_per_context_policy_requires_explicit_contexts():
    with pytest.raises(ValueError, match="requires contexts"):
        UnifiedHierarchicalConfig(
            task_sequence=((0, 1),),
            policy_scope=HierarchicalPolicyScope.PER_CONTEXT,
            epsilon_p=0.20,
        )

    config = UnifiedHierarchicalConfig(
        task_sequence=((0, 1),),
        policy_scope=HierarchicalPolicyScope.PER_CONTEXT,
        contexts=("map-a", "map-b"),
        epsilon_p=0.20,
    )
    assert config.contexts == ("map-a", "map-b")


def test_unified_hierarchical_config_rejects_cycle_and_small_margin():
    with pytest.raises(ValueError, match="acyclic"):
        UnifiedHierarchicalConfig(
            task_sequence=((0, 1), (1, 0)),
            epsilon_p=0.10,
        )

    with pytest.raises(ValueError, match="epsilon_p"):
        UnifiedHierarchicalConfig(
            task_sequence=((0, 1),),
            epsilon_est=0.05,
            epsilon_p=0.01,
        )


def test_unified_hierarchical_config_from_mapping_and_dag_validation():
    config = extract_unified_hierarchical_config(
        {
            "hierarchical": {
                "task_sequence": [[0, 1], [0, 2], [1, 3], [2, 3], [3, 4]],
                "policy_scope": "shared_across_contexts",
                "pg_values": [0.60, 0.65],
                "epsilon_est": 0.05,
                "beta": 0.95,
                "epsilon_p": 0.20,
                "n_calibration_episodes": 100,
                "max_iterations": 3,
                "resume": "none",
            }
        }
    )

    assert config is not None
    assert config.task_sequence == (
        (0, 1),
        (0, 2),
        (1, 3),
        (2, 3),
        (3, 4),
    )
    assert config.pg_values == (0.60, 0.65)


def test_unified_hierarchical_config_validation_against_m_est():
    config = UnifiedHierarchicalConfig(
        task_sequence=((0, 1),),
        n_calibration_episodes=100,
        epsilon_p=0.10,
    )

    config.validate_calibration_count(100)
    with pytest.raises(ValueError, match="n_calibration_episodes"):
        config.validate_calibration_count(101)


def test_unified_run_identity_has_seed_isolated_artifact_key():
    identity = UnifiedRunIdentity(
        experiment="exp49",
        time_id="exp49_test",
        scenario="01",
        seed=101,
    )

    assert identity.artifact_key == "exp49_test/01/seed_101"


def test_unified_run_dispatches_through_seed_runner(tmp_path, monkeypatch):
    simulation = object.__new__(Simulation)
    simulation.args = SimpleNamespace(
        local_results_path=str(tmp_path),
        time_id="exp49_test",
        unique_token="exp49_token",
        seed=101,
    )
    simulation.runner = SimpleNamespace()
    simulation.logger = SimpleNamespace(
        info=lambda *args, **kwargs: None,
    )

    config = UnifiedHierarchicalConfig(
        task_sequence=((0, 1), (0, 2), (1, 3), (2, 3), (3, 4)),
        pg_values=(0.60, 0.65),
        epsilon_est=0.05,
        beta=0.95,
        epsilon_p=0.20,
        n_calibration_episodes=100,
        max_iterations=3,
        resume=HierarchicalResumeMode.NONE,
    )

    dispatched = {}

    def fake_run(self, hierarchical_config, artifact_root):
        dispatched["config"] = hierarchical_config
        dispatched["artifact_root"] = artifact_root

    monkeypatch.setattr(UnifiedHierarchicalSeedRunner, "run", fake_run)
    simulation._run_unified_hierarchical(config)

    assert dispatched["config"] is config
    assert dispatched["artifact_root"].endswith(
        "hierarchical_artifacts/exp49_test/seed_101"
    ) or dispatched["artifact_root"].endswith(
        "hierarchical_artifacts/exp49_test/seed_101/"
    )


def test_run_sanity_check_normalizes_hierarchical_alias_and_margin():
    simulation = object.__new__(Simulation)
    config = {
        "use_cuda": False,
        "test_nepisode": 2,
        "batch_size_run": 1,
        "hl_env": {
            "task_sequence": [[0, 1], [1, 2]],
            "pg_values": [0.60],
            "epsilon_est": 0.05,
            "n_max": 2,
            "epsilon_p": 0.10,
        },
    }

    normalized = simulation._args_sanity_check(
        config,
        SimpleNamespace(warning=lambda *args, **kwargs: None),
    )

    assert "hl_env" not in normalized
    assert normalized["hierarchical"]["task_sequence"] == [[0, 1], [1, 2]]
    assert normalized["hierarchical"]["epsilon_p"] == 0.10


def test_run_sanity_check_preserves_hierarchical_test_episode_count():
    simulation = object.__new__(Simulation)
    logger = SimpleNamespace(warning=lambda *args, **kwargs: None)
    config = {
        "use_cuda": False,
        "test_nepisode": 10,
        "batch_size_run": 15,
        "hierarchical": {"task_sequence": [[0, 1]]},
    }

    normalized = simulation._args_sanity_check(config, logger)

    assert normalized["test_nepisode"] == 10

    legacy_normalized = simulation._args_sanity_check(
        {
            "use_cuda": False,
            "test_nepisode": 10,
            "batch_size_run": 15,
        },
        logger,
    )

    assert legacy_normalized["test_nepisode"] == 15


def test_real_candidate_held_out_runs_one_episode_per_selected_option():
    from src.simulation.unified_hierarchical_runner import (
        _evaluate_real_candidate_held_out,
    )

    class _Mac:
        msg_budget_per_agent = 1.0

        def __init__(self):
            self.agent = SimpleNamespace(
                load_state_dict=lambda weights: None,
            )

    class _Runner:
        batch_size = 1

        def __init__(self):
            self.test_returns = []
            self.test_stats = {}
            self.mac = _Mac()

        def get_env_attr(self, name):
            return False

        def set_env_attr(self, name, value):
            return None

        def run(self, test_mode, return_log_stats, reset_options):
            final_info = {
                "task_completed": True,
                "final_state": ((1, 1), (1, 3), (1, 5)),
            }
            return {
                "final_info": final_info,
                "final_infos": [final_info],
            }

    runner_self = SimpleNamespace(
        args=SimpleNamespace(
            env_args={
                "navigation_config": (
                    "submodules/gym-multigrid/gym_multigrid/envs/maps/"
                    "team_navigation/navigation_branching_small_hall.yaml"
                )
            },
        ),
        runner=_Runner(),
    )
    candidate = HighLevelCandidate(
        context_key=ContextKey(
            "held-out-test",
            PolicyScope.SHARED_ACROSS_CONTEXTS,
            101,
        ),
        goal_probability_spec=0.60,
        empirical_goal_probability=1.0,
        empirical_cost=1.0,
        status=CertificateStatus.CERTIFIED,
        iteration=0,
        task_policy=pd.DataFrame.from_records(
            [
                {
                    "state": 0,
                    "next_state": 1,
                    "occupancy": 1.0,
                    "action_probability": 1.0,
                }
            ]
        ),
        comms_budget_policy=pd.DataFrame.from_records(
            [
                {
                    "state": 0,
                    "next_state": 1,
                    "msg_budget_per_agent": 1.0,
                    "action_probability": 1.0,
                }
            ]
        ),
    )
    calibration_rows = (
        CalibrationRow(
            setting=OptionSettingKey((0, 1), 1.0, (0, 0)),
            outcomes=(CalibrationOutcome.success((1, 0)),),
            seed=101,
        ),
    )

    held_out_results, held_out_summaries = _evaluate_real_candidate_held_out(
        runner_self,
        seed=101,
        pg=0.60,
        candidate=candidate,
        task_edges=((0, 1),),
        capacities=(1.0,),
        calibration_rows=calibration_rows,
        policy_bank={
            (0, 1, 1.0, 101): {"agent.weight": object()},
        },
        root_state=0,
        goal_states=(1,),
        n_episodes=3,
    )

    assert len(held_out_results) == 3
    assert all(result.project_success for result in held_out_results)
    assert all(
        result.row_key.episode_index == index
        for index, result in enumerate(held_out_results)
    )
    assert held_out_summaries[0]["n_episodes"] == 3


def test_per_comms_level_held_out_evaluation_switches_budget_and_weights(
    monkeypatch,
):
    from src.simulation.unified_hierarchical_runner import (
        _evaluate_real_candidate_held_out,
    )

    class _Agent:
        def __init__(self):
            self.loaded_weights = []

        def load_state_dict(self, weights):
            self.loaded_weights.append(weights["agent.weight"])

    class _Mac:
        def __init__(self):
            self.msg_budget_per_agent = -1
            self.agent = _Agent()

    class _Runner:
        batch_size = 1

        def __init__(self):
            self.env = SimpleNamespace(terminate_on_task_completed=False)
            self.test_returns = []
            self.test_stats = {}
            self.mac = _Mac()
            self.budget_weight_pairs = []

        def run(self, test_mode, return_log_stats, reset_options):
            assert test_mode is True
            assert return_log_stats is True
            self.budget_weight_pairs.append(
                (
                    self.mac.msg_budget_per_agent,
                    self.mac.agent.loaded_weights[-1],
                    reset_options["msg_budget_per_agent"],
                )
            )
            final_info = {
                "task_completed": True,
                "final_state": ((1, 1),),
            }
            return {
                "final_info": final_info,
                "final_infos": [final_info],
            }

    monkeypatch.setattr(
        "src.simulation.unified_hierarchical_runner._navigation_reset_options",
        lambda _args, _edge, capacity: {
            "msg_budget_per_agent": int(capacity),
        },
    )
    monkeypatch.setattr(
        "src.simulation.unified_hierarchical_runner._flatten_navigation_states",
        lambda _options: ((0, 0),),
    )

    seed = 121
    real_runner = _Runner()
    runner_self = SimpleNamespace(
        args=SimpleNamespace(env_args={}),
        runner=real_runner,
        _shared_candidate_runner=real_runner,
        _shared_candidate_args=SimpleNamespace(unique_policy_per_msg_budget=True),
    )
    candidate = HighLevelCandidate(
        context_key=ContextKey(
            "per-budget-held-out-test",
            PolicyScope.SHARED_ACROSS_CONTEXTS,
            seed,
        ),
        goal_probability_spec=0.60,
        empirical_goal_probability=1.0,
        empirical_cost=1.0,
        status=CertificateStatus.CERTIFIED,
        iteration=0,
        task_policy=pd.DataFrame.from_records(
            [
                {
                    "state": 0,
                    "next_state": 1,
                    "action_probability": 1.0,
                },
                {
                    "state": 1,
                    "next_state": 2,
                    "action_probability": 1.0,
                },
            ]
        ),
        comms_budget_policy=pd.DataFrame.from_records(
            [
                {
                    "state": 0,
                    "next_state": 1,
                    "msg_budget_per_agent": 0.0,
                    "action_probability": 1.0,
                },
                {
                    "state": 1,
                    "next_state": 2,
                    "msg_budget_per_agent": 1.0,
                    "action_probability": 1.0,
                },
            ]
        ),
    )
    policy_bank = {
        (0, 1, 0.0, (0, 0), seed): {"agent.weight": 0.0},
        (1, 2, 1.0, (0, 0), seed): {"agent.weight": 1.0},
    }

    held_out_results, _ = _evaluate_real_candidate_held_out(
        runner_self,
        seed=seed,
        pg=0.60,
        candidate=candidate,
        task_edges=((0, 1), (1, 2)),
        capacities=(0.0, 1.0),
        calibration_rows=(),
        policy_bank=policy_bank,
        root_state=0,
        goal_states=(2,),
        n_episodes=1,
    )

    assert real_runner.budget_weight_pairs == [
        (0, 0.0, 0),
        (1, 1.0, 1),
    ]
    assert held_out_results[0].project_success

    missing_weights_runner = _Runner()
    runner_self._shared_candidate_runner = missing_weights_runner
    with pytest.raises(RuntimeError, match="no policy weights"):
        _evaluate_real_candidate_held_out(
            runner_self,
            seed=seed,
            pg=0.60,
            candidate=candidate,
            task_edges=((0, 1), (1, 2)),
            capacities=(0.0, 1.0),
            calibration_rows=(),
            policy_bank={},
            root_state=0,
            goal_states=(2,),
            n_episodes=1,
        )
    assert not missing_weights_runner.budget_weight_pairs


def test_pg_iteration_verification_plot(tmp_path):
    from src.simulation.context_utils import plot_pg_iteration_verification

    iteration_df = pd.DataFrame(
        [
            {
                "pg": 0.55,
                "iteration": 0,
                "empirical_goal_probability": 0.60,
                "empirical_cost": 1.0,
            },
            {
                "pg": 0.55,
                "iteration": 1,
                "empirical_goal_probability": 0.80,
                "empirical_cost": 0.50,
            },
            {
                "pg": 0.65,
                "iteration": 0,
                "empirical_goal_probability": 0.70,
                "empirical_cost": 1.0,
            },
        ]
    )
    paths = plot_pg_iteration_verification(
        iteration_df,
        str(tmp_path),
    )

    assert len(paths) == 3
    assert all((tmp_path / path.rsplit("/", 1)[-1]).is_file() for path in paths)


def test_navigation_reset_options_use_real_joint_position_distributions():
    from src.simulation.unified_hierarchical_runner import (
        _navigation_reset_options,
    )

    args = SimpleNamespace(
        env_args={
            "navigation_config": (
                "submodules/gym-multigrid/gym_multigrid/envs/maps/"
                "team_navigation/navigation_branching_small_hall.yaml"
            )
        }
    )

    for edge in ((0, 1), (0, 2), (1, 3), (2, 3), (3, 4)):
        reset_options = _navigation_reset_options(args, edge, 1.0)
        dist = reset_options["navigation_init_state_dist"]
        assert reset_options["hl_task"] == list(edge)
        assert reset_options["navigation_task_transition"] == list(edge)
        assert dist["states"]
        assert all(
            isinstance(position, list)
            for joint_state in dist["states"]
            for position in joint_state
        )
        assert sum(dist["probs"]) == pytest.approx(1.0)

    tiny_args = SimpleNamespace(
        env_args={
            "navigation_config": (
                "submodules/gym-multigrid/gym_multigrid/envs/maps/"
                "team_navigation/navigation_hallway_cm_smoke.yaml"
            )
        }
    )
    successor_reset = _navigation_reset_options(tiny_args, (1, 2), 1.0)
    assert successor_reset["navigation_init_state_dist"]["states"] == [
        [[1, 1], [1, 3], [1, 5]]
    ]

    exp55_args = SimpleNamespace(
        env_args={
            "navigation_config": (
                "submodules/gym-multigrid/gym_multigrid/envs/maps/"
                "team_navigation/navigation_two_hallway_merge_3_agents.yaml"
            ),
            "navigation_start_curriculum": {
                "enabled": True,
                "initial_near_goal_probability": 0.2,
                "final_near_goal_probability": 0.05,
            },
        }
    )
    curriculum = None
    for edge in ((0, 1), (0, 3), (1, 2), (3, 2), (2, 4)):
        reset_options = _navigation_reset_options(
            exp55_args,
            edge,
            1.0,
            include_curriculum=True,
        )
        near_goal_dist = reset_options["_near_goal_init_state_dist"]
        assert len(near_goal_dist["states"]) == 1
        assert len(near_goal_dist["states"][0]) == 3
        assert near_goal_dist["probs"] == [1.0]
        assert reset_options["_training_start_curriculum"] == {
            "initial_near_goal_probability": 0.2,
            "final_near_goal_probability": 0.05,
        }
        curriculum = reset_options["_training_start_curriculum"]
    assert curriculum is not None


def test_mock_unified_seed_runner_uses_runner_calibration_and_writes_frontier(
    tmp_path,
):
    class _MockRunner:
        batch_size = 1
        t_env = 100

        def __init__(self):
            self.test_returns = []
            self.test_stats = {}
            self.env = SimpleNamespace(terminate_on_task_completed=False)

        def get_env_attr(self, name):
            if name == "terminate_on_task_completed":
                return getattr(self.env, name)
            raise AttributeError(name)

        def set_env_attr(self, name, value):
            setattr(self.env, name, value)

        def run(self, test_mode, return_log_stats, reset_options):
            edge = tuple(reset_options["hl_task"])
            capacity = float(reset_options["msg_budget_per_agent"])
            success = 0.75 if capacity == 1.0 else 0.55
            success = success + edge[1] * 0.01
            task_completed = success >= 0.70
            final_info = {
                "task_completed": task_completed,
                "final_state": ((edge[1], 0),) if task_completed else None,
            }
            return {
                "final_info": final_info,
                "final_infos": [final_info],
            }

    simulation = object.__new__(Simulation)
    simulation.args = SimpleNamespace(
        env="mock-hierarchical-v0",
        env_args={"mock_low_level": True},
        msg_budget_per_agent=[0.0, 1.0],
        test_nepisode=2,
        seed=101,
    )
    simulation.runner = _MockRunner()
    simulation.logger = SimpleNamespace(
        info=lambda *args, **kwargs: None,
    )
    config = UnifiedHierarchicalConfig(
        task_sequence=((0, 1), (0, 2), (1, 3), (2, 3), (3, 4)),
        pg_values=(0.60, 0.65),
        epsilon_est=0.05,
        beta=0.95,
        epsilon_p=0.20,
        n_calibration_episodes=1200,
        held_out_episodes=2,
        max_iterations=2,
        resume=HierarchicalResumeMode.NONE,
    )

    simulation._run_mock_unified_hierarchical(
        config,
        str(tmp_path),
    )

    assert (tmp_path / "mock_unified_summary.json").is_file()
    assert (tmp_path / "pg_frontier.csv").is_file()
    assert (tmp_path / "option_calibration" / "seed_101" / "calibration.json").is_file()
    assert (tmp_path / "option_library" / "seed_101" / "manifest.json").is_file()
    assert not (tmp_path / "comms_eval" / "seed_101" / "success_vs_comms.png").exists()


def test_collect_statewise_calibration_uses_parallel_batch_without_replays():
    class _ParallelRunner:
        batch_size = 10
        t_env = 500
        test_returns = []
        test_stats = {}
        mac = SimpleNamespace(msg_budget_per_agent=-1)
        env = SimpleNamespace(terminate_on_task_completed=False)

        def __init__(self):
            self.calls = 0

        def run(self, test_mode, return_log_stats, reset_options):
            del test_mode, return_log_stats
            self.calls += 1
            return {
                "final_infos": [
                    {
                        "task_completed": True,
                        "final_state": ((1, 0),),
                    }
                    for _ in range(10)
                ]
            }

    from src.simulation.evaluate import collect_statewise_calibration_row

    runner = _ParallelRunner()
    row = collect_statewise_calibration_row(
        runner,
        setting=OptionSettingKey(
            subtask_edge=(0, 1),
            communication_capacity=1.0,
            start_state=(0, 0),
        ),
        seed=101,
        n_eval_eps=100,
        record_replays=False,
    )

    assert runner.calls == 10
    assert len(row.outcomes) == 100


@pytest.mark.parametrize("synthesis_failure", [False, True])
def test_real_unified_seed_runner_trains_freezes_calibrates_and_synthesizes(
    tmp_path,
    monkeypatch,
    synthesis_failure,
):
    class _WeightsMac:
        def __init__(self):
            self.comms_agent = SimpleNamespace(policy=None)
            self.agent = SimpleNamespace(state_dict=lambda: {"agent.weight": object()})
            self.msg_budget_per_agent = 1.0
            self.action_selector = SimpleNamespace(
                args=SimpleNamespace(evaluation_epsilon=0.0),
                test_greedy=False,
            )

    class _Runner:
        t_env = 100
        batch_size = 1
        mac = _WeightsMac()

        def __init__(self):
            transitions = pd.DataFrame.from_records(
                [
                    {
                        "state": 0,
                        "state_type": "normal",
                        "action": (1, 0.0),
                        "next_state": 1,
                        "prob": 0.75,
                    },
                    {
                        "state": 0,
                        "state_type": "normal",
                        "action": (1, 0.0),
                        "next_state": -1,
                        "prob": 0.25,
                    },
                    {
                        "state": 0,
                        "state_type": "normal",
                        "action": (1, 1.0),
                        "next_state": 1,
                        "prob": 0.95,
                    },
                    {
                        "state": 0,
                        "state_type": "normal",
                        "action": (1, 1.0),
                        "next_state": -1,
                        "prob": 0.05,
                    },
                    {
                        "state": 1,
                        "state_type": "goal",
                        "action": (1, 0.0),
                        "next_state": 1,
                        "prob": 1.0,
                    },
                ]
            )
            hlmdp = SimpleNamespace(
                transition_probs=transitions,
                fail_state=-1,
                init_state=0,
                goal_states={1},
            )
            hlmdp._transition_probs = transitions
            self.env = SimpleNamespace(hlmdp=hlmdp)

        def run(
            self,
            test_mode,
            return_log_stats=False,
            reset_options=None,
        ):
            if not test_mode:
                self.t_env += 100
            edge = tuple(reset_options["hl_task"])
            final_info = {
                "task_completed": True,
                "final_state": ((edge[1], 0),),
            }
            return {
                "batch": SimpleNamespace(
                    batch_size=1,
                    max_t_filled=lambda: 1,
                ),
                "final_info": final_info,
                "final_infos": [final_info],
            }

        def close_env(self):
            return None

        def start_recording(self, **kwargs):
            return None

        def stop_recording(self, **kwargs):
            return None

    simulation = object.__new__(Simulation)
    simulation.args = SimpleNamespace(
        env="team-nav-v0",
        env_args={
            "mock_low_level": False,
            "navigation_config": (
                "submodules/gym-multigrid/gym_multigrid/envs/maps/"
                "team_navigation/navigation_branching_small_hall.yaml"
            ),
        },
        n_agents=3,
        msg_budget_per_agent=[0.0, 1.0],
        test_nepisode=1,
        test_interval=5000,
        n_test_replays_save=1,
        t_max=1200,
        seed=101,
        local_results_path=str(tmp_path),
        save_model=True,
        save_model_interval=500,
        use_wandb=True,
        wandb_save_model=True,
    )
    simulation.runner = _Runner()
    logged_table_keys = []
    logged_tables = {}
    uploaded_model_artifacts = []
    saved_model_contexts = []

    def capture_table(key, value, t):
        del t
        logged_table_keys.append(key)
        logged_tables[key] = value.copy()

    def capture_model_artifact(*args, **kwargs):
        if not synthesis_failure:
            assert (
                tmp_path
                / "seed_101"
                / "context_unified"
                / "pg_0.60"
                / "task_policy.csv"
            ).is_file()
            assert (
                tmp_path / "seed_101" / "high_level" / "policy_edge_flows_unified.png"
            ).is_file()
        uploaded_model_artifacts.append((args, kwargs))

    simulation.logger = SimpleNamespace(
        info=lambda *args, **kwargs: None,
        log_table=capture_table,
        log_directory_artifact=capture_model_artifact,
    )
    original_args = simulation.args

    def capture_candidate_save():
        saved_model_contexts.append((simulation.args, int(simulation.runner.t_env)))

    simulation.save = capture_candidate_save

    class _Buffer:
        def insert_episode_batch(self, batch):
            return None

        def can_sample(self, batch_size):
            return False

    class _Learner:
        def train(self, *args, **kwargs):
            return None

    monkeypatch.setattr(
        "src.simulation.unified_hierarchical_runner.build_sim",
        lambda args, logger: (
            args,
            _Runner(),
            _Buffer(),
            _Learner(),
        ),
    )
    training_plot_info = []

    def capture_training_plot_info(data, output_dir, info_str=""):
        del data, output_dir
        training_plot_info.append(info_str)
        return []

    monkeypatch.setattr(
        "src.simulation.unified_hierarchical_runner.plot_context_evaluation",
        capture_training_plot_info,
    )

    candidate_calls = []

    def train_candidate(
        reset_options,
        budget,
        policy_seed,
        n_eval_eps,
        setting,
        include_calibration_row,
        option_snapshot_callback=None,
    ):
        del include_calibration_row
        edge = tuple(reset_options["hl_task"])
        candidate_calls.append((edge, budget, policy_seed, n_eval_eps))
        from src.simulation.hierarchical_types import (
            CalibrationOutcome,
            CalibrationRow,
        )

        setting_key = setting
        success_count = round((0.95 if budget == 1.0 else 0.75) * n_eval_eps)
        outcomes = tuple(
            CalibrationOutcome.success((edge[1], 0))
            if index < success_count
            else CalibrationOutcome.failure()
            for index in range(n_eval_eps)
        )
        row = CalibrationRow(setting=setting_key, outcomes=outcomes, seed=policy_seed)
        if option_snapshot_callback is not None:
            option_snapshot_callback(50, row)
            option_snapshot_callback(100, row)
        return (
            {"states": [[edge[1], 0]], "probs": [1.0]},
            row.success_rate,
            {"agent.weight": object()},
            row,
        )

    simulation._train_dependent_candidate = train_candidate
    simulation._evaluate_dependent_cm_policy = lambda *args, **kwargs: None

    def fake_solve_policy(args, hlmdp, mixed_success_rates, threshold):
        if synthesis_failure:
            raise ValueError("invalid transition data")
        from src.simulation.hierarchical_synthesis import apply_mixed_success_rates

        del args, threshold
        normal_rows = hlmdp.transition_probs.loc[
            hlmdp.transition_probs.state_type == "normal"
        ]
        assert {
            (int(row.state), int(row.action[0])) for row in normal_rows.itertuples()
        } == {(0, 1)}
        apply_mixed_success_rates(hlmdp, mixed_success_rates)
        updated_normal_rows = hlmdp.transition_probs.loc[
            hlmdp.transition_probs.state_type == "normal"
        ]
        assert updated_normal_rows["prob"].notna().all()
        task_rows = [
            {
                "state": edge[0],
                "next_state": edge[1],
                "occupancy": 1.0,
                "action_probability": 1.0,
            }
            for edge in ((0, 1),)
        ]
        capacity_rows = [
            {
                "state": 0,
                "next_state": 1,
                "msg_budget_per_agent": capacity,
                "action_probability": (1.0 if capacity == 1.0 else 0.0),
            }
            for capacity in (0.0, 1.0)
        ]
        return SimpleNamespace(
            task_policy=pd.DataFrame.from_records(task_rows),
            comms_budget_policy=pd.DataFrame.from_records(capacity_rows),
            objective_value=0.5,
            goal_reach_probability=0.95,
        )

    monkeypatch.setattr(
        "src.simulation.unified_hierarchical_runner._solve_mixed_project_policy",
        fake_solve_policy,
    )

    config = UnifiedHierarchicalConfig(
        task_sequence=((0, 1),),
        pg_values=(0.60,),
        epsilon_est=0.05,
        beta=0.95,
        epsilon_p=0.20,
        n_calibration_episodes=1200,
        max_iterations=2,
        resume=HierarchicalResumeMode.NONE,
    )

    runner = UnifiedHierarchicalSeedRunner(simulation)
    summary = runner.run_real_seed(config, str(tmp_path))

    assert candidate_calls == []
    assert [t_env for _, t_env in saved_model_contexts] == [500, 1000]
    assert all(args.save_model for args, _ in saved_model_contexts)
    assert simulation.args is original_args
    assert len(uploaded_model_artifacts) == 1
    artifact_args, artifact_kwargs = uploaded_model_artifacts[0]
    assert artifact_args == (str(tmp_path),)
    assert artifact_kwargs["name"] == "hierarchical-policy"
    assert artifact_kwargs["artifact_type"] == "model"
    assert artifact_kwargs["metadata"]["seed"] == 101
    assert training_plot_info == [""]
    assert summary["status"] == "real_seed_runner_completed"
    assert (tmp_path / "unified_seed_summary.json").is_file()
    assert (tmp_path / "option_calibration" / "seed_101" / "calibration.json").is_file()
    assert (tmp_path / "seed_101" / "pg_frontier.csv").is_file()
    assert (tmp_path / "option_library" / "seed_101").is_dir()
    assert (tmp_path / "seed_101" / "run_phase.json").is_file()
    assert (tmp_path / "seed_101" / "held_out_results.csv").is_file()
    assert (tmp_path / "final_context_evaluation_seed_101.csv").is_file()
    assert (tmp_path / "seed_101" / "pg_frontier.csv").is_file()
    assert {
        "comms_eval_tables/seed_101/training",
        "comms_eval_tables/seed_101/final/context_evaluation",
        "high_level_tables/pg_frontier",
    }.issubset(logged_table_keys)
    logged_frontier = logged_tables["high_level_tables/pg_frontier"]
    assert not logged_frontier.empty
    assert logged_frontier["ours_outcome"].notna().all()
    assert (
        logged_frontier.loc[
            logged_frontier["candidate_count"] == 0,
            "ours_outcome",
        ]
        .str.startswith("N/A")
        .all()
    )
    assert not {
        "training_checkpoint_eval",
        "real_training_eval",
        "high_level_tables/pg_frontier/seed_101",
    }.intersection(logged_table_keys)
    frontier = pd.read_csv(tmp_path / "seed_101" / "pg_frontier.csv")
    assert frontier["ours_outcome"].notna().all()
    assert set(frontier["ours_outcome"]).issubset(
        {
            "available",
            "N/A (infeasible)",
            "N/A (no candidate)",
            "N/A (search failed)",
        }
    )
    assert (
        frontier.loc[
            frontier["candidate_count"] == 0,
            "ours_outcome",
        ]
        .str.startswith("N/A")
        .all()
    )
    if synthesis_failure:
        assert frontier.loc[0, "ours_outcome"] == "N/A (search failed)"
        assert frontier.loc[0, "search_error"] == (
            "ValueError: invalid transition data"
        )
        assert len(logged_tables["high_level_tables/pg_frontier"]) == 1
    else:
        assert (
            tmp_path
            / "seed_101"
            / "context_unified"
            / "pg_0.60"
            / "candidate_manifest.json"
        ).is_file()
        assert (
            tmp_path / "seed_101" / "high_level" / "policy_edge_flows.csv"
        ).is_file()
        assert "high_level_tables/policy_edge_flows/seed_101" in logged_table_keys


def test_load_frozen_shared_policy_reuses_calibration_and_weights(
    tmp_path,
    monkeypatch,
):
    import torch

    from src.simulation.hierarchical_calibration import save_calibration_manifest
    from src.simulation.hierarchical_types import (
        LowLevelPolicyArtifact,
        StateDistribution,
    )
    from src.simulation.policy_artifacts import save_option_policy_weights_artifact

    seed = 919
    setting = OptionSettingKey((0, 1), 1.0, (0, 0))
    calibration_row = CalibrationRow(
        setting=setting,
        outcomes=(CalibrationOutcome.success((1, 0)),),
        seed=seed,
    )
    save_calibration_manifest(tmp_path, seed, [calibration_row])
    save_option_policy_weights_artifact(
        tmp_path,
        LowLevelPolicyArtifact(
            seed=seed,
            subtask_edge=(0, 1),
            communication_capacity=1.0,
            initial_state_distribution=StateDistribution.singleton((0, 0)),
            timestep=100,
            checkpoint_path="unused",
            config_hash="shared-conditional-v1",
        ),
        {"agent.weight": torch.tensor([1.0])},
    )

    candidate_runner = SimpleNamespace(
        batch_size=1,
        t_env=0,
        mac=SimpleNamespace(agent=SimpleNamespace()),
    )
    build_calls = []
    monkeypatch.setattr(
        "src.simulation.unified_hierarchical_runner._navigation_reset_options",
        lambda *args: {},
    )
    monkeypatch.setattr(
        "src.simulation.unified_hierarchical_runner._flatten_navigation_states",
        lambda options: ((0, 0),),
    )
    monkeypatch.setattr(
        "src.simulation.unified_hierarchical_runner.build_sim",
        lambda args, logger: (
            build_calls.append(args) or args,
            candidate_runner,
            object(),
            object(),
        ),
    )

    original_runner = SimpleNamespace(t_env=0)
    simulation = SimpleNamespace(
        args=SimpleNamespace(
            env_args={},
            seed=seed,
            n_agents=3,
            msg_budget_per_agent=[1],
            test_nepisode=2,
        ),
        runner=original_runner,
        logger=SimpleNamespace(),
        buffer=None,
        learner=None,
        n_eval_eps=None,
    )
    runner = UnifiedHierarchicalSeedRunner(simulation)
    config = UnifiedHierarchicalConfig(
        task_sequence=((0, 1),),
        pg_values=(0.5,),
        epsilon_est=0.05,
        beta=0.95,
        epsilon_p=0.05,
        resume=HierarchicalResumeMode.LATEST,
    )

    rows, policy_bank = runner.load_frozen_shared_conditional_policy(
        config,
        str(tmp_path),
        seed,
        ((0, 1),),
        [1.0],
    )

    assert rows == [calibration_row]
    assert len(build_calls) == 1
    assert policy_bank[(0, 1, 1.0, (0, 0), seed)]["agent.weight"].item() == 1.0
    assert runner._shared_candidate_runner is candidate_runner
    assert simulation.runner is original_runner


def test_per_comms_level_training_uses_distinct_fixed_budget_policies(
    tmp_path,
):
    import torch as th

    from src.simulation.hierarchical_types import (
        LowLevelPolicyArtifact,
        StateDistribution,
    )
    from src.simulation.policy_artifacts import (
        per_comms_level_policy_config_hash,
        read_option_policy_manifest,
        save_shared_option_policy_weights_artifacts,
    )

    seed = 919
    simulation = SimpleNamespace(
        args=SimpleNamespace(),
        runner=SimpleNamespace(),
        logger=SimpleNamespace(),
    )
    runner = UnifiedHierarchicalSeedRunner(simulation)
    training_calls = []
    closed_budgets = []

    def train_one_policy(
        hierarchical_config,
        artifact_root,
        policy_seed,
        task_edges,
        capacities,
        n_calibration,
        *,
        condition_on_msg_budget,
        unique_policy_per_msg_budget,
        policy_config_hash,
        run_phase,
        wandb_key_suffix,
    ):
        del hierarchical_config, n_calibration, run_phase, wandb_key_suffix
        assert len(capacities) == 1
        capacity = float(capacities[0])
        training_calls.append(
            (
                capacity,
                condition_on_msg_budget,
                unique_policy_per_msg_budget,
                policy_config_hash,
            )
        )
        setting = OptionSettingKey(task_edges[0], capacity, (0, 0))
        row = CalibrationRow(
            setting=setting,
            outcomes=(CalibrationOutcome.success((1, 0)),),
            seed=policy_seed,
        )
        weights = {"agent.weight": th.tensor([capacity])}
        artifact = LowLevelPolicyArtifact(
            seed=policy_seed,
            subtask_edge=task_edges[0],
            communication_capacity=capacity,
            initial_state_distribution=StateDistribution.singleton((0, 0)),
            timestep=100,
            checkpoint_path="unused",
            config_hash=policy_config_hash,
        )
        save_shared_option_policy_weights_artifacts(
            artifact_root,
            [artifact],
            weights,
        )
        runner._shared_candidate_runner = SimpleNamespace(
            close_env=lambda: closed_budgets.append(capacity),
        )
        runner._shared_candidate_args = SimpleNamespace()
        return [row], {
            (*task_edges[0], capacity, (0, 0), policy_seed): weights,
        }

    runner.train_shared_conditional_policy = train_one_policy
    rows, policy_bank = runner.train_per_comms_level_policies(
        UnifiedHierarchicalConfig(
            task_sequence=((0, 1),),
            per_comms_level_workers=1,
        ),
        str(tmp_path),
        seed,
        ((0, 1),),
        [0.0, 1.0],
        1,
    )

    assert [call[:3] for call in training_calls] == [
        (0.0, False, True),
        (1.0, False, True),
    ]
    assert [call[3] for call in training_calls] == [
        per_comms_level_policy_config_hash(0),
        per_comms_level_policy_config_hash(1),
    ]
    assert closed_budgets == [0.0]
    assert len(rows) == 2
    assert (
        policy_bank[(0, 1, 0.0, (0, 0), seed)]["agent.weight"].item()
        != policy_bank[(0, 1, 1.0, (0, 0), seed)]["agent.weight"].item()
    )
    artifacts = read_option_policy_manifest(tmp_path, seed)
    assert {artifact.communication_capacity for artifact in artifacts} == {0.0, 1.0}


def test_parallel_per_comms_workers_aggregate_before_loading_and_gate_failures(
    tmp_path,
    monkeypatch,
):
    from concurrent.futures import Future
    from pathlib import Path

    import torch as th

    import src.simulation.unified_hierarchical_runner as unified_runner_module
    from src.simulation.hierarchical_calibration import save_calibration_manifest
    from src.simulation.hierarchical_types import (
        LowLevelPolicyArtifact,
        StateDistribution,
    )
    from src.simulation.policy_artifacts import (
        per_comms_level_policy_config_hash,
        save_shared_option_policy_weights_artifacts,
    )

    seed = 919
    simulation = SimpleNamespace(
        args=SimpleNamespace(
            env_args={},
            seed=seed,
            use_wandb=True,
        ),
        runner=SimpleNamespace(),
        logger=SimpleNamespace(info=lambda _message: None),
    )
    runner = UnifiedHierarchicalSeedRunner(simulation)
    worker_calls = []
    executor_options = []
    loaded_capacities = []
    worker_rows = []

    class _ImmediateExecutor:
        def __init__(self, *, max_workers, mp_context):
            executor_options.append((max_workers, mp_context.get_start_method()))

        def __enter__(self):
            return self

        def __exit__(self, *_exc_info):
            return False

        def submit(self, fn, payload):
            future = Future()
            future.set_result(fn(payload))
            return future

    def complete_worker(payload):
        worker_calls.append(payload)
        capacity = float(payload["capacity"])
        setting = OptionSettingKey((0, 1), capacity, (0, 0))
        row = CalibrationRow(
            setting=setting,
            outcomes=(CalibrationOutcome.success((1, 0)),),
            seed=seed,
        )
        worker_rows.append(row)
        save_calibration_manifest(payload["budget_root"], seed, [row])
        (
            Path(payload["budget_root"])
            / f"selected_calibration_replays_seed_{seed}.csv"
        ).write_text("\n", encoding="utf-8")
        artifact = LowLevelPolicyArtifact(
            seed=seed,
            subtask_edge=(0, 1),
            communication_capacity=capacity,
            initial_state_distribution=StateDistribution.singleton((0, 0)),
            timestep=100,
            checkpoint_path="unused",
            config_hash=per_comms_level_policy_config_hash(capacity),
        )
        save_shared_option_policy_weights_artifacts(
            payload["budget_root"],
            [artifact],
            {"agent.weight": th.tensor([capacity])},
        )
        status = {
            "status": "completed",
            "seed": seed,
            "capacity": capacity,
            "config_hash": per_comms_level_policy_config_hash(capacity),
            "execution_id": payload["execution_id"],
            "n_calibration_rows": 1,
            "n_option_artifacts": 1,
        }
        unified_runner_module._write_budget_worker_status(
            payload["budget_root"],
            status,
        )
        return status

    monkeypatch.setattr(
        unified_runner_module,
        "ProcessPoolExecutor",
        _ImmediateExecutor,
    )
    monkeypatch.setattr(
        unified_runner_module,
        "_train_per_comms_level_policy_worker",
        complete_worker,
    )
    monkeypatch.setattr(
        unified_runner_module,
        "_navigation_reset_options",
        lambda *_args: {},
    )
    monkeypatch.setattr(
        unified_runner_module,
        "_flatten_navigation_states",
        lambda _options: ((0, 0),),
    )

    def load_frozen(_config, _root, _seed, _edges, capacities):
        loaded_capacities.append(capacities)
        return list(worker_rows), {"loaded": True}

    monkeypatch.setattr(runner, "load_frozen_per_comms_level_policies", load_frozen)
    config = UnifiedHierarchicalConfig(task_sequence=((0, 1),))
    rows, policy_bank = runner.train_per_comms_level_policies(
        config,
        str(tmp_path / "successful"),
        seed,
        ((0, 1),),
        [0.0, 1.0],
        1,
    )

    assert executor_options == [(2, "spawn")]
    assert [payload["capacity"] for payload in worker_calls] == [0.0, 1.0]
    assert [payload["policy_seed"] for payload in worker_calls] == [seed, seed]
    assert all(payload["args_config"]["use_wandb"] is False for payload in worker_calls)
    assert len({payload["budget_root"] for payload in worker_calls}) == 2
    assert loaded_capacities == [[0.0, 1.0]]
    assert rows == worker_rows
    assert policy_bank == {"loaded": True}

    def incomplete_worker(payload):
        capacity = float(payload["capacity"])
        row = CalibrationRow(
            setting=OptionSettingKey((0, 1), capacity, (0, 0)),
            outcomes=(CalibrationOutcome.success((1, 0)),),
            seed=seed,
        )
        save_calibration_manifest(payload["budget_root"], seed, [row])
        status = {
            "status": "completed",
            "seed": seed,
            "capacity": capacity,
            "config_hash": per_comms_level_policy_config_hash(capacity),
            "execution_id": payload["execution_id"],
            "n_calibration_rows": 1,
            "n_option_artifacts": 0,
        }
        unified_runner_module._write_budget_worker_status(
            payload["budget_root"],
            status,
        )
        return status

    monkeypatch.setattr(
        unified_runner_module,
        "_train_per_comms_level_policy_worker",
        incomplete_worker,
    )
    with pytest.raises(ValueError, match="policy manifest is incomplete"):
        runner.train_per_comms_level_policies(
            config,
            str(tmp_path / "incomplete"),
            seed,
            ((0, 1),),
            [0.0, 1.0],
            1,
        )
    assert loaded_capacities == [[0.0, 1.0]]

    def fail_worker(payload):
        return {
            "status": "failed",
            "error_type": "RuntimeError",
            "error": f"budget {payload['capacity']} failed",
            "traceback": "",
        }

    monkeypatch.setattr(
        unified_runner_module,
        "_train_per_comms_level_policy_worker",
        fail_worker,
    )
    with pytest.raises(RuntimeError, match="synthesis was not started"):
        runner.train_per_comms_level_policies(
            config,
            str(tmp_path / "failed"),
            seed,
            ((0, 1),),
            [0.0, 1.0],
            1,
        )
    assert loaded_capacities == [[0.0, 1.0]]


def test_per_comms_worker_uses_isolated_config_and_writes_completion(
    tmp_path,
    monkeypatch,
):
    import torch as th

    import src.simulation.run as public_run
    import src.simulation.unified_hierarchical_runner as unified_runner_module
    from src.simulation.hierarchical_calibration import save_calibration_manifest
    from src.simulation.hierarchical_types import (
        LowLevelPolicyArtifact,
        StateDistribution,
    )
    from src.simulation.policy_artifacts import (
        per_comms_level_policy_config_hash,
        save_shared_option_policy_weights_artifacts,
    )

    seed = 919
    closed = []
    finished = []
    observed_configs = []
    logger = SimpleNamespace()

    class _FakeSimulation:
        def __init__(self, config, _logger):
            observed_configs.append(config)
            self.args = SimpleNamespace(
                env_args=config["env_args"],
                seed=config["seed"],
            )
            self.runner = SimpleNamespace()
            self.logger = logger

        def finish(self):
            finished.append(True)

    def fake_train(
        self,
        _config,
        budget_root,
        policy_seed,
        task_edges,
        capacities,
        _n_calibration,
        **_kwargs,
    ):
        capacity = float(capacities[0])
        row = CalibrationRow(
            setting=OptionSettingKey(task_edges[0], capacity, (0, 0)),
            outcomes=(CalibrationOutcome.success((1, 0)),),
            seed=policy_seed,
        )
        save_calibration_manifest(budget_root, policy_seed, [row])
        artifact = LowLevelPolicyArtifact(
            seed=policy_seed,
            subtask_edge=task_edges[0],
            communication_capacity=capacity,
            initial_state_distribution=StateDistribution.singleton((0, 0)),
            timestep=100,
            checkpoint_path="unused",
            config_hash=per_comms_level_policy_config_hash(capacity),
        )
        save_shared_option_policy_weights_artifacts(
            budget_root,
            [artifact],
            {"agent.weight": th.tensor([capacity])},
        )
        self._shared_candidate_runner = SimpleNamespace(
            close_env=lambda: closed.append(capacity),
        )
        return [row], {}

    monkeypatch.setattr(public_run, "Simulation", _FakeSimulation)
    monkeypatch.setattr("src.utils.logging.get_logger", lambda _name: logger)
    monkeypatch.setattr(
        UnifiedHierarchicalSeedRunner,
        "train_shared_conditional_policy",
        fake_train,
    )
    payload = {
        "args_config": {
            "env_args": {"seed": 0},
            "seed": seed,
            "use_wandb": True,
        },
        "hierarchical_config": {"task_sequence": [[0, 1]]},
        "budget_root": str(tmp_path / "budget_1"),
        "policy_seed": seed,
        "task_edges": ((0, 1),),
        "capacity": 1.0,
        "n_calibration": 1,
        "policy_config_hash": per_comms_level_policy_config_hash(1),
        "budget_token": "1",
        "execution_id": "test-execution",
    }

    result = unified_runner_module._train_per_comms_level_policy_worker(payload)

    assert result["status"] == "completed"
    assert observed_configs[0]["use_wandb"] is False
    assert observed_configs[0]["artifact_root"] == payload["budget_root"]
    assert observed_configs[0]["env_args"]["seed"] == seed
    assert closed == [1.0]
    assert finished == [True]
    saved_status = (tmp_path / "budget_1" / "worker_status.json").read_text(
        encoding="utf-8"
    )
    assert '"status": "completed"' in saved_status


def test_fixed_budget_training_runs_use_isolated_replay_buffers(
    tmp_path,
    monkeypatch,
):
    class _StopAfterReplaySample(Exception):
        pass

    class _EpisodeBatch:
        batch_size = 1

        def __init__(self, capacity):
            self.capacity = capacity

    class _ReplayBuffer:
        def __init__(self, capacity):
            self.capacity = capacity
            self.episodes = []
            self.sample_calls = 0

        def insert_episode_batch(self, episode_batch):
            assert episode_batch.capacity == self.capacity
            self.episodes.append(episode_batch)

        def can_sample(self, batch_size):
            assert batch_size == 1
            return True

        def sample(self, batch_size):
            assert batch_size == 1
            assert {batch.capacity for batch in self.episodes} == {self.capacity}
            self.sample_calls += 1
            raise _StopAfterReplaySample

    class _Runner:
        def __init__(self, capacity):
            self.capacity = capacity
            self.t_env = 0
            self.batch_size = 1
            self.mac = SimpleNamespace(msg_budget_per_agent=-1)

        def run(self, test_mode, reset_options):
            assert test_mode is False
            assert reset_options["msg_budget_per_agent"] == self.capacity
            self.t_env += 1
            return {"batch": _EpisodeBatch(self.capacity)}

    seed = 1701
    buffers = []
    candidate_runners = []
    candidate_args_seen = []

    def build_sim(candidate_args, logger):
        del logger
        candidate_args_seen.append(candidate_args)
        capacity = float(candidate_args.msg_budget_per_agent[0])
        buffer = _ReplayBuffer(capacity)
        candidate_runner = _Runner(capacity)
        buffers.append(buffer)
        candidate_runners.append(candidate_runner)
        return candidate_args, candidate_runner, buffer, SimpleNamespace()

    monkeypatch.setattr(
        "src.simulation.unified_hierarchical_runner.build_sim",
        build_sim,
    )
    monkeypatch.setattr(
        "src.simulation.unified_hierarchical_runner._navigation_reset_options",
        lambda *args: {},
    )
    monkeypatch.setattr(
        "src.simulation.unified_hierarchical_runner._flatten_navigation_states",
        lambda options: ((0, 0),),
    )
    monkeypatch.setattr(
        "src.simulation.unified_hierarchical_runner._sample_mixed_navigation_reset_options",
        lambda args, task_edges, capacities, batch_size, rng, **_kwargs: [
            {
                "hl_task": list(task_edges[0]),
                "navigation_init_state_dist": {
                    "states": [[[0, 0]]],
                    "probs": [1.0],
                },
                "near_goal_start": False,
                "msg_budget_per_agent": int(capacities[0]),
            }
            for _ in range(batch_size)
        ],
    )

    original_args = SimpleNamespace(
        env_args={},
        seed=seed,
        batch_size=1,
        test_nepisode=1,
        t_max=0,
        device="cpu",
        msg_budget_per_agent=[0, 1],
        save_model=True,
        wandb_save_model=True,
    )
    original_runner = SimpleNamespace(t_env=0)
    original_buffer = object()
    simulation = SimpleNamespace(
        args=original_args,
        runner=original_runner,
        logger=SimpleNamespace(),
        buffer=original_buffer,
        learner=object(),
        n_eval_eps=None,
    )
    runner = UnifiedHierarchicalSeedRunner(simulation)
    config = UnifiedHierarchicalConfig(task_sequence=((0, 1),))

    for capacity in (0.0, 1.0):
        with pytest.raises(_StopAfterReplaySample):
            runner.train_shared_conditional_policy(
                config,
                str(tmp_path / f"budget_{int(capacity)}"),
                seed,
                ((0, 1),),
                [capacity],
                1,
                condition_on_msg_budget=False,
                unique_policy_per_msg_budget=True,
            )
        assert simulation.buffer is original_buffer
        assert simulation.args is original_args
        assert simulation.runner is original_runner

    assert len(buffers) == 2
    assert all(candidate_args.save_model for candidate_args in candidate_args_seen)
    assert all(
        candidate_args.wandb_save_model for candidate_args in candidate_args_seen
    )
    assert buffers[0] is not buffers[1]
    for expected_capacity, buffer, candidate_runner in zip(
        (0.0, 1.0),
        buffers,
        candidate_runners,
        strict=True,
    ):
        assert buffer.capacity == expected_capacity
        assert [batch.capacity for batch in buffer.episodes] == [expected_capacity]
        assert buffer.sample_calls == 1
        assert candidate_runner.mac.msg_budget_per_agent == int(expected_capacity)


def test_load_frozen_per_comms_level_policies_preserves_budget_weights(
    tmp_path,
    monkeypatch,
):
    import torch as th

    from src.simulation.hierarchical_calibration import save_calibration_manifest
    from src.simulation.hierarchical_types import (
        LowLevelPolicyArtifact,
        StateDistribution,
    )
    from src.simulation.policy_artifacts import (
        per_comms_level_policy_config_hash,
        save_shared_option_policy_weights_artifacts,
    )

    seed = 920
    capacities = [0.0, 1.0]
    rows = [
        CalibrationRow(
            setting=OptionSettingKey((0, 1), capacity, (0, 0)),
            outcomes=(CalibrationOutcome.success((1, 0)),),
            seed=seed,
        )
        for capacity in capacities
    ]
    save_calibration_manifest(tmp_path, seed, rows)
    for capacity in capacities:
        save_shared_option_policy_weights_artifacts(
            tmp_path,
            [
                LowLevelPolicyArtifact(
                    seed=seed,
                    subtask_edge=(0, 1),
                    communication_capacity=capacity,
                    initial_state_distribution=StateDistribution.singleton((0, 0)),
                    timestep=100,
                    checkpoint_path="unused",
                    config_hash=per_comms_level_policy_config_hash(capacity),
                )
            ],
            {"agent.weight": th.tensor([capacity])},
        )

    candidate_runner = SimpleNamespace(
        batch_size=1,
        t_env=0,
        mac=SimpleNamespace(agent=SimpleNamespace(), msg_budget_per_agent=-1),
    )
    build_calls = []
    monkeypatch.setattr(
        "src.simulation.unified_hierarchical_runner._navigation_reset_options",
        lambda *args: {},
    )
    monkeypatch.setattr(
        "src.simulation.unified_hierarchical_runner._flatten_navigation_states",
        lambda options: ((0, 0),),
    )
    monkeypatch.setattr(
        "src.simulation.unified_hierarchical_runner.build_sim",
        lambda args, logger: (
            build_calls.append(args) or args,
            candidate_runner,
            object(),
            object(),
        ),
    )
    original_runner = SimpleNamespace(t_env=0)
    simulation = SimpleNamespace(
        args=SimpleNamespace(
            env_args={},
            seed=seed,
            n_agents=3,
            msg_budget_per_agent=capacities,
            test_nepisode=2,
        ),
        runner=original_runner,
        logger=SimpleNamespace(),
        buffer=None,
        learner=None,
        n_eval_eps=None,
    )
    runner = UnifiedHierarchicalSeedRunner(simulation)

    loaded_rows, policy_bank = runner.load_frozen_per_comms_level_policies(
        UnifiedHierarchicalConfig(task_sequence=((0, 1),)),
        str(tmp_path),
        seed,
        ((0, 1),),
        capacities,
    )

    assert loaded_rows == rows
    assert len(build_calls) == 1
    assert build_calls[0].condition_on_msg_budget is False
    assert build_calls[0].condition_on_subtask is True
    assert build_calls[0].unique_policy_per_msg_budget is True
    assert candidate_runner.mac.msg_budget_per_agent == 0
    assert policy_bank[(0, 1, 0.0, (0, 0), seed)]["agent.weight"].item() == 0.0
    assert policy_bank[(0, 1, 1.0, (0, 0), seed)]["agent.weight"].item() == 1.0
