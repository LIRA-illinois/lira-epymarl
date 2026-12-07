import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch as th

from src.envs.basic_gymnasium_wrappers import HLMDPEnvWrapper
from src.simulation.hierarchical_types import (
    LowLevelPolicyArtifact,
    StateDistribution,
)
from src.simulation.policy_artifacts import (
    per_comms_level_policy_config_hash,
    save_option_policy_weights_artifact,
    save_shared_option_policy_weights_artifacts,
)
from src.simulation.project_rollout import (
    GymnasiumProjectAdapter,
    OptionRollout,
    ProjectPolicyController,
    _build_mock_project_controller,
    _DemoLogger,
    _load_run_args,
    _merge_project_videos,
    _MockShortestPathPlanner,
    load_project_policy,
    run_gymnasium_project_demo,
    run_project_rollout,
)


def test_load_run_args_parses_wandb_scientific_float_values(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "lr:\n"
        "  value: 5e-05\n"
        "optim_eps:\n"
        "  value: 1e-05\n"
        "scenario:\n"
        "  value: '01'\n"
        "env:\n"
        "  value: team-nav-v0\n"
        "msg_budget_per_agent:\n"
        "  value: [0, 1]\n"
        "hierarchical:\n"
        "  value:\n"
        "    task_sequence: [[0, 1]]\n"
        "env_args:\n"
        "  value:\n"
        "    n_agents: 3\n",
        encoding="utf-8",
    )

    args = _load_run_args(config_path, rollout_seed=29, device="cpu")

    assert args.lr == pytest.approx(5e-5)
    assert args.optim_eps == pytest.approx(1e-5)
    assert args.scenario == "01"

    per_comms_args = _load_run_args(
        config_path,
        rollout_seed=29,
        device="cpu",
        low_level_policy_strategy="per_comms_level",
    )
    assert per_comms_args.condition_on_msg_budget is False
    assert per_comms_args.condition_on_subtask is True
    assert per_comms_args.unique_policy_per_msg_budget is True


def _policies():
    task_policy = pd.DataFrame(
        [
            {"state": 0, "next_state": 1, "action_probability": 1.0},
            {"state": 1, "next_state": 2, "action_probability": 1.0},
        ]
    )
    communication_policy = pd.DataFrame(
        [
            {
                "state": state,
                "next_state": state + 1,
                "msg_budget_per_agent": 1.0,
                "action_probability": 1.0,
            }
            for state in (0, 1)
        ]
    )
    return task_policy, communication_policy


class _ChainAdapter:
    def __init__(self):
        self.calls = []
        self.sampled_states = []
        self.route_hazard_inputs = []

    def sample_initial_state(self, task_edge, communication_capacity, rng):
        state = (int(rng.integers(0, 1000)), 1)
        self.sampled_states.append((task_edge, communication_capacity, state))
        return state

    def run_option(
        self,
        task_edge,
        communication_capacity,
        initial_state,
        step_index,
        project_route_hazard_checked=False,
    ):
        self.calls.append((task_edge, communication_capacity, initial_state))
        self.route_hazard_inputs.append(project_route_hazard_checked)
        final_state = (3, 4) if step_index == 0 else (5, 6)
        return OptionRollout(
            succeeded=True,
            final_state=final_state,
            actions=((0, 1),),
            checkpoint_path=f"checkpoint-{step_index}",
            route_hazard_checked=step_index == 0 or project_route_hazard_checked,
        )


def test_policy_choices_are_reproducible():
    task_policy, communication_policy = _policies()
    controller_a = ProjectPolicyController(
        task_policy,
        communication_policy,
        rollout_seed=43,
    )
    controller_b = ProjectPolicyController(
        task_policy,
        communication_policy,
        rollout_seed=43,
    )

    choices_a = [controller_a.choose(0) for _ in range(5)]
    choices_b = [controller_b.choose(0) for _ in range(5)]

    assert choices_a == choices_b


def test_mock_project_controller_uses_shortest_task_route():
    args = SimpleNamespace(
        subtask_contexts=[[0, 2], [0, 1], [1, 4], [2, 3], [3, 4]],
        msg_budget_per_agent=[0, 2],
    )

    controller, route, capacity = _build_mock_project_controller(args, rollout_seed=7)

    assert route == [(0, 1), (1, 4)]
    assert capacity == 2.0
    decision = controller.choose(0)
    assert decision.task_edge == (0, 1)
    assert decision.communication_capacity == 2.0


def test_mock_shortest_path_policy_waits_at_arrived_agent_goal():
    from src.components.mapf_planner import PrioritizedBFSPlanner

    class Grid:
        @staticmethod
        def get(_x, _y):
            return None

    class Agent:
        def __init__(self, pos, goal):
            self.pos = pos
            self.task_goals = {1: np.asarray([goal])}

    class NavigationEnv:
        width = 3
        height = 2
        current_task = 1
        grid = Grid()
        actions = SimpleNamespace(STAY=0, LEFT=1, DOWN=2, RIGHT=3, UP=4)
        unwrapped = property(lambda self: self)

        def __init__(self):
            self.agents = [Agent((0, 0), (0, 0)), Agent((1, 1), (2, 1))]

    actions = PrioritizedBFSPlanner(seed=1).actions(NavigationEnv())

    assert actions[0] == NavigationEnv.actions.STAY
    assert actions[1] == NavigationEnv.actions.RIGHT


def test_mock_shortest_path_policy_selects_nearest_reachable_goal():
    class Grid:
        @staticmethod
        def get(_x, _y):
            return None

    class Agent:
        def __init__(self):
            self.pos = (1, 2)
            self.task_goals = {1: np.asarray([[4, 1], [4, 2]])}

    class NavigationEnv:
        width = 5
        height = 3
        current_task = 1
        grid = Grid()
        actions = SimpleNamespace(STAY=0, LEFT=1, RIGHT=2)
        unwrapped = property(lambda self: self)

        def __init__(self):
            self.agents = [Agent()]

    env = NavigationEnv()
    actions = _MockShortestPathPlanner(seed=1).actions(env)

    assert actions == [NavigationEnv.actions.RIGHT]
    np.testing.assert_array_equal(env.agents[0].task_goals[1], [[4, 2]])


def test_mock_failure_policy_moves_then_stalls_before_reaching_goal():
    class Grid:
        @staticmethod
        def get(_x, _y):
            return None

    class Agent:
        def __init__(self):
            self.pos = (0, 0)
            self.task_goals = {1: np.asarray([[3, 0]])}

    class NavigationEnv:
        width = 4
        height = 1
        current_task = 1
        grid = Grid()
        actions = SimpleNamespace(STAY=0, LEFT=1, RIGHT=2, UP=3, DOWN=4)
        unwrapped = property(lambda self: self)

        def __init__(self):
            self.agents = [Agent()]

    env = NavigationEnv()
    planner = _MockShortestPathPlanner(seed=1)
    planner.reset(failure_delay_steps=2)

    first_action = planner.actions(env)
    env.agents[0].pos = (1, 0)
    second_action = planner.actions(env)
    env.agents[0].pos = (2, 0)
    stalled_actions = planner.actions(env)

    assert first_action == [NavigationEnv.actions.RIGHT]
    assert second_action == [NavigationEnv.actions.RIGHT]
    assert stalled_actions == [NavigationEnv.actions.STAY]
    assert planner.actions(env) == [NavigationEnv.actions.STAY]
    assert env.agents[0].pos != (3, 0)


def test_project_rollout_carries_state_and_writes_trace(tmp_path):
    task_policy, communication_policy = _policies()
    adapters = []
    summaries = []
    for run_index in range(2):
        controller = ProjectPolicyController(
            task_policy,
            communication_policy,
            rollout_seed=999,
        )
        adapter = _ChainAdapter()
        adapters.append(adapter)
        summaries.append(
            run_project_rollout(
                controller,
                adapter,
                trace_path=tmp_path / f"trace-{run_index}.jsonl",
                rollout_seed=12,
            )
        )

    assert summaries[0]["status"] == "success"
    assert summaries[0]["final_project_state"] == 2
    assert summaries[0]["final_joint_state"] == [5, 6]
    assert summaries[0]["n_subtasks"] == 2
    assert adapters[0].sampled_states == adapters[1].sampled_states
    assert adapters[0].route_hazard_inputs == [False, True]
    assert adapters[1].route_hazard_inputs == [False, True]
    assert summaries[0]["route_hazard_checked"] is True
    assert adapters[0].calls == [
        ((0, 1), 1.0, adapters[0].sampled_states[0][2]),
        ((1, 2), 1.0, (3, 4)),
    ]

    trace = [
        json.loads(line)
        for line in (tmp_path / "trace-0.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [record["event"] for record in trace] == [
        "project_started",
        "subtask_finished",
        "subtask_finished",
        "project_finished",
    ]
    assert trace[1]["actions"] == [[0, 1]]
    assert trace[1]["route_hazard_checked"] is True
    assert trace[2]["initial_state"] == [3, 4]
    assert trace[-1]["final_joint_state"] == [5, 6]


def test_project_rollout_stops_after_failed_option(tmp_path):
    task_policy, communication_policy = _policies()

    class FailedAdapter(_ChainAdapter):
        def run_option(
            self,
            task_edge,
            communication_capacity,
            initial_state,
            step_index,
            project_route_hazard_checked=False,
        ):
            self.calls.append((task_edge, communication_capacity, initial_state))
            self.route_hazard_inputs.append(project_route_hazard_checked)
            return OptionRollout(
                succeeded=False,
                final_state=None,
                actions=(),
                checkpoint_path="failed-checkpoint",
            )

    summary = run_project_rollout(
        ProjectPolicyController(task_policy, communication_policy, rollout_seed=0),
        FailedAdapter(),
        trace_path=tmp_path / "failed.jsonl",
        rollout_seed=4,
    )

    assert summary["status"] == "failure"
    assert summary["final_project_state"] == 0
    assert summary["n_subtasks"] == 1
    assert summary["route_hazard_checked"] is False


def test_hlmdp_wrapper_forwards_project_hazard_latch():
    class FakeEnv:
        def reset(self, seed=None, options=None):
            self.reset_options = options
            return "observation", {}

    class FakeHLMDP:
        @staticmethod
        def reset(seed=None, options=None):
            return None, {}

    wrapper = SimpleNamespace(
        env=FakeEnv(),
        hlmdp=FakeHLMDP(),
        _active_navigation_task=None,
    )

    HLMDPEnvWrapper.reset(
        wrapper,
        options={"project_route_hazard_checked": True},
    )

    assert wrapper.env.reset_options["project_route_hazard_checked"] is True


def test_mock_fail_after_successful_subtask_records_delayed_failure(
    monkeypatch,
    tmp_path,
):
    class Grid:
        @staticmethod
        def get(_x, _y):
            return None

    class Agent:
        def __init__(self):
            self.pos = (0, 0)
            self.task_goals = {
                1: np.asarray([[1, 0]]),
                2: np.asarray([[4, 0]]),
            }

        def in_goal_set(self, task):
            return tuple(self.pos) == tuple(self.task_goals[task][0])

    class NavigationEnv:
        width = 5
        height = 1
        actions = SimpleNamespace(STAY=0, LEFT=1, RIGHT=2, UP=3, DOWN=4)
        unwrapped = property(lambda self: self)

        def __init__(self):
            self.current_task = 1
            self.grid = Grid()
            self.agents = [Agent()]
            self.terminate_on_task_completed = False

    class FakeMAC:
        def __init__(self):
            self.select_actions = lambda *_args, **_kwargs: None

    class FakeRunner:
        def __init__(self):
            self.env = NavigationEnv()
            self.mac = FakeMAC()

        def _step(self, actions):
            return actions

        def run(self, *, reset_options, **_kwargs):
            self.env.current_task = reset_options["current_task"]
            state = reset_options["navigation_init_state_dist"]["states"][0]
            self.env.agents[0].pos = tuple(state[0])
            completed = False
            for _ in range(5):
                selected = self.mac.select_actions(None, 0, 0)[0].tolist()
                self._step(th.as_tensor([selected]))
                action = selected[0]
                if action == self.env.actions.LEFT:
                    self.env.agents[0].pos = (
                        self.env.agents[0].pos[0] - 1,
                        self.env.agents[0].pos[1],
                    )
                elif action == self.env.actions.RIGHT:
                    self.env.agents[0].pos = (
                        self.env.agents[0].pos[0] + 1,
                        self.env.agents[0].pos[1],
                    )
                elif action == self.env.actions.UP:
                    self.env.agents[0].pos = (
                        self.env.agents[0].pos[0],
                        self.env.agents[0].pos[1] - 1,
                    )
                elif action == self.env.actions.DOWN:
                    self.env.agents[0].pos = (
                        self.env.agents[0].pos[0],
                        self.env.agents[0].pos[1] + 1,
                    )
                if self.env.agents[0].in_goal_set(self.env.current_task):
                    completed = True
                    break
            return {
                "final_info": {
                    "task_completed": completed,
                    "final_state": [list(self.env.agents[0].pos)],
                    "route_hazard_checked": False,
                }
            }

        def close_env(self):
            return None

    monkeypatch.setattr(
        "src.simulation.project_rollout._navigation_reset_options",
        lambda _args, task_edge, _capacity: {
            "current_task": task_edge[1],
            "navigation_init_state_dist": {
                "states": [[[0, 0]]],
                "probs": [1.0],
            },
        },
    )
    task_policy, communication_policy = _policies()
    adapter = GymnasiumProjectAdapter(
        SimpleNamespace(device="cpu"),
        FakeRunner(),
        (),
        _DemoLogger(tmp_path),
        record_video=False,
        mock_policy=True,
        mock_seed=5,
        mock_fail_after=1,
        mock_failure_delay_steps=2,
    )

    summary = run_project_rollout(
        ProjectPolicyController(task_policy, communication_policy, rollout_seed=0),
        adapter,
        trace_path=tmp_path / "delayed-failure.jsonl",
        rollout_seed=5,
    )
    adapter.close()
    trace = [
        json.loads(line)
        for line in (tmp_path / "delayed-failure.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]

    assert summary["status"] == "failure"
    assert summary["final_project_state"] == 1
    assert summary["n_subtasks"] == 2
    assert trace[1]["succeeded"] is True
    assert trace[2]["succeeded"] is False
    assert trace[2]["actions"] == [[2], [2], [0], [0], [0]]
    assert trace[2]["final_state"] == [3, 0]


def test_demo_logger_merges_segment_videos_without_text_overlay(monkeypatch, tmp_path):
    source_dir = tmp_path / "source-videos"
    source_dir.mkdir()
    (source_dir / "segment.mp4").write_bytes(b"segment")
    logger = _DemoLogger(tmp_path / "output")
    logger.log_videos(str(source_dir), t=0, video_prefix="segment-prefix")

    def fake_run(command, **_kwargs):
        filter_graph = command[command.index("-filter_complex") + 1]
        assert "concat=n=1:v=1:a=0" in filter_graph
        assert "drawtext" not in filter_graph
        Path(command[-1]).write_bytes(b"merged")
        return SimpleNamespace(returncode=0, stderr="", stdout="")

    monkeypatch.setattr(
        "src.simulation.project_rollout.shutil.which",
        lambda _name: "/usr/bin/ffmpeg",
    )
    monkeypatch.setattr(
        "src.simulation.project_rollout.subprocess.run",
        fake_run,
    )

    merged = _merge_project_videos(
        logger.video_paths,
        tmp_path / "output" / "project_rollout.mp4",
    )

    assert merged == (tmp_path / "output" / "project_rollout.mp4").resolve()
    assert merged.read_bytes() == b"merged"


def test_load_project_policy_selects_certified_candidate(tmp_path):
    candidate_dir = tmp_path / "seed_17" / "context_unified" / "pg_0.65"
    candidate_dir.mkdir(parents=True)
    (candidate_dir / "candidate_manifest.json").write_text(
        json.dumps(
            {
                "status": "certified",
                "seed": 17,
                "pg": 0.65,
                "context_id": "unified",
            }
        ),
        encoding="utf-8",
    )
    task_policy, communication_policy = _policies()
    task_policy.to_csv(candidate_dir / "task_policy.csv", index=False)
    communication_policy.to_csv(
        candidate_dir / "comms_budget_policy.csv",
        index=False,
    )

    controller, manifest, selected_dir = load_project_policy(
        tmp_path,
        seed=17,
        pg=0.65,
    )

    assert selected_dir == candidate_dir
    assert manifest["status"] == "certified"
    assert controller.choose(0).task_edge == (0, 1)


def test_load_project_policy_reports_missing_candidate(tmp_path):
    with pytest.raises(FileNotFoundError, match="No synthesized candidate"):
        load_project_policy(tmp_path, seed=17, pg=0.65)


def test_gymnasium_adapter_runs_exact_matching_option(monkeypatch, tmp_path):
    artifact = LowLevelPolicyArtifact(
        seed=17,
        subtask_edge=(0, 1),
        communication_capacity=1.0,
        initial_state_distribution=StateDistribution.singleton((1, 2)),
        timestep=100,
        checkpoint_path="checkpoint",
        config_hash="shared-conditional-v1",
    )
    trained_agent = th.nn.Linear(1, 1)
    expected_weights = {
        key: value.detach().clone() for key, value in trained_agent.state_dict().items()
    }
    artifact = save_option_policy_weights_artifact(
        tmp_path,
        artifact,
        expected_weights,
    )
    monkeypatch.setattr(
        "src.simulation.project_rollout._navigation_reset_options",
        lambda *_args: {},
    )

    class FakeRunner:
        def __init__(self):
            class FakeEnv:
                terminate_on_task_completed = False

                def set_wrapper_attr(self, name, value):
                    setattr(self, name, value)
                    return True

                def close(self):
                    return None

            self.env = FakeEnv()
            self.mac = type("FakeMAC", (), {})()
            self.mac.agent = th.nn.Linear(1, 1)
            self.mac.load_count = 0

            def load_models(weights):
                self.mac.load_count += 1
                return self.mac.agent.load_state_dict(weights)

            self.mac.load_models = load_models
            self.recording = []
            self.closed = False

        def _step(self, actions):
            return actions

        def start_recording(self, **kwargs):
            self.recording.append(("start", kwargs))

        def stop_recording(self, **kwargs):
            self.recording.append(("stop", kwargs))

        def run(self, **kwargs):
            self.reset_options = kwargs["reset_options"]
            self._step(np.array([[0, 1]]))
            return {
                "final_info": {
                    "task_completed": True,
                    "final_state": [[3, 4]],
                    "route_hazard_checked": True,
                }
            }

        def close_env(self):
            self.closed = True

    runner = FakeRunner()
    from src.simulation.project_rollout import _DemoLogger

    logger = _DemoLogger(tmp_path)
    adapter = GymnasiumProjectAdapter(
        args=object(),
        runner=runner,
        artifacts=(artifact,),
        logger=logger,
        record_video=True,
    )

    result = adapter.run_option(
        (0, 1),
        1.0,
        (1, 2),
        step_index=0,
        project_route_hazard_checked=True,
    )

    assert result.succeeded
    assert result.final_state == (3, 4)
    assert result.actions == ((0, 1),)
    assert result.route_hazard_checked is True
    assert runner.reset_options["project_route_hazard_checked"] is True
    assert runner.env._pre_step_hl_actions == {
        "chosen_next_state": 1,
        "comms_budget": 1.0,
    }
    second_result = adapter.run_option((0, 1), 1.0, (1, 2), step_index=1)
    assert second_result.succeeded
    assert runner.mac.load_count == 1
    loaded_weights = runner.mac.agent.state_dict()
    assert all(
        th.equal(loaded_weights[key], expected_weights[key]) for key in expected_weights
    )
    assert runner.reset_options["navigation_init_state_dist"] == {
        "states": [[[1, 2]]],
        "probs": [1.0],
    }
    assert [entry[0] for entry in runner.recording] == [
        "start",
        "stop",
        "start",
        "stop",
    ]

    adapter.close()
    assert runner.env.terminate_on_task_completed is False
    assert runner.closed


def test_gymnasium_adapter_switches_per_comms_level_policy(monkeypatch, tmp_path):
    artifacts = []
    for capacity in (0.0, 1.0):
        artifacts.extend(
            save_shared_option_policy_weights_artifacts(
                tmp_path,
                [
                    LowLevelPolicyArtifact(
                        seed=17,
                        subtask_edge=(0, 1),
                        communication_capacity=capacity,
                        initial_state_distribution=StateDistribution.singleton((1, 2)),
                        timestep=100,
                        checkpoint_path="unused",
                        config_hash=per_comms_level_policy_config_hash(capacity),
                    )
                ],
                {"agent.weight": th.tensor([capacity])},
            )
        )
    monkeypatch.setattr(
        "src.simulation.project_rollout._navigation_reset_options",
        lambda _args, task_edge, _capacity: {
            "current_task": task_edge[1],
            "navigation_init_state_dist": {
                "states": [[[0, 0]]],
                "probs": [1.0],
            },
        },
    )

    class FakeRunner:
        def __init__(self):
            self.env = SimpleNamespace(terminate_on_task_completed=False)
            self.mac = SimpleNamespace(
                msg_budget_per_agent=-1,
                loaded_weights=[],
                budgets_seen=[],
            )

            def load_models(weights):
                self.mac.loaded_weights.append(weights["agent.weight"].item())

            self.mac.load_models = load_models

        def _step(self, actions):
            return actions

        def run(self, **_kwargs):
            self.mac.budgets_seen.append(self.mac.msg_budget_per_agent)
            return {
                "final_info": {
                    "task_completed": True,
                    "final_state": [[3, 4]],
                    "route_hazard_checked": False,
                }
            }

        def close_env(self):
            return None

    runner = FakeRunner()
    from src.simulation.project_rollout import _DemoLogger

    adapter = GymnasiumProjectAdapter(
        args=SimpleNamespace(
            device="cpu",
            low_level_policy_strategy="per_comms_level",
        ),
        runner=runner,
        artifacts=tuple(artifacts),
        logger=_DemoLogger(tmp_path),
        record_video=False,
    )

    adapter.run_option((0, 1), 0.0, (1, 2), step_index=0)
    adapter.run_option((0, 1), 1.0, (1, 2), step_index=1)

    assert runner.mac.loaded_weights == [0.0, 1.0]
    assert runner.mac.budgets_seen == [0, 1]
    adapter.close()


def test_gymnasium_adapter_reports_missing_option(tmp_path):
    from src.simulation.project_rollout import _DemoLogger

    class FakeRunner:
        def __init__(self):
            self.env = type(
                "FakeEnv",
                (),
                {"terminate_on_task_completed": False},
            )()
            self.mac = type("FakeMAC", (), {"load_models": lambda *_args: None})()

        def close_env(self):
            pass

    artifact = save_option_policy_weights_artifact(
        tmp_path,
        LowLevelPolicyArtifact(
            seed=17,
            subtask_edge=(0, 1),
            communication_capacity=1.0,
            initial_state_distribution=StateDistribution.singleton((0, 0)),
            timestep=100,
            checkpoint_path="checkpoint",
            config_hash="shared-conditional-v1",
        ),
        {"weights": th.tensor([1.0])},
    )

    adapter = GymnasiumProjectAdapter(
        args=object(),
        runner=FakeRunner(),
        artifacts=(artifact,),
        logger=_DemoLogger(tmp_path),
        record_video=False,
    )

    with pytest.raises(
        FileNotFoundError,
        match="No trained low-level option setting",
    ):
        adapter.run_option((0, 1), 1.0, (1, 2), step_index=0)


def test_mock_adapter_uses_planner_and_accepts_all_agents_at_goals(
    monkeypatch,
    tmp_path,
):
    class Agent:
        pos = (1, 1)

        @staticmethod
        def in_goal_set(_task):
            return True

    class NavigationEnv:
        def __init__(self):
            self.terminate_on_task_completed = False
            self.current_task = 1
            self.agents = [Agent(), Agent()]
            self.grid = object()
            self.actions = object()

    class FakeMAC:
        def __init__(self):
            self.select_actions = lambda *_args, **_kwargs: None
            self.loaded = False

        def load_models(self, _weights):
            self.loaded = True

    class FakeRunner:
        def __init__(self):
            self.env = NavigationEnv()
            self.mac = FakeMAC()
            self.selected_actions = None

        def _step(self, actions):
            return actions

        def run(self, **_kwargs):
            self.selected_actions = self.mac.select_actions(None, 0, 0)
            return {
                "final_info": {
                    "task_completed": False,
                    "final_state": [[1, 1], [1, 1]],
                    "route_hazard_checked": False,
                }
            }

        def close_env(self):
            return None

    runner = FakeRunner()
    original_select_actions = runner.mac.select_actions
    navigation_envs = []

    def fake_planner_actions(_planner, env):
        navigation_envs.append(env)
        return [0, 0]

    monkeypatch.setattr(
        "src.simulation.project_rollout._MockShortestPathPlanner.actions",
        fake_planner_actions,
    )
    monkeypatch.setattr(
        "src.simulation.project_rollout._navigation_reset_options",
        lambda *_args: {},
    )
    adapter = GymnasiumProjectAdapter(
        SimpleNamespace(device="cpu"),
        runner,
        (),
        _DemoLogger(tmp_path),
        record_video=False,
        mock_policy=True,
        mock_seed=5,
    )
    outcome = adapter.run_option((0, 1), 2.0, (1, 1, 1, 1), step_index=0)

    assert outcome.succeeded
    assert outcome.checkpoint_path == "mock_policy:prioritized_bfs"
    assert runner.selected_actions.tolist() == [[0, 0]]
    assert navigation_envs == [runner.env]
    assert not runner.mac.loaded
    assert runner.mac.select_actions is original_select_actions


def test_gymnasium_demo_loads_run_config_and_persists_summary(
    monkeypatch,
    tmp_path,
):
    artifact_root = tmp_path / "artifacts"
    candidate_dir = artifact_root / "seed_17" / "context_unified" / "pg_0.65"
    candidate_dir.mkdir(parents=True)
    (candidate_dir / "candidate_manifest.json").write_text(
        json.dumps(
            {
                "status": "certified",
                "seed": 17,
                "pg": 0.65,
                "context_id": "unified",
            }
        ),
        encoding="utf-8",
    )
    task_policy, communication_policy = _policies()
    task_policy = task_policy.iloc[[0]].copy()
    communication_policy = communication_policy.iloc[[0]].copy()
    task_policy.to_csv(candidate_dir / "task_policy.csv", index=False)
    communication_policy.to_csv(
        candidate_dir / "comms_budget_policy.csv",
        index=False,
    )
    artifact = LowLevelPolicyArtifact(
        seed=17,
        subtask_edge=(0, 1),
        communication_capacity=1.0,
        initial_state_distribution=StateDistribution.singleton((1, 2)),
        timestep=100,
        checkpoint_path="checkpoint",
        config_hash="shared-conditional-v1",
    )
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "seed:\n"
        "  value: 17\n"
        "env:\n"
        "  value: team-nav-v0\n"
        "msg_budget_per_agent:\n"
        "  value: [0, 1]\n"
        "hierarchical:\n"
        "  value:\n"
        "    task_sequence: [[0, 1], [1, 2]]\n"
        "env_args:\n"
        "  value:\n"
        "    n_agents: 3\n"
        "    navigation_config: navigation.yaml\n",
        encoding="utf-8",
    )

    class FakeRunner:
        def __init__(self):
            self.env = type(
                "FakeEnv",
                (),
                {
                    "terminate_on_task_completed": False,
                    "close": lambda _self: None,
                },
            )()
            self.mac = type("FakeMAC", (), {"load_models": lambda *_args: None})()

        def _step(self, actions):
            return actions

        def run(self, **kwargs):
            assert kwargs["test_mode"]
            self._step(np.array([[0, 1]]))
            return {
                "final_info": {
                    "task_completed": True,
                    "final_state": [[3, 4]],
                    "route_hazard_checked": False,
                }
            }

        def close_env(self):
            pass

    runner = FakeRunner()
    built_args = {}

    def fake_build_sim(args, _logger):
        built_args["args"] = args
        built_args["rng_values"] = (
            random.random(),
            np.random.random(),
            th.rand(1).item(),
        )
        return args, runner, None, None

    monkeypatch.setattr(
        "src.simulation.project_rollout.build_sim",
        fake_build_sim,
    )
    monkeypatch.setattr(
        "src.simulation.project_rollout.read_option_policy_manifest",
        lambda *_args: (artifact,),
    )
    monkeypatch.setattr(
        "src.simulation.project_rollout.load_option_policy_weights_artifact",
        lambda _artifact: {},
    )
    monkeypatch.setattr(
        "src.simulation.project_rollout._navigation_reset_options",
        lambda *_args: {
            "navigation_init_state_dist": {
                "states": [[[1, 2]]],
                "probs": [1.0],
            }
        },
    )

    output_dir = tmp_path / "demo-output"
    summary = run_gymnasium_project_demo(
        config_path=config_path,
        artifact_root=artifact_root,
        seed=17,
        pg=0.65,
        context_id="unified",
        rollout_seed=29,
        output_dir=output_dir,
        record_video=False,
    )

    assert summary["status"] == "success"
    assert summary["rollout_seed"] == 29
    assert summary["final_joint_state"] == [3, 4]
    assert built_args["args"].seed == 29
    assert built_args["args"].env_args["seed"] == 29
    assert built_args["args"].env_args["key"] == "team-nav-v0"
    assert built_args["args"].condition_on_msg_budget is True
    assert built_args["args"].condition_on_subtask is True
    assert built_args["args"].subtask_contexts == [[0, 1], [1, 2]]
    assert built_args["args"].env_args["msg_budget_per_agent"] == [0, 1]
    assert built_args["rng_values"] == pytest.approx(
        (
            random.Random(29).random(),
            np.random.RandomState(29).random_sample(),
            th.rand(1, generator=th.Generator().manual_seed(29)).item(),
        )
    )
    assert (output_dir / "project_rollout.jsonl").is_file()
    assert (output_dir / "project_rollout_summary.json").is_file()
    assert summary["merged_video_path"] is None
