from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch as th

from src.components.transforms import OneHot

ROOT = Path(__file__).parents[1]
CONFIG_PATH = (
    ROOT
    / "submodules"
    / "gym-multigrid"
    / "gym_multigrid"
    / "envs"
    / "maps"
    / "team_navigation"
    / "navigation_two_hallway_merge_3_agents.yaml"
)


class ConstantRightMAC:
    def init_hidden(self, batch_size):
        assert batch_size == 2

    def select_actions(self, ep_batch, t_ep, t_env, bs, test_mode=False):
        if t_ep > 0:
            previous_actions = ep_batch["actions_onehot"][bs, t_ep - 1]
            assert th.all(previous_actions[..., 4] == 1)
        return th.full((len(bs), 3), 4, dtype=th.long)


def _runner_args():
    return SimpleNamespace(
        batch_size_run=2,
        env="team-nav-v0",
        env_args={
            "key": "team-nav-v0",
            "seed": 17,
            "navigation_config": str(CONFIG_PATH),
            "map_name": "2h_merge_project_goal_3_agents",
            "width": 10,
            "height": 10,
            "n_agents": 3,
            "n_agents_delay": 0,
            "team_delay_prob": 0.0,
            "max_episode_steps": 30,
            "goal_type": "simultaneous_arrival",
            "reward_config": {
                "simultaneous_goal_reward_type": "per_step_arrival_group_size"
            },
            "jax_backend": True,
        },
        common_reward=True,
        reward_scalarisation=None,
        device="cpu",
        action_selector="fixed",
        runner_log_interval=10**9,
        t_max=1,
        n_agents=3,
        condition_on_subtask=True,
        subtask_contexts=[(0, 1), (0, 3)],
    )


def _reset_options():
    return [
        {
            "hl_task": (0, 1),
            "navigation_init_state_dist": {
                "states": [[[5, 1], [5, 2], [5, 3]]],
                "probs": [1.0],
            },
            "near_goal_start": True,
            "project_route_hazard_checked": True,
        },
        {
            "hl_task": (0, 3),
            "navigation_init_state_dist": {
                "states": [[[1, 5], [1, 6], [1, 7]]],
                "probs": [1.0],
            },
            "project_route_hazard_checked": True,
        },
    ]


def test_jax_vmap_runner_batches_independent_contexts_and_training(monkeypatch):
    pytest.importorskip("jax")
    from src.runners import REGISTRY

    runner = REGISTRY["jax_vmap"](_runner_args(), logger=None)
    env_info = runner.get_env_info()
    scheme = {
        "state": {"vshape": env_info["state_shape"]},
        "obs": {"vshape": env_info["obs_shape"], "group": "agents"},
        "actions": {
            "vshape": (1,),
            "group": "agents",
            "dtype": th.long,
        },
        "avail_actions": {
            "vshape": (env_info["n_actions"],),
            "group": "agents",
            "dtype": th.int,
        },
        "reward": {"vshape": (1,)},
        "terminated": {"vshape": (1,), "dtype": th.uint8},
        "policy_context": {"vshape": (2,)},
    }
    preprocess = {
        "actions": ("actions_onehot", [OneHot(out_dim=env_info["n_actions"])])
    }
    runner.setup(
        scheme,
        {"agents": env_info["n_agents"]},
        preprocess,
        ConstantRightMAC(),
    )
    spec_builds = []
    original_spec_builder = runner._env._spec_with_distribution

    def count_spec_builds(spec, task_index, distribution):
        spec_builds.append(task_index)
        return original_spec_builder(spec, task_index, distribution)

    monkeypatch.setattr(
        runner._env,
        "_spec_with_distribution",
        count_spec_builds,
    )
    try:
        result = runner.run(test_mode=True, reset_options=_reset_options())

        assert len(spec_builds) == 2
        assert result["log_stats"]["test_ep_length_mean"] == 15.5
        assert result["log_stats"]["test_task_completed_mean"] == 0.5
        assert runner.t_env == 0
        filled = result["batch"]["filled"][:, :, 0].cpu().numpy()
        np.testing.assert_array_equal(filled[0, :2], np.ones(2))
        assert not filled[0, 2:].any()
        np.testing.assert_array_equal(filled[1], np.ones(31))
        np.testing.assert_array_equal(
            result["batch"]["policy_context"][:, 0].cpu().numpy(),
            np.asarray([[1, 0], [0, 1]], dtype=np.float32),
        )
        assert [
            info["navigation_task_transition"] for info in result["final_infos"]
        ] == [(0, 1), (0, 3)]
        assert result["final_infos"][0]["task_completed"]
        assert not result["final_infos"][1]["task_completed"]

        training_batch = runner.run(
            test_mode=False,
            reset_options=_reset_options(),
        )
        assert len(spec_builds) == 2
        assert training_batch["filled"].shape[0] == 2
        assert runner.t_env == 31
    finally:
        runner.close_env()


def test_jax_vmap_runner_restores_rngs_for_matched_context_evaluation():
    pytest.importorskip("jax")
    from src.runners import REGISTRY

    runner = REGISTRY["jax_vmap"](_runner_args(), logger=None)
    try:
        initial_states = runner.get_env_rng_states()
        runner._rng_keys = runner._rng_keys + runner._jnp.uint32(1)
        runner._numpy_rngs[0].random()
        runner.set_env_rng_states(initial_states)

        restored_states = runner.get_env_rng_states()
        np.testing.assert_array_equal(
            restored_states["jax_keys"],
            initial_states["jax_keys"],
        )
        assert restored_states["numpy_rng_states"] == initial_states["numpy_rng_states"]
        runner.set_env_attr("terminate_on_task_completed", True)
        runner.set_env_attr("terminate_on_task_completed", False)
    finally:
        runner.close_env()


def test_jax_vmap_runner_fused_rollout_matches_stepwise_mac_path(
    tmp_path,
    monkeypatch,
):
    pytest.importorskip("jax")
    import jax.numpy as jnp

    from src.controllers.maic_jax_controller import MAICJaxMAC
    from src.runners import REGISTRY

    args = _runner_args()
    args.use_cuda = False
    args.n_actions = 5
    args.hidden_dim = 8
    args.nn_hidden_size = 8
    args.latent_dim = 2
    args.attention_dim = 4
    args.var_floor = 0.002
    args.mi_loss_weight = 0.001
    args.entropy_loss_weight = 0.01
    args.condition_on_msg_budget = False
    args.unique_policy_per_msg_budget = False
    args.msg_filter_type = "hard_topk"
    args.msg_drop_rate = None
    args.team_msg_drop_rate = None
    args.soft_topk_base_temperature = 0.025
    args.obs_last_action = True
    args.obs_agent_id = True
    args.agent_output_type = "q"
    args.action_selector = "epsilon_greedy"
    args.epsilon_start = 1.0
    args.epsilon_finish = 0.05
    args.epsilon_anneal_time = 100
    args.evaluation_epsilon = 0.0

    runners = [
        REGISTRY["jax_vmap"](args, logger=None),
        REGISTRY["jax_vmap"](args, logger=None),
    ]
    try:
        env_info = runners[0].get_env_info()
        scheme = {
            "state": {"vshape": env_info["state_shape"]},
            "obs": {"vshape": env_info["obs_shape"], "group": "agents"},
            "actions": {
                "vshape": (1,),
                "group": "agents",
                "dtype": th.long,
            },
            "actions_onehot": {
                "vshape": (env_info["n_actions"],),
                "group": "agents",
            },
            "avail_actions": {
                "vshape": (env_info["n_actions"],),
                "group": "agents",
                "dtype": th.int,
            },
            "reward": {"vshape": (1,)},
            "terminated": {"vshape": (1,), "dtype": th.uint8},
            "policy_context": {"vshape": (2,)},
        }
        groups = {"agents": env_info["n_agents"]}
        preprocess = {
            "actions": ("actions_onehot", [OneHot(out_dim=env_info["n_actions"])])
        }
        for runner in runners:
            mac = MAICJaxMAC(scheme, groups, args)
            runner.setup(scheme, groups, preprocess, mac)
            assert runner._fused_rollout is not None
        runners[1]._fused_rollout = None

        fused_batch = runners[0].run(
            test_mode=False,
            reset_options=_reset_options(),
        )
        stepwise_batch = runners[1].run(
            test_mode=False,
            reset_options=_reset_options(),
        )

        for key in fused_batch.data.transition_data:
            assert th.equal(
                fused_batch.data.transition_data[key],
                stepwise_batch.data.transition_data[key],
            ), key
        assert runners[0]._final_infos == runners[1]._final_infos
        assert runners[0]._episode_lengths == runners[1]._episode_lengths
        assert runners[0].t_env == runners[1].t_env
        np.testing.assert_allclose(
            np.asarray(runners[0].mac.hidden_states),
            np.asarray(runners[1].mac.hidden_states),
            rtol=1e-6,
            atol=1e-7,
        )
        np.testing.assert_array_equal(
            np.asarray(runners[0].mac._rng_key),
            np.asarray(runners[1].mac._rng_key),
        )

        # Force one short and one timeout episode to exercise padded MAC inputs.
        for runner in runners:
            fc2 = runner.mac.params["fc2"]
            runner.mac.params["fc2"] = {
                "kernel": jnp.zeros_like(fc2["kernel"]),
                "bias": jnp.asarray([0, 0, 0, 0, 10], dtype=jnp.float32),
            }
            dense2 = runner.mac.params["msg_net"]["dense2"]
            runner.mac.params["msg_net"]["dense2"] = {
                "kernel": jnp.zeros_like(dense2["kernel"]),
                "bias": jnp.zeros_like(dense2["bias"]),
            }
        runners[1].mac.batch_stats = runners[0].mac.batch_stats

        fused_eval = runners[0].run(test_mode=True, reset_options=_reset_options())
        stepwise_eval = runners[1].run(test_mode=True, reset_options=_reset_options())
        assert runners[0]._episode_lengths == [1, 30]
        assert runners[1]._episode_lengths == [1, 30]
        for key in fused_eval["batch"].data.transition_data:
            assert th.equal(
                fused_eval["batch"].data.transition_data[key],
                stepwise_eval["batch"].data.transition_data[key],
            ), key
        assert fused_eval["final_infos"] == stepwise_eval["final_infos"]
        assert fused_eval["log_stats"] == stepwise_eval["log_stats"]
        for module_name in ("embed_net", "variational_dist_net"):
            for stat_name in ("running_mean", "running_var"):
                np.testing.assert_allclose(
                    np.asarray(
                        runners[0].mac.batch_stats[module_name][stat_name]
                    ),
                    np.asarray(
                        runners[1].mac.batch_stats[module_name][stat_name]
                    ),
                    rtol=1e-6,
                    atol=1e-7,
                )
            assert (
                int(
                    runners[0].mac.batch_stats[module_name]["num_batches_tracked"]
                )
                == int(
                    runners[1].mac.batch_stats[module_name]["num_batches_tracked"]
                )
            )
        assert runners[0].t_env == runners[1].t_env

        recorders = []

        class FakeRecorder:
            def __init__(self, env, **kwargs):
                self.env = env
                self.recording = False
                self.frames = []
                recorders.append(self)

            def start_recording(self, video_name):
                self.recording = True
                self.video_name = video_name
                self._capture_frame()

            def _capture_frame(self):
                self.frames.append(self.env.render())

            def stop_recording(self, save=True):
                self.recording = False

            def close(self):
                pass

        class FakeLogger:
            dir = str(tmp_path)

            def __init__(self):
                self.logged_videos = []

            def info(self, message):
                pass

            def log_videos(self, **kwargs):
                self.logged_videos.append(kwargs)

        from src.utils import record_video

        monkeypatch.setattr(record_video, "RecordVideoExtended", FakeRecorder)
        logger = FakeLogger()
        runners[0].logger = logger
        runners[0].start_recording(1, video_prefix="exp58-test", t_env=0)
        runners[0].run(test_mode=True, reset_options=_reset_options())
        assert runners[0]._recording_remaining == 0
        assert len(recorders[0].frames) >= 3
        runners[0].stop_recording(t_env=0, video_prefix="exp58-test")
        assert len(logger.logged_videos) == 1
        assert runners[0]._record_video is None
    finally:
        for runner in runners:
            runner.close_env()


@pytest.mark.parametrize("n_agents", [3, 5, 7])
def test_jax_vmap_runner_supports_hierarchical_exp58_team_sizes(n_agents):
    pytest.importorskip("jax")
    from src.controllers.maic_jax_controller import MAICJaxMAC
    from src.runners import REGISTRY

    args = _runner_args()
    args.batch_size_run = 1
    args.n_agents = n_agents
    team_navigation_root = (
        ROOT
        / "submodules"
        / "gym-multigrid"
        / "gym_multigrid"
        / "envs"
        / "maps"
        / "team_navigation"
    )
    config_name, map_name = {
        3: (
            "navigation_two_hallway_merge_3_agents.yaml",
            "2h_merge_project_goal_3_agents",
        ),
        5: (
            "navigation_two_hallway_merge_5_agents.yaml",
            "2h_merge_project_goal_5_agents",
        ),
        7: (
            "navigation_two_hallway_merge_7_agents.yaml",
            "2h_merge_project_goal_7_agents_large",
        ),
    }[n_agents]
    args.env_args.update(
        {
            "navigation_config": str(team_navigation_root / config_name),
            "map_name": map_name,
            "n_agents": n_agents,
            "n_agents_delay": n_agents,
            "max_episode_steps": 2,
            "hierarchical": True,
            "terminate_on_task_completed": True,
            "msg_budget_per_agent": list(range(n_agents)),
        }
    )

    args.use_cuda = False
    args.n_actions = 5
    args.hidden_dim = 8
    args.nn_hidden_size = 8
    args.latent_dim = 2
    args.attention_dim = 4
    args.var_floor = 0.002
    args.mi_loss_weight = 0.001
    args.entropy_loss_weight = 0.01
    args.condition_on_msg_budget = False
    args.unique_policy_per_msg_budget = False
    args.msg_filter_type = "hard_topk"
    args.msg_drop_rate = None
    args.team_msg_drop_rate = None
    args.soft_topk_base_temperature = 0.025
    args.obs_last_action = True
    args.obs_agent_id = True
    args.agent_output_type = "q"
    args.action_selector = "epsilon_greedy"
    args.epsilon_start = 1.0
    args.epsilon_finish = 0.05
    args.epsilon_anneal_time = 100
    args.evaluation_epsilon = 0.0

    runner = REGISTRY["jax_vmap"](args, logger=None)
    env_info = runner.get_env_info()
    scheme = {
        "state": {"vshape": env_info["state_shape"]},
        "obs": {"vshape": env_info["obs_shape"], "group": "agents"},
        "actions": {
            "vshape": (1,),
            "group": "agents",
            "dtype": th.long,
        },
        "actions_onehot": {
            "vshape": (env_info["n_actions"],),
            "group": "agents",
        },
        "avail_actions": {
            "vshape": (env_info["n_actions"],),
            "group": "agents",
            "dtype": th.int,
        },
        "reward": {"vshape": (1,)},
        "terminated": {"vshape": (1,), "dtype": th.uint8},
        "policy_context": {"vshape": (2,)},
    }
    preprocess = {
        "actions": ("actions_onehot", [OneHot(out_dim=env_info["n_actions"])])
    }
    runner.setup(
        scheme,
        {"agents": n_agents},
        preprocess,
        MAICJaxMAC(scheme, {"agents": n_agents}, args),
    )
    assert runner._fused_rollout is not None
    try:
        result = runner.run(
            test_mode=True,
            reset_options={"hl_task": (0, 1)},
        )
        assert result["batch"]["obs"].shape[2] == n_agents
        assert result["final_infos"][0]["navigation_task_transition"] == (0, 1)
        assert result["log_stats"]["test_ep_length_mean"] == 2.0
        np.testing.assert_array_equal(
            result["batch"]["policy_context"][0, 0].cpu().numpy(),
            np.asarray([1.0, 0.0], dtype=np.float32),
        )
    finally:
        runner.close_env()
