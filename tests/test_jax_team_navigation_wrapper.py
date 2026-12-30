from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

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
MAP_NAME = "2h_merge_project_goal_3_agents"
REWARD_CONFIG = {"simultaneous_goal_reward_type": "per_step_arrival_group_size"}


@pytest.fixture
def jax_backend():
    pytest.importorskip("jax")
    from src.envs import REGISTRY
    from src.envs.jax_team_navigation_wrapper import (
        JaxBasicGymnasiumWrapper,
        JaxTeamNavigationEnv,
    )

    return REGISTRY["team-nav-v0"], JaxBasicGymnasiumWrapper, JaxTeamNavigationEnv


def _env_args() -> dict:
    return {
        "key": "team-nav-v0",
        "seed": 17,
        "navigation_config": str(CONFIG_PATH),
        "map_name": MAP_NAME,
        "width": 10,
        "height": 10,
        "n_agents": 3,
        "n_agents_delay": 0,
        "team_delay_prob": 0.0,
        "max_episode_steps": 30,
        "goal_type": "simultaneous_arrival",
        "reward_config": REWARD_CONFIG,
    }


def test_jax_gym_adapter_supports_reset_step_and_dependent_spawns(
    jax_backend,
):
    _, _, jax_env_type = jax_backend
    env = jax_env_type(
        config_path=CONFIG_PATH,
        map_name=MAP_NAME,
        n_agents=3,
        n_agents_delay=0,
        team_delay_prob=0.0,
        goal_type="simultaneous_arrival",
        reward_config=REWARD_CONFIG,
        episode_limit=30,
    )
    try:
        obs, reset_info = env.reset(
            seed=7,
            options={
                "navigation_task_transition": (0, 1),
                "navigation_init_state_dist": {
                    "states": [[[5, 1], [5, 2], [5, 3]]],
                    "probs": [1.0],
                },
                "near_goal_start": True,
                "project_route_hazard_checked": True,
            },
        )

        assert obs.shape == (3, 13)
        assert env.state.shape == (40,)
        assert reset_info["final_state"] == ((5, 1), (5, 2), (5, 3))
        assert reset_info["near_goal_start"] == 1
        assert reset_info["route_hazard_checked"]
        assert env.get_env_info() == {
            "n_agents": 3,
            "n_actions": 5,
            "state_shape": 40,
            "obs_shape": 13,
            "episode_limit": 30,
        }
        assert env.render().ndim == 3

        next_obs, reward, terminated, truncated, info = env.step([4, 4, 4])
        assert next_obs.shape == (3, 13)
        assert reward == 1.0
        assert terminated
        assert not truncated
        assert info["task_completed"]
        assert info["final_state"] == ((6, 1), (6, 2), (6, 3))
        assert env.render().ndim == 3
    finally:
        env.close()


def test_activate_navigation_task_applies_dependent_spawn_distribution(
    jax_backend,
):
    _, _, jax_env_type = jax_backend
    env = jax_env_type(
        config_path=CONFIG_PATH,
        map_name=MAP_NAME,
        n_agents=3,
        n_agents_delay=0,
        team_delay_prob=0.0,
        goal_type="simultaneous_arrival",
        reward_config=REWARD_CONFIG,
        episode_limit=30,
    )
    try:
        env.reset(seed=19, options={"navigation_task_transition": (0, 1)})
        task_index = env.map_data.index_for((0, 3))
        start = np.asarray(env.map_data.spec.start_positions[task_index, 0])
        env.activate_navigation_task(
            0,
            3,
            init_state_dist={
                "states": [start.tolist()],
                "probs": [1.0],
            },
        )

        positions = np.rint(
            env.obs[:, :2] * np.asarray(env.map_data.spec.coordinate_scale)
        ).astype(np.int32)
        np.testing.assert_array_equal(positions, start)
        goals = np.asarray(env.map_data.spec.goal_positions[task_index])
        goal_features = (
            goals / np.asarray(env.map_data.spec.coordinate_scale)
        ).reshape(-1)
        expected_goal_features = np.broadcast_to(
            goal_features,
            (3, goal_features.size),
        )
        np.testing.assert_allclose(env.obs[:, 2:-1], expected_goal_features)
    finally:
        env.close()


def test_registry_keeps_default_backend_and_allows_jax_opt_in(jax_backend):
    env_fn, jax_wrapper_type, _ = jax_backend
    default_env = env_fn(**_env_args())
    jax_env = env_fn(**_env_args(), jax_backend=True)
    try:
        assert not isinstance(default_env, jax_wrapper_type)
        assert isinstance(jax_env, jax_wrapper_type)
        jax_env.reset(
            seed=5,
            options={"navigation_task_transition": (0, 1)},
        )
        assert jax_env.state.shape == (1, 40)
        assert jax_env.obs.shape == (1, 3, 13)
        assert jax_env.get_env_info()["n_actions"] == 5
    finally:
        default_env.close()
        jax_env.close()


def test_hierarchical_wrapper_injects_jax_low_level_backend(jax_backend):
    env_fn, jax_wrapper_type, _ = jax_backend
    env = env_fn(**_env_args(), hierarchical=True, jax_backend=True)
    try:
        assert isinstance(env.env, jax_wrapper_type)
        _, info = env.reset(seed=11, options={"hl_task": (0, 1)})
        assert info["navigation_task_state"] == 1
        assert env.state["ll_state"].shape == (1, 40)
        assert env.obs.shape == (1, 3, 13)
    finally:
        env.close()


def test_episode_runner_runs_sequential_jax_episodes(jax_backend):
    import torch as th

    from src.runners.episode_runner import EpisodeRunner

    class NoOpMAC:
        def init_hidden(self, batch_size):
            assert batch_size == 1

    args = SimpleNamespace(
        batch_size_run=1,
        env="team-nav-v0",
        env_args={
            **_env_args(),
            "jax_backend": True,
            "n_agents_delay": 0,
            "team_delay_prob": 0.0,
        },
        common_reward=True,
        reward_scalarisation=None,
        n_agents=3,
        device="cpu",
        action_selector="action_space",
        live_render=False,
        render=False,
        runner_log_interval=1,
        test_nepisode=1,
        t_max=1,
    )
    runner = EpisodeRunner(args, logger=None)
    scheme = {
        "state": {"vshape": 40},
        "obs": {"vshape": 13, "group": "agents"},
        "actions": {"vshape": (1,), "group": "agents", "dtype": th.long},
        "avail_actions": {"vshape": 5, "group": "agents"},
        "reward": {"vshape": 1},
        "terminated": {"vshape": 1, "dtype": th.uint8},
    }
    runner.setup(scheme, {"agents": 3}, {}, NoOpMAC())
    try:
        result = runner.run(
            test_mode=True,
            reset_options={"hl_task": (0, 1)},
        )
        assert runner.batch_size == 1
        assert result["final_info"]["navigation_task_state"] == 1
        assert result["batch"]["state"].shape[0] == 1
    finally:
        runner.close_env()


def test_jax_adapter_rejects_unrepresentable_distribution(jax_backend):
    _, _, jax_env_type = jax_backend
    env = jax_env_type(
        config_path=CONFIG_PATH,
        map_name=MAP_NAME,
        n_agents=3,
        n_agents_delay=0,
        team_delay_prob=0.0,
        goal_type="simultaneous_arrival",
        reward_config=REWARD_CONFIG,
        episode_limit=30,
    )
    try:
        with pytest.raises(ValueError, match="capacity"):
            env.reset(
                seed=1,
                options={
                    "navigation_task_transition": (0, 1),
                    "navigation_init_state_dist": {
                        "states": [[[5, 1], [5, 2], [5, 3]] for _ in range(129)],
                        "probs": [1.0 / 129] * 129,
                    },
                },
            )
    finally:
        env.close()


@pytest.mark.parametrize("n_agents", [3, 5, 7])
def test_jax_adapter_supports_exp58_team_sizes(jax_backend, n_agents):
    _, _, jax_env_type = jax_backend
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
    config_path = team_navigation_root / config_name
    env = jax_env_type(
        config_path=config_path,
        map_name=map_name,
        n_agents=n_agents,
        n_agents_delay=n_agents,
        team_delay_prob=0.0,
        goal_type="simultaneous_arrival",
        reward_config=REWARD_CONFIG,
        episode_limit=2,
    )
    try:
        obs, _ = env.reset(seed=7, options={"hl_task": (0, 1)})
        goal_count = env.map_data.spec.goal_positions.shape[1]
        expected_obs_shape = (n_agents, 3 + 2 * goal_count)
        assert (
            env.map_data.spec.start_positions.shape[1]
            == env.map_data.spec.near_goal_positions.shape[1]
        )
        expected_start_count = {5: 252, 7: 3432}.get(n_agents)
        if expected_start_count is not None:
            assert (
                env.map_data.spec.start_positions.shape[1] == expected_start_count
            )
        assert obs.shape == expected_obs_shape
        assert env.get_env_info()["n_agents"] == n_agents
        assert env.state.shape == (2 * n_agents * goal_count + 3 * n_agents + 1,)

        next_obs, _, _, _, _ = env.step([0] * n_agents)
        assert next_obs.shape == expected_obs_shape
        assert env.render().ndim == 3
    finally:
        env.close()
