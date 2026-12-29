import importlib
from pathlib import Path

import numpy as np
import pytest
import yaml
from gym_multigrid.envs.team_navigation import TeamNavigationEnv

ROOT = Path(__file__).parents[1]
NUM_AGENTS = 3
CONFIG_PATH = (
    ROOT
    / "submodules"
    / "gym-multigrid"
    / "gym_multigrid"
    / "envs"
    / "maps"
    / "team_navigation"
    / "navigation_two_hallway_merge_3_agents_upper_goals_left_1.yaml"
)
MAP_NAME = "3ga_2h_merge_project_goal"


@pytest.fixture(scope="module")
def jax_modules():
    jax = pytest.importorskip("jax")
    jnp = importlib.import_module("jax.numpy")
    jax_env = importlib.import_module("src.envs.jax_team_navigation")
    return jax, jnp, jax_env


@pytest.fixture
def target_map(jax_modules):
    _, _, jax_env = jax_modules
    return jax_env.make_target_map(
        CONFIG_PATH,
        map_name=MAP_NAME,
        n_agents_delay=0,
        team_delay_probability=0.0,
    )


def _reference_env(
    navigation_tasks,
    *,
    n_agents_delay=0,
    team_delay_probability=0.0,
):
    env = TeamNavigationEnv(
        map_name=MAP_NAME,
        width=None,
        height=None,
        n_agents=NUM_AGENTS,
        goal_type="simultaneous_arrival",
        chosen_move_prob=1.0,
        n_agents_delay=n_agents_delay,
        team_delay_prob=team_delay_probability,
        episode_limit=30,
        navigation_tasks=navigation_tasks,
    )
    env.reward_config.simultaneous_goal_reward_type = "per_step_arrival_group_size"
    return env


def test_reset_and_step_match_reference_for_simultaneous_goal_arrival(
    target_map,
    jax_modules,
):
    jax, _, jax_env = jax_modules
    with CONFIG_PATH.open() as config_file:
        navigation_tasks = yaml.safe_load(config_file)["tasks"]

    transition = (0, 1)
    task_index = target_map.index_for(transition)
    reference = _reference_env(navigation_tasks)
    try:
        config = next(
            task
            for task in navigation_tasks
            if (task["from_state"], task["to_state"]) == transition
        )
        near_goal_distribution = config["near_goal_init_state_dist"]
        options = {
            "navigation_task_transition": transition,
            "navigation_init_state_dist": near_goal_distribution,
            "near_goal_start": True,
            "project_route_hazard_checked": True,
        }
        reference.reset(seed=7, options=options)
        state = jax_env.reset(
            jax.random.PRNGKey(9),
            task_index,
            True,
            target_map.spec,
            route_hazard_checked=True,
        )

        np.testing.assert_array_equal(
            np.asarray(state.positions),
            np.asarray([[[5, 1], [5, 2], [5, 3]]])[0],
        )
        np.testing.assert_allclose(
            np.asarray(jax_env.observe(state, target_map.spec)), reference.obs
        )
        np.testing.assert_allclose(
            np.asarray(jax_env.global_state(state, target_map.spec)),
            np.asarray(reference.state, dtype=np.float32),
        )

        result = jax_env.checked_step(state, [4, 4, 4], target_map.spec)
        reference_obs, reference_reward, reference_terminated, _, reference_info = (
            reference.step(np.asarray([4, 4, 4], dtype=np.int64))
        )
        np.testing.assert_array_equal(
            np.asarray(result.state.positions),
            np.asarray([[[6, 1], [6, 2], [6, 3]]])[0],
        )
        np.testing.assert_allclose(np.asarray(result.observation), reference_obs)
        np.testing.assert_allclose(np.asarray(result.reward), reference_reward)
        assert bool(result.terminated) is reference_terminated is True
        assert not bool(result.truncated)
        assert bool(result.info.task_completed) is reference_info["task_completed"]
        assert bool(result.info.route_hazard_checked)
        assert not bool(result.info.route_hazard_triggered)
        np.testing.assert_array_equal(
            np.asarray(jax_env.global_state(result.state, target_map.spec)),
            reference.state,
        )
    finally:
        reference.close()


def test_randomized_trajectories_match_reference_for_every_task(
    target_map,
    jax_modules,
):
    jax, _, jax_env = jax_modules
    with CONFIG_PATH.open() as config_file:
        navigation_tasks = yaml.safe_load(config_file)["tasks"]

    reference = _reference_env(navigation_tasks)
    action_rng = np.random.default_rng(31)
    try:
        for task_config in navigation_tasks:
            transition = (
                task_config["from_state"],
                task_config["to_state"],
            )
            task_index = target_map.index_for(transition)
            state = jax_env.reset(
                jax.random.PRNGKey(task_index + 40),
                task_index,
                False,
                target_map.spec,
                route_hazard_checked=True,
            )
            start_positions = np.asarray(state.positions)
            reference.reset(
                seed=task_index + 40,
                options={
                    "navigation_task_transition": transition,
                    "navigation_init_state_dist": {
                        "states": [start_positions.tolist()],
                        "probs": [1.0],
                    },
                    "project_route_hazard_checked": True,
                },
            )

            for _ in range(20):
                actions = action_rng.integers(0, 5, size=NUM_AGENTS)
                result = jax_env.checked_step(state, actions, target_map.spec)
                reference_obs, reference_reward, reference_terminated, _, _ = (
                    reference.step(actions)
                )
                np.testing.assert_array_equal(
                    np.asarray(result.state.positions),
                    np.asarray([agent.pos for agent in reference.agents]),
                )
                np.testing.assert_array_equal(
                    np.asarray(result.state.first_goal_hit),
                    np.asarray([agent.t_first_hit_goal for agent in reference.agents]),
                )
                np.testing.assert_allclose(
                    np.asarray(result.observation),
                    reference_obs,
                    rtol=2e-7,
                    atol=0,
                )
                np.testing.assert_allclose(
                    np.asarray(result.reward),
                    reference_reward,
                )
                np.testing.assert_allclose(
                    np.asarray(jax_env.global_state(result.state, target_map.spec)),
                    np.asarray(reference.state, dtype=np.float32),
                    rtol=2e-7,
                    atol=0,
                )
                assert bool(result.terminated) is bool(reference_terminated)
                if bool(result.terminated):
                    break
                state = result.state
    finally:
        reference.close()


def test_route_hazard_transition_matches_reference(target_map, jax_modules):
    jax, jnp, jax_env = jax_modules
    with CONFIG_PATH.open() as config_file:
        navigation_tasks = yaml.safe_load(config_file)["tasks"]

    task_index = target_map.index_for((0, 1))
    reference = _reference_env(navigation_tasks)
    try:
        reference.reset(
            seed=51,
            options={"navigation_task_transition": (0, 1)},
        )
        x_min, x_max, y_min, y_max = np.asarray(
            target_map.spec.failure_regions[task_index]
        )
        goal_positions = {
            tuple(position)
            for position in np.asarray(target_map.spec.goal_positions[task_index])[
                np.asarray(target_map.spec.goal_mask[task_index])
            ]
        }
        hazard_position = next(
            (x, y)
            for y in range(int(y_min), int(y_max) + 1)
            for x in range(int(x_min), int(x_max) + 1)
            if reference.init_grid.get(x, y) is None and (x, y) not in goal_positions
        )
        start_positions = np.asarray(target_map.spec.start_positions[task_index][0])
        positions = start_positions.copy()
        positions[0] = hazard_position

        reference.reset(
            seed=52,
            options={
                "navigation_task_transition": (0, 1),
                "navigation_init_state_dist": {
                    "states": [positions.tolist()],
                    "probs": [1.0],
                },
            },
        )
        reference._active_navigation_failure_probability = 1.0
        hazard_spec = target_map.spec._replace(
            failure_probabilities=target_map.spec.failure_probabilities.at[
                task_index
            ].set(1.0)
        )
        state = jax_env.reset(
            jax.random.PRNGKey(52),
            task_index,
            False,
            hazard_spec,
        )._replace(positions=jnp.asarray(positions))

        result = jax_env.checked_step(state, [0, 0, 0], hazard_spec)
        _, _, reference_terminated, _, reference_info = reference.step(
            np.zeros(NUM_AGENTS, dtype=np.int64)
        )

        assert bool(result.info.route_hazard_triggered)
        assert bool(result.info.route_hazard_checked)
        assert bool(result.info.navigation_failure)
        assert bool(result.terminated) is bool(reference_terminated) is True
        assert reference_info["route_hazard_triggered"]
        assert reference_info["navigation_failure"]
    finally:
        reference.close()


def test_batch_reset_accepts_independent_task_and_start_contexts(
    target_map,
    jax_modules,
):
    jax, jnp, jax_env = jax_modules
    transitions = [(0, 1), (0, 3), (1, 2), (3, 2)]
    task_indices = jnp.asarray(
        [target_map.index_for(transition) for transition in transitions]
    )
    near_goal_starts = jnp.asarray([False, True, False, True])
    keys = jax.random.split(jax.random.PRNGKey(17), len(transitions))

    states = jax_env.batch_reset(
        keys,
        task_indices,
        near_goal_starts,
        target_map.spec,
    )

    np.testing.assert_array_equal(np.asarray(states.task_index), task_indices)
    np.testing.assert_array_equal(
        np.asarray(states.near_goal_start),
        near_goal_starts,
    )
    for row, (transition, near_goal) in enumerate(
        zip(transitions, np.asarray(near_goal_starts), strict=True)
    ):
        task_index = target_map.index_for(transition)
        distribution = (
            target_map.spec.near_goal_positions[task_index]
            if near_goal
            else target_map.spec.start_positions[task_index]
        )
        probabilities = (
            target_map.spec.near_goal_probabilities[task_index]
            if near_goal
            else target_map.spec.start_probabilities[task_index]
        )
        valid_starts = np.asarray(distribution)[np.asarray(probabilities) > 0]
        assert any(
            np.array_equal(np.asarray(states.positions[row]), start)
            for start in valid_starts
        )
    first_state = jax.tree_util.tree_map(lambda value: value[0], states)
    assert jax_env.observe(first_state, target_map.spec).shape == (NUM_AGENTS, 13)


def test_context_sampler_returns_valid_independent_episode_contexts(jax_modules):
    jax, jnp, jax_env = jax_modules
    keys = jax.random.split(jax.random.PRNGKey(21), 12)
    next_keys, task_indices, near_goal_starts = jax_env.sample_batch_contexts(
        keys,
        jnp.full((5,), 0.2),
        0.35,
    )

    assert next_keys.shape == keys.shape
    assert not np.array_equal(
        np.asarray(jax.random.key_data(next_keys)),
        np.asarray(jax.random.key_data(keys)),
    )
    assert task_indices.shape == (12,)
    assert near_goal_starts.shape == (12,)
    assert np.all((np.asarray(task_indices) >= 0) & (np.asarray(task_indices) < 5))
    assert np.asarray(near_goal_starts).dtype == np.bool_


def test_delay_flags_and_delay_step_count_match_reference(jax_modules):
    jax, _, jax_env = jax_modules
    delayed_map = jax_env.make_target_map(
        CONFIG_PATH,
        map_name=MAP_NAME,
        n_agents_delay=3,
        team_delay_probability=1.0,
    )
    with CONFIG_PATH.open() as config_file:
        navigation_tasks = yaml.safe_load(config_file)["tasks"]
    reference = _reference_env(
        navigation_tasks,
        n_agents_delay=3,
        team_delay_probability=1.0,
    )
    try:
        task_index = delayed_map.index_for((0, 1))
        state = jax_env.reset(
            jax.random.PRNGKey(61),
            task_index,
            False,
            delayed_map.spec,
        )
        assert int(np.asarray(state.delay_candidates).sum()) == 3
        assert bool(np.asarray(state.delayed_agents).all())

        start_positions = np.asarray(state.positions)
        reference.reset(
            seed=61,
            options={
                "navigation_task_transition": (0, 1),
                "navigation_init_state_dist": {
                    "states": [start_positions.tolist()],
                    "probs": [1.0],
                },
            },
        )
        result = jax_env.checked_step(state, [0, 0, 0], delayed_map.spec)
        reference_obs, _, _, _, reference_info = reference.step(
            np.zeros(NUM_AGENTS, dtype=np.int64)
        )

        assert int(result.info.episode_delay_steps) == 1
        assert result.info.episode_delay_steps == reference_info["episode_delay_steps"]
        np.testing.assert_allclose(np.asarray(result.observation), reference_obs)
    finally:
        reference.close()


def test_checked_step_rejects_invalid_action_shapes_and_values(
    target_map,
    jax_modules,
):
    jax, _, jax_env = jax_modules
    state = jax_env.reset(
        jax.random.PRNGKey(3),
        target_map.index_for((0, 1)),
        False,
        target_map.spec,
    )
    with pytest.raises(ValueError, match="shape"):
        jax_env.checked_step(state, [0, 1], target_map.spec)
    with pytest.raises(ValueError, match="action IDs"):
        jax_env.checked_step(state, [0, 1, 5], target_map.spec)
    with pytest.raises(TypeError, match="integer"):
        jax_env.checked_step(
            state,
            np.asarray([0.0, 1.0, 2.0]),
            target_map.spec,
        )
