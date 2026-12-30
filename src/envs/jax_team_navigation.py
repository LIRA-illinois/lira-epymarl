from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import yaml
from gym_multigrid.envs.team_navigation import TeamNavigationEnv

NUM_AGENTS = 3
NUM_ACTIONS = 5
DEFAULT_MAP_NAME = "3ga_2h_merge_project_goal"
DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[2]
    / "submodules"
    / "gym-multigrid"
    / "gym_multigrid"
    / "envs"
    / "maps"
    / "team_navigation"
    / "navigation_two_hallway_merge_3_agents_upper_goals_left_1.yaml"
)

_ACTION_SUPPORT = jnp.asarray(
    [
        [0, 0, 0],
        [1, 3, 4],
        [2, 3, 4],
        [3, 1, 2],
        [4, 1, 2],
    ],
    dtype=jnp.int32,
)
_ACTION_DELTAS = jnp.asarray(
    [
        [0, 0],
        [0, -1],
        [0, 1],
        [-1, 0],
        [1, 0],
    ],
    dtype=jnp.int32,
)


class NavigationMapSpec(NamedTuple):
    walkable: jax.Array
    goal_positions: jax.Array
    goal_mask: jax.Array
    start_positions: jax.Array
    start_probabilities: jax.Array
    near_goal_positions: jax.Array
    near_goal_probabilities: jax.Array
    failure_regions: jax.Array
    failure_probabilities: jax.Array
    transition_states: jax.Array
    coordinate_scale: jax.Array
    n_agents_delay: jax.Array
    delay_probability: jax.Array
    chosen_move_probability: jax.Array
    episode_limit: jax.Array


class NavigationState(NamedTuple):
    positions: jax.Array
    task_index: jax.Array
    timestep: jax.Array
    first_goal_hit: jax.Array
    delay_candidates: jax.Array
    delayed_agents: jax.Array
    route_hazard_checked: jax.Array
    last_navigation_failure: jax.Array
    episode_delay_steps: jax.Array
    near_goal_start: jax.Array
    terminated: jax.Array
    key: jax.Array


class NavigationStepInfo(NamedTuple):
    sum_goal_hit_time_difference: jax.Array
    task_completed: jax.Array
    near_goal_start: jax.Array
    near_goal_task_completed: jax.Array
    full_start_task_completed: jax.Array
    episode_delay_steps: jax.Array
    episode_had_delay: jax.Array
    navigation_task_state: jax.Array
    final_state: jax.Array
    route_hazard_triggered: jax.Array
    route_hazard_checked: jax.Array
    navigation_failure: jax.Array


class NavigationStepResult(NamedTuple):
    state: NavigationState
    observation: jax.Array
    reward: jax.Array
    terminated: jax.Array
    truncated: jax.Array
    info: NavigationStepInfo


@dataclass(frozen=True)
class TargetNavigationMap:
    spec: NavigationMapSpec
    transition_to_index: dict[tuple[int, int], int]
    config_path: Path
    map_name: str
    initial_state: int

    def index_for(self, transition: tuple[int, int]) -> int:
        try:
            return self.transition_to_index[transition]
        except KeyError as error:
            raise ValueError(
                f"Transition {transition} is not configured for this map."
            ) from error


PositionDistribution = tuple[tuple[tuple[int, int], ...], ...]


def _normalize_distribution(
    positions: object,
    probabilities: object,
    *,
    n_agents: int,
    transition: tuple[int, int],
    label: str,
) -> tuple[PositionDistribution, tuple[float, ...]]:
    position_array = np.asarray(positions, dtype=np.int32)
    probability_array = np.asarray(probabilities, dtype=np.float64)
    if (
        position_array.ndim != 3
        or position_array.shape[0] == 0
        or position_array.shape[1:] != (n_agents, 2)
        or probability_array.shape != (position_array.shape[0],)
    ):
        raise ValueError(
            f"{label} distribution for {transition} must have matching, "
            f"non-empty states with {n_agents} positions and probabilities."
        )
    if (
        not np.all(np.isfinite(probability_array))
        or np.any(probability_array < 0)
        or not np.isclose(probability_array.sum(), 1.0)
    ):
        raise ValueError(
            f"{label} probabilities for {transition} must be finite, "
            "non-negative, and sum to 1."
        )
    normalized_positions = tuple(
        tuple((int(x), int(y)) for x, y in joint_state)
        for joint_state in position_array
    )
    normalized_probabilities = tuple(
        float(probability) for probability in probability_array
    )
    return normalized_positions, normalized_probabilities


def make_target_map(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    *,
    map_name: str = DEFAULT_MAP_NAME,
    n_agents_delay: int = 3,
    team_delay_probability: float = 0.1,
    chosen_move_probability: float = 1.0,
    episode_limit: int = 30,
    initial_distribution_capacity: int = 128,
) -> TargetNavigationMap:
    """Load fixed-shape JAX data for the Exp55 three-agent map."""
    config_path = Path(config_path).resolve()
    with config_path.open() as config_file:
        navigation_config = yaml.safe_load(config_file) or {}

    task_configs = navigation_config.get("tasks", [])
    n_agents = navigation_config.get("n_agents")
    if isinstance(n_agents, bool) or not isinstance(n_agents, int) or n_agents < 1:
        raise ValueError(f"{config_path} must define a positive integer n_agents.")
    if not task_configs:
        raise ValueError(f"{config_path} must define at least one navigation task.")
    if episode_limit <= 0:
        raise ValueError("episode_limit must be positive.")
    if initial_distribution_capacity <= 0:
        raise ValueError("initial_distribution_capacity must be positive.")
    if not 0.0 <= chosen_move_probability <= 1.0:
        raise ValueError("chosen_move_probability must be in [0, 1].")

    env = TeamNavigationEnv(
        map_name=map_name,
        width=None,
        height=None,
        n_agents=n_agents,
        goal_type="simultaneous_arrival",
        chosen_move_prob=chosen_move_probability,
        n_agents_delay=n_agents_delay,
        team_delay_prob=team_delay_probability,
        episode_limit=episode_limit,
        navigation_tasks=task_configs,
    )
    env.reward_config.simultaneous_goal_reward_type = "per_step_arrival_group_size"
    try:
        transition_to_index: dict[tuple[int, int], int] = {}
        task_data = []
        max_goal_count = 0
        max_start_count = initial_distribution_capacity
        max_near_goal_count = initial_distribution_capacity

        for task_index, task_config in enumerate(task_configs):
            transition = (
                int(task_config["from_state"]),
                int(task_config["to_state"]),
            )
            catalog = env.navigation_task_catalog
            if catalog is None:
                raise RuntimeError(
                    "The target map did not create a navigation task catalog."
                )
            task = catalog.task_for(*transition)
            if task.goal_assignment != "shared_goal_set":
                raise ValueError(
                    f"Transition {transition} must use shared_goal_set goals."
                )
            if task.init_state_dist is None:
                raise ValueError(
                    f"Transition {transition} has no initial-state distribution."
                )

            near_goal_config = task_config.get("near_goal_init_state_dist")
            if near_goal_config is None:
                raw_near_goal_states = task.init_state_dist.states
                raw_near_goal_probabilities = task.init_state_dist.probs
            else:
                raw_near_goal_states = tuple(
                    tuple(tuple(position) for position in joint_state)
                    for joint_state in near_goal_config["states"]
                )
                raw_near_goal_probabilities = tuple(
                    float(probability) for probability in near_goal_config["probs"]
                )

            start_states, start_probabilities = _normalize_distribution(
                task.init_state_dist.states,
                task.init_state_dist.probs,
                n_agents=n_agents,
                transition=transition,
                label="initial-state",
            )
            near_goal_states, near_goal_probabilities = _normalize_distribution(
                raw_near_goal_states,
                raw_near_goal_probabilities,
                n_agents=n_agents,
                transition=transition,
                label="near-goal",
            )
            transition_to_index[transition] = task_index
            task_data.append(
                (
                    transition,
                    task.goal_positions,
                    start_states,
                    start_probabilities,
                    near_goal_states,
                    near_goal_probabilities,
                    task.failure_region,
                    task.failure_probability,
                )
            )
            max_goal_count = max(max_goal_count, len(task.goal_positions))
            max_start_count = max(max_start_count, len(task.init_state_dist.states))
            max_near_goal_count = max(max_near_goal_count, len(near_goal_states))

        max_distribution_count = max(max_start_count, max_near_goal_count)
        max_start_count = max_distribution_count
        max_near_goal_count = max_distribution_count

        first_transition = task_data[0][0]
        env.reset(
            seed=0,
            options={"navigation_task_transition": first_transition},
        )

        height, width = env.height, env.width
        static_grid = env.init_grid
        walkable = np.zeros((height, width), dtype=np.bool_)
        for y in range(height):
            for x in range(width):
                cell = static_grid.get(x, y)
                walkable[y, x] = cell is None or cell.can_overlap()

        transitions = np.zeros((len(task_data), 2), dtype=np.int32)
        goals = np.zeros(
            (len(task_data), max_goal_count, 2),
            dtype=np.int32,
        )
        goal_mask = np.zeros((len(task_data), max_goal_count), dtype=np.bool_)
        starts = np.zeros(
            (len(task_data), max_start_count, n_agents, 2),
            dtype=np.int32,
        )
        start_probabilities = np.zeros(
            (len(task_data), max_start_count),
            dtype=np.float32,
        )
        near_starts = np.zeros(
            (len(task_data), max_near_goal_count, n_agents, 2),
            dtype=np.int32,
        )
        near_probabilities = np.zeros(
            (len(task_data), max_near_goal_count),
            dtype=np.float32,
        )
        failure_regions = np.full((len(task_data), 4), -1, dtype=np.int32)
        failure_probabilities = np.zeros((len(task_data),), dtype=np.float32)

        for task_index, task in enumerate(task_data):
            (
                transition,
                task_goals,
                task_starts,
                task_start_probabilities,
                task_near_starts,
                task_near_probabilities,
                failure_region,
                failure_probability,
            ) = task
            transitions[task_index] = transition
            goals[task_index, : len(task_goals)] = task_goals
            goal_mask[task_index, : len(task_goals)] = True
            starts[task_index, : len(task_starts)] = task_starts
            start_probabilities[task_index, : len(task_starts)] = (
                task_start_probabilities
            )
            near_starts[task_index, : len(task_near_starts)] = task_near_starts
            near_probabilities[task_index, : len(task_near_starts)] = (
                task_near_probabilities
            )
            if failure_region is not None:
                failure_regions[task_index] = failure_region
            failure_probabilities[task_index] = failure_probability

            for joint_state in (*task_starts, *task_near_starts):
                for x, y in joint_state:
                    if not walkable[y, x]:
                        raise ValueError(
                            f"Spawn position {(x, y)} for {transition} is not "
                            "walkable on the selected map."
                        )

        spec = NavigationMapSpec(
            walkable=jnp.asarray(walkable),
            goal_positions=jnp.asarray(goals),
            goal_mask=jnp.asarray(goal_mask),
            start_positions=jnp.asarray(starts),
            start_probabilities=jnp.asarray(start_probabilities),
            near_goal_positions=jnp.asarray(near_starts),
            near_goal_probabilities=jnp.asarray(near_probabilities),
            failure_regions=jnp.asarray(failure_regions),
            failure_probabilities=jnp.asarray(failure_probabilities),
            transition_states=jnp.asarray(transitions),
            coordinate_scale=jnp.asarray(env._coordinate_scale),
            n_agents_delay=jnp.asarray(env.n_agents_delay, dtype=jnp.int32),
            delay_probability=jnp.asarray(env.agent_delay_prob, dtype=jnp.float32),
            chosen_move_probability=jnp.asarray(
                chosen_move_probability,
                dtype=jnp.float32,
            ),
            episode_limit=jnp.asarray(episode_limit, dtype=jnp.int32),
        )
    finally:
        env.close()

    mdp_config = navigation_config.get("mdp", navigation_config)
    return TargetNavigationMap(
        spec=spec,
        transition_to_index=transition_to_index,
        config_path=config_path,
        map_name=map_name,
        initial_state=int(mdp_config.get("initial_state", 0)),
    )


def _reset_impl(
    key: jax.Array,
    task_index: jax.Array,
    near_goal_start: jax.Array,
    route_hazard_checked: jax.Array,
    spec: NavigationMapSpec,
) -> NavigationState:
    n_agents = spec.start_positions.shape[-2]
    next_key, position_key, candidate_key, delay_key = jax.random.split(key, 4)
    positions_by_task = jnp.where(
        near_goal_start,
        spec.near_goal_positions[task_index],
        spec.start_positions[task_index],
    )
    probabilities = jnp.where(
        near_goal_start,
        spec.near_goal_probabilities[task_index],
        spec.start_probabilities[task_index],
    )
    start_index = jax.random.choice(
        position_key,
        positions_by_task.shape[0],
        p=probabilities,
    )
    positions = positions_by_task[start_index]

    permutation = jax.random.permutation(candidate_key, n_agents)
    delay_candidates = (
        jnp.zeros((n_agents,), dtype=jnp.bool_)
        .at[permutation]
        .set(jnp.arange(n_agents) < spec.n_agents_delay)
    )
    delayed_agents = delay_candidates & (
        jax.random.uniform(delay_key, (n_agents,)) < spec.delay_probability
    )
    return NavigationState(
        positions=positions,
        task_index=jnp.asarray(task_index, dtype=jnp.int32),
        timestep=jnp.asarray(0, dtype=jnp.int32),
        first_goal_hit=jnp.full((n_agents,), -1, dtype=jnp.int32),
        delay_candidates=delay_candidates,
        delayed_agents=delayed_agents,
        route_hazard_checked=jnp.asarray(route_hazard_checked, dtype=jnp.bool_),
        last_navigation_failure=jnp.asarray(False),
        episode_delay_steps=jnp.asarray(0, dtype=jnp.int32),
        near_goal_start=jnp.asarray(near_goal_start, dtype=jnp.bool_),
        terminated=jnp.asarray(False),
        key=next_key,
    )


_reset_jit = jax.jit(_reset_impl)
_batch_reset_jit = jax.jit(jax.vmap(_reset_impl, in_axes=(0, 0, 0, 0, None)))
_batch_reset_per_spec_jit = jax.jit(jax.vmap(_reset_impl, in_axes=(0, 0, 0, 0, 0)))


def reset(
    key: jax.Array,
    task_index: int | jax.Array,
    near_goal_start: bool | jax.Array,
    spec: NavigationMapSpec,
    *,
    route_hazard_checked: bool | jax.Array = False,
) -> NavigationState:
    return _reset_jit(
        key,
        jnp.asarray(task_index, dtype=jnp.int32),
        jnp.asarray(near_goal_start, dtype=jnp.bool_),
        jnp.asarray(route_hazard_checked, dtype=jnp.bool_),
        spec,
    )


def batch_reset(
    keys: jax.Array,
    task_indices: jax.Array,
    near_goal_starts: jax.Array,
    spec: NavigationMapSpec,
    *,
    route_hazard_checked: jax.Array | None = None,
) -> NavigationState:
    task_indices = jnp.asarray(task_indices, dtype=jnp.int32)
    near_goal_starts = jnp.asarray(near_goal_starts, dtype=jnp.bool_)
    if route_hazard_checked is None:
        route_hazard_checked = jnp.zeros_like(task_indices, dtype=jnp.bool_)
    return _batch_reset_jit(
        keys,
        task_indices,
        near_goal_starts,
        jnp.asarray(route_hazard_checked, dtype=jnp.bool_),
        spec,
    )


def batch_reset_per_spec(
    keys: jax.Array,
    task_indices: jax.Array,
    near_goal_starts: jax.Array,
    specs: NavigationMapSpec,
    *,
    route_hazard_checked: jax.Array | None = None,
) -> NavigationState:
    """Reset a batch where each episode may have its own sampling distribution."""
    task_indices = jnp.asarray(task_indices, dtype=jnp.int32)
    near_goal_starts = jnp.asarray(near_goal_starts, dtype=jnp.bool_)
    if route_hazard_checked is None:
        route_hazard_checked = jnp.zeros_like(task_indices, dtype=jnp.bool_)
    return _batch_reset_per_spec_jit(
        keys,
        task_indices,
        near_goal_starts,
        jnp.asarray(route_hazard_checked, dtype=jnp.bool_),
        specs,
    )


def _sample_context(
    key: jax.Array,
    task_probabilities: jax.Array,
    near_goal_probability: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    next_key, task_key, near_goal_key = jax.random.split(key, 3)
    task_index = jax.random.choice(
        task_key,
        task_probabilities.shape[0],
        p=task_probabilities,
    )
    near_goal_start = jax.random.bernoulli(
        near_goal_key,
        near_goal_probability,
    )
    return next_key, task_index, near_goal_start


_sample_batch_contexts_jit = jax.jit(jax.vmap(_sample_context, in_axes=(0, None, None)))


def sample_batch_contexts(
    keys: jax.Array,
    task_probabilities: jax.Array,
    near_goal_probability: float | jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Sample each episode's task and near-goal start independently."""
    return _sample_batch_contexts_jit(
        keys,
        jnp.asarray(task_probabilities, dtype=jnp.float32),
        jnp.asarray(near_goal_probability, dtype=jnp.float32),
    )


@jax.jit
def observe(state: NavigationState, spec: NavigationMapSpec) -> jax.Array:
    n_agents = state.positions.shape[0]
    goals = (
        spec.goal_positions[state.task_index].astype(jnp.float32)
        / spec.coordinate_scale
    )
    goal_features = goals.reshape((-1,))
    goal_features = jnp.broadcast_to(
        goal_features,
        (n_agents, goal_features.shape[0]),
    )
    positions = state.positions.astype(jnp.float32) / spec.coordinate_scale
    return jnp.concatenate(
        (
            positions,
            goal_features,
            state.delayed_agents.astype(jnp.float32)[:, None],
        ),
        axis=1,
    )


@jax.jit
def global_state(state: NavigationState, spec: NavigationMapSpec) -> jax.Array:
    n_agents = state.positions.shape[0]
    goals = (
        spec.goal_positions[state.task_index].astype(jnp.float32)
        / spec.coordinate_scale
    ).reshape((-1,))
    agent_features = (
        state.positions.astype(jnp.float32) / spec.coordinate_scale
    ).reshape((-1,))
    repeated_goals = jnp.tile(goals, n_agents)
    return jnp.concatenate(
        (
            agent_features,
            repeated_goals,
            state.delayed_agents.astype(jnp.float32),
            state.route_hazard_checked.astype(jnp.float32)[None],
        )
    )


@jax.jit
def available_actions(state: NavigationState, spec: NavigationMapSpec) -> jax.Array:
    goals = spec.goal_positions[state.task_index]
    matches = jnp.all(
        state.positions[:, None, :] == goals[None, :, :],
        axis=-1,
    )
    at_goal = jnp.any(
        matches & spec.goal_mask[state.task_index][None, :],
        axis=1,
    )
    unavailable = at_goal | state.delayed_agents
    return jnp.where(
        unavailable[:, None],
        jnp.arange(NUM_ACTIONS)[None, :] == 0,
        True,
    ).astype(jnp.int32)


batch_observe = jax.jit(jax.vmap(observe, in_axes=(0, None)))
batch_global_state = jax.jit(jax.vmap(global_state, in_axes=(0, None)))
batch_available_actions = jax.jit(jax.vmap(available_actions, in_axes=(0, None)))


def _views_impl(
    state: NavigationState,
    spec: NavigationMapSpec,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    return (
        global_state(state, spec),
        observe(state, spec),
        available_actions(state, spec),
    )


batch_views = jax.jit(jax.vmap(_views_impl, in_axes=(0, None)))


def _in_goal_set(
    positions: jax.Array,
    task_index: jax.Array,
    spec: NavigationMapSpec,
) -> jax.Array:
    matches = jnp.all(
        positions[:, None, :] == spec.goal_positions[task_index][None, :, :],
        axis=-1,
    )
    return jnp.any(matches & spec.goal_mask[task_index][None, :], axis=1)


def _step_impl(
    state: NavigationState,
    actions: jax.Array,
    spec: NavigationMapSpec,
) -> NavigationStepResult:
    n_agents = state.positions.shape[0]
    split_keys = jax.random.split(state.key, n_agents + 3)
    next_key = split_keys[0]
    movement_keys = split_keys[1 : n_agents + 1]
    delay_key = split_keys[n_agents + 1]
    hazard_key = split_keys[n_agents + 2]

    actions = jnp.asarray(actions, dtype=jnp.int32)
    supports = _ACTION_SUPPORT[actions]
    chosen_probability = spec.chosen_move_probability
    slide_probability = (1.0 - chosen_probability) / 2.0
    action_probabilities = jnp.where(
        (actions == 0)[:, None],
        jnp.asarray([1.0, 0.0, 0.0], dtype=jnp.float32),
        jnp.asarray(
            [chosen_probability, slide_probability, slide_probability],
            dtype=jnp.float32,
        ),
    )

    def sample_action(
        action_key: jax.Array,
        possible_actions: jax.Array,
        probabilities: jax.Array,
    ) -> jax.Array:
        choice = jax.random.choice(
            action_key,
            possible_actions.shape[0],
            p=probabilities,
        )
        return possible_actions[choice]

    sampled_actions = jax.vmap(sample_action)(
        movement_keys,
        supports,
        action_probabilities,
    )
    proposed_positions = state.positions + _ACTION_DELTAS[sampled_actions]
    width = spec.walkable.shape[1]
    height = spec.walkable.shape[0]
    x = proposed_positions[:, 0]
    y = proposed_positions[:, 1]
    in_bounds = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    safe_x = jnp.clip(x, 0, width - 1)
    safe_y = jnp.clip(y, 0, height - 1)
    traversable = in_bounds & spec.walkable[safe_y, safe_x]
    occupied = jnp.any(
        jnp.all(
            proposed_positions[:, None, :] == state.positions[None, :, :],
            axis=-1,
        ),
        axis=1,
    )
    can_move = (sampled_actions != 0) & traversable & ~occupied
    planned_positions = jnp.where(
        can_move[:, None],
        proposed_positions,
        state.positions,
    )
    same_destination = jnp.all(
        planned_positions[:, None, :] == planned_positions[None, :, :],
        axis=-1,
    )
    unique_destination = jnp.sum(same_destination, axis=1) == 1
    positions = jnp.where(
        unique_destination[:, None],
        planned_positions,
        state.positions,
    )

    in_goal_before = _in_goal_set(state.positions, state.task_index, spec)
    in_goal_after = _in_goal_set(positions, state.task_index, spec)
    episode_delay_steps = state.episode_delay_steps + jnp.any(
        state.delayed_agents & ~in_goal_before
    ).astype(jnp.int32)
    first_goal_hit = jnp.where(
        (state.first_goal_hit == -1) & in_goal_after,
        state.timestep,
        state.first_goal_hit,
    )

    failure_region = spec.failure_regions[state.task_index]
    in_failure_region = (
        (positions[:, 0] >= failure_region[0])
        & (positions[:, 0] <= failure_region[1])
        & (positions[:, 1] >= failure_region[2])
        & (positions[:, 1] <= failure_region[3])
    )
    route_hazard_triggered = ~state.route_hazard_checked & jnp.any(in_failure_region)
    navigation_failure = route_hazard_triggered & (
        jax.random.uniform(hazard_key) < spec.failure_probabilities[state.task_index]
    )
    route_hazard_checked = state.route_hazard_checked | route_hazard_triggered

    task_completed = jnp.all(first_goal_hit == state.timestep) & ~navigation_failure
    terminated = navigation_failure | task_completed | jnp.all(in_goal_after)
    arrival_count = jnp.sum(first_goal_hit == state.timestep)
    reward = jnp.square(arrival_count.astype(jnp.float32)) / float(n_agents**2)
    delayed_agents = state.delay_candidates & (
        jax.random.uniform(delay_key, (n_agents,)) < spec.delay_probability
    )
    timestep = state.timestep + 1

    next_state = NavigationState(
        positions=positions,
        task_index=state.task_index,
        timestep=timestep,
        first_goal_hit=first_goal_hit,
        delay_candidates=state.delay_candidates,
        delayed_agents=delayed_agents,
        route_hazard_checked=route_hazard_checked,
        last_navigation_failure=navigation_failure,
        episode_delay_steps=episode_delay_steps,
        near_goal_start=state.near_goal_start,
        terminated=terminated,
        key=next_key,
    )

    hit_valid = first_goal_hit >= 0
    hit_differences = jnp.abs(first_goal_hit[:, None] - first_goal_hit[None, :])
    hit_pairs = (
        hit_valid[:, None]
        & hit_valid[None, :]
        & jnp.triu(jnp.ones((n_agents, n_agents), dtype=jnp.bool_), k=1)
    )
    sum_goal_hit_time_difference = jnp.sum(jnp.where(hit_pairs, hit_differences, 0))
    near_goal_task_completed = state.near_goal_start & task_completed
    full_start_task_completed = ~state.near_goal_start & task_completed
    info = NavigationStepInfo(
        sum_goal_hit_time_difference=sum_goal_hit_time_difference,
        task_completed=task_completed,
        near_goal_start=state.near_goal_start.astype(jnp.int32),
        near_goal_task_completed=near_goal_task_completed.astype(jnp.int32),
        full_start_task_completed=full_start_task_completed.astype(jnp.int32),
        episode_delay_steps=episode_delay_steps,
        episode_had_delay=(episode_delay_steps > 0).astype(jnp.int32),
        navigation_task_state=spec.transition_states[state.task_index, 1],
        final_state=positions,
        route_hazard_triggered=route_hazard_triggered,
        route_hazard_checked=route_hazard_checked,
        navigation_failure=navigation_failure,
    )
    truncated = timestep >= spec.episode_limit
    return NavigationStepResult(
        state=next_state,
        observation=observe(next_state, spec),
        reward=reward,
        terminated=terminated,
        truncated=truncated,
        info=info,
    )


step = jax.jit(_step_impl)
batch_step = jax.jit(jax.vmap(_step_impl, in_axes=(0, 0, None)))


def _batch_step_masked_impl(
    states: NavigationState,
    actions: jax.Array,
    active: jax.Array,
    spec: NavigationMapSpec,
) -> NavigationStepResult:
    result = jax.vmap(_step_impl, in_axes=(0, 0, None))(states, actions, spec)

    def keep_active(new, old):
        mask = active.reshape((active.shape[0],) + (1,) * (new.ndim - 1))
        return jnp.where(mask, new, old)

    return result._replace(
        state=jax.tree_util.tree_map(keep_active, result.state, states)
    )


batch_step_masked = jax.jit(_batch_step_masked_impl)


def checked_step(
    state: NavigationState,
    actions: np.ndarray | list[int] | tuple[int, ...],
    spec: NavigationMapSpec,
) -> NavigationStepResult:
    action_array = np.asarray(actions)
    n_agents = spec.start_positions.shape[-2]
    if action_array.shape != (n_agents,):
        raise ValueError(f"actions must have shape ({n_agents},).")
    if not np.issubdtype(action_array.dtype, np.integer):
        raise TypeError("actions must contain integer action IDs.")
    if np.any(action_array < 0) or np.any(action_array >= NUM_ACTIONS):
        raise ValueError(f"action IDs must be in [0, {NUM_ACTIONS}).")
    return step(state, jnp.asarray(action_array, dtype=jnp.int32), spec)
