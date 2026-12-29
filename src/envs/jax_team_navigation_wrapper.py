from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import yaml
from gym_multigrid.envs.team_navigation import TeamNavigationEnv
from gymnasium import spaces

from src.envs.basic_gymnasium_wrappers import BasicGymnasiumWrapper
from src.envs.jax_team_navigation import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_MAP_NAME,
    NUM_ACTIONS,
    NUM_AGENTS,
    NavigationMapSpec,
    NavigationState,
    checked_step,
    make_target_map,
    observe,
)
from src.envs.jax_team_navigation import (
    reset as reset_navigation,
)


class JaxTeamNavigationEnv(gym.Env):
    def __init__(
        self,
        *,
        config_path: str | Path = DEFAULT_CONFIG_PATH,
        map_name: str = DEFAULT_MAP_NAME,
        n_agents: int = NUM_AGENTS,
        n_agents_delay: int = 1,
        team_delay_prob: float | None = None,
        agent_delay_prob: float | None = None,
        chosen_move_prob: float = 1.0,
        goal_type: str = "simultaneous_arrival",
        reward_config: dict[str, Any] | None = None,
        episode_limit: int = 30,
        max_episode_steps: int | None = None,
        state_type: str = "simple_navigation_features",
        obs_type: str = "simple_navigation_features",
        width: int | None = None,
        height: int | None = None,
        navigation_tasks: list[dict[str, Any]] | None = None,
        **env_args: Any,
    ) -> None:
        super().__init__()
        self.metadata = {"render_modes": ["rgb_array"], "render_fps": 10}
        if env_args:
            unexpected = ", ".join(sorted(env_args))
            raise TypeError(f"Unexpected JAX team-navigation arguments: {unexpected}")
        if goal_type != "simultaneous_arrival":
            raise NotImplementedError(
                "The JAX map backend supports simultaneous_arrival goals only."
            )
        if (
            state_type != "simple_navigation_features"
            or obs_type != "simple_navigation_features"
        ):
            raise NotImplementedError(
                "The JAX map backend supports simple_navigation_features only."
            )
        if team_delay_prob is not None and agent_delay_prob is not None:
            raise ValueError(
                "Pass either team_delay_prob or agent_delay_prob, not both."
            )
        reward_type = (reward_config or {}).get("simultaneous_goal_reward_type")
        if reward_type != "per_step_arrival_group_size":
            raise NotImplementedError(
                "The JAX map backend requires "
                "reward_config.simultaneous_goal_reward_type="
                "'per_step_arrival_group_size'."
            )
        if max_episode_steps is not None:
            episode_limit = max_episode_steps

        if team_delay_prob is None:
            agent_probability = 0.0 if agent_delay_prob is None else agent_delay_prob
            team_delay_prob = (
                1.0 - (1.0 - agent_probability) ** min(n_agents_delay, n_agents)
                if n_agents_delay > 0
                else 0.0
            )

        self.map_data = make_target_map(
            config_path,
            map_name=map_name,
            n_agents_delay=n_agents_delay,
            team_delay_probability=team_delay_prob,
            chosen_move_probability=chosen_move_prob,
            episode_limit=episode_limit,
        )
        self._spec = self.map_data.spec
        self.num_agents = int(self._spec.start_positions.shape[-2])
        if n_agents != self.num_agents:
            raise ValueError(
                f"n_agents={n_agents} does not match the map's "
                f"{self.num_agents} agents."
            )
        self._episode_limit = episode_limit
        self._n_agents_delay = n_agents_delay
        self._team_delay_prob = team_delay_prob
        self._chosen_move_prob = chosen_move_prob
        self._navigation_config_path = self.map_data.config_path
        with self._navigation_config_path.open() as config_file:
            self._navigation_config = yaml.safe_load(config_file) or {}
        if (
            navigation_tasks is not None
            and navigation_tasks != self._navigation_config.get("tasks", [])
        ):
            raise ValueError(
                "navigation_tasks must match the configured JAX map tasks."
            )

        goal_count = self._spec.goal_positions.shape[1]
        self.action_space = spaces.Tuple(
            tuple(spaces.Discrete(NUM_ACTIONS) for _ in range(self.num_agents))
        )
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.num_agents, 3 + 2 * goal_count),
            dtype=np.float32,
        )
        state_size = (
            self.num_agents * 2 + self.num_agents * 2 * goal_count + self.num_agents + 1
        )
        self._state_size = state_size
        self._obs_size = 3 + 2 * goal_count
        self.state_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(state_size,),
            dtype=np.float32,
        )
        self.render_mode = "rgb_array"

        self._state: NavigationState | None = None
        self._state_vector: np.ndarray | None = None
        self._observation: np.ndarray | None = None
        self._active_transition: tuple[int, int] | None = None
        self._renderer: TeamNavigationEnv | None = None
        self._pre_step_actions = np.full(self.num_agents, None)
        self._t = 0
        self.t_render = 0

    @property
    def episode_limit(self) -> int:
        return self._episode_limit

    @property
    def state(self) -> np.ndarray:
        state = self._require_state()
        if self._state_vector is None:
            self._refresh_views(state)
        if self._state_vector is None:
            raise RuntimeError("The JAX state view is not available.")
        return self._state_vector.copy()

    @property
    def obs(self) -> np.ndarray:
        state = self._require_state()
        if self._observation is None:
            self._refresh_views(state)
        if self._observation is None:
            raise RuntimeError("The JAX observation view is not available.")
        return self._observation.copy()

    @property
    def avail_actions(self) -> list[list[int]]:
        state = self._require_state()
        positions = np.asarray(state.positions)
        task_index = int(np.asarray(state.task_index))
        goals = np.asarray(self._spec.goal_positions[task_index])
        goal_mask = np.asarray(self._spec.goal_mask[task_index])
        at_goal = np.any(
            np.all(positions[:, None, :] == goals[None, :, :], axis=-1)
            & goal_mask[None, :],
            axis=1,
        )
        unavailable = at_goal | np.asarray(state.delayed_agents)
        return [
            [
                int(action == 0) if unavailable[agent] else 1
                for action in range(NUM_ACTIONS)
            ]
            for agent in range(self.num_agents)
        ]

    def get_env_info(self) -> dict[str, Any]:
        return {
            "n_agents": self.num_agents,
            "n_actions": NUM_ACTIONS,
            "state_shape": self._state_size,
            "obs_shape": self._obs_size,
            "episode_limit": self._episode_limit,
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        reset_options = {} if options is None else options
        transition = self._transition_for_options(reset_options)
        task_index = self.map_data.index_for(transition)
        near_goal_start = reset_options.get("near_goal_start", False)
        route_hazard_checked = reset_options.get("project_route_hazard_checked", False)
        if not isinstance(near_goal_start, (bool, np.bool_)):
            raise TypeError("near_goal_start must be a boolean.")
        if not isinstance(route_hazard_checked, (bool, np.bool_)):
            raise TypeError("project_route_hazard_checked must be a boolean.")

        sampling_spec = self._spec_with_distribution(
            self._spec,
            task_index,
            reset_options.get("navigation_init_state_dist"),
        )
        key_seed = int(
            self.np_random.integers(0, np.iinfo(np.uint32).max, dtype=np.uint32)
        )
        self._state = reset_navigation(
            jax.random.PRNGKey(key_seed),
            task_index,
            bool(near_goal_start),
            sampling_spec,
            route_hazard_checked=bool(route_hazard_checked),
        )
        self._active_transition = transition
        self._refresh_views(self._state)
        self._pre_step_actions = np.full(self.num_agents, None)
        self._t = 0
        self.t_render = 0
        self._sync_renderer_after_reset(seed)
        return self.obs, self._info()

    def step(
        self, action: np.ndarray | list[int] | tuple[int, ...]
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        state = self._require_state()
        result = checked_step(state, action, self._spec)
        self._state = result.state
        self._refresh_views(result.state, result.observation)
        observation = self.obs
        self._pre_step_actions = np.asarray(action, dtype=np.int64)
        self._t = int(np.asarray(result.state.timestep))
        self._sync_renderer()
        info = {
            "sum_goal_hit_time_difference": int(
                np.asarray(result.info.sum_goal_hit_time_difference)
            ),
            "task_completed": bool(np.asarray(result.info.task_completed)),
            "near_goal_start": int(np.asarray(result.info.near_goal_start)),
            "near_goal_task_completed": int(
                np.asarray(result.info.near_goal_task_completed)
            ),
            "full_start_task_completed": int(
                np.asarray(result.info.full_start_task_completed)
            ),
            "episode_delay_steps": int(np.asarray(result.info.episode_delay_steps)),
            "episode_had_delay": int(np.asarray(result.info.episode_had_delay)),
            "navigation_task_state": int(np.asarray(result.info.navigation_task_state)),
            "final_state": tuple(
                tuple(int(coordinate) for coordinate in position)
                for position in np.asarray(result.info.final_state)
            ),
            "route_hazard_triggered": bool(
                np.asarray(result.info.route_hazard_triggered)
            ),
            "route_hazard_checked": bool(np.asarray(result.info.route_hazard_checked)),
            "navigation_failure": bool(np.asarray(result.info.navigation_failure)),
        }
        return (
            observation,
            float(np.asarray(result.reward)),
            bool(np.asarray(result.terminated)),
            bool(np.asarray(result.truncated)),
            info,
        )

    def activate_navigation_task(
        self,
        from_state: int,
        to_state: int,
        init_state_dist: dict[str, Any] | None = None,
        near_goal_start: bool | None = None,
    ) -> None:
        state = self._require_state()
        transition = (int(from_state), int(to_state))
        task_index = self.map_data.index_for(transition)
        if near_goal_start is None:
            near_goal_start = bool(np.asarray(state.near_goal_start))
        elif not isinstance(near_goal_start, (bool, np.bool_)):
            raise TypeError("near_goal_start must be a boolean.")

        sampling_spec = self._spec_with_distribution(
            self._spec,
            task_index,
            init_state_dist,
        )
        next_state = reset_navigation(
            state.key,
            task_index,
            near_goal_start,
            sampling_spec,
            route_hazard_checked=state.route_hazard_checked,
        )._replace(
            timestep=state.timestep,
            delay_candidates=state.delay_candidates,
            delayed_agents=state.delayed_agents,
            episode_delay_steps=state.episode_delay_steps,
        )
        self._state = next_state
        self._active_transition = transition
        self._refresh_views(next_state)
        self._pre_step_actions = np.full(self.num_agents, None)
        self._close_renderer()

    def render(self) -> np.ndarray:
        self._require_state()
        if self._renderer is None:
            self._create_renderer()
        self._sync_renderer()
        renderer = self._renderer
        if renderer is None:
            raise RuntimeError("The JAX renderer could not be initialized.")
        frame = renderer.render()
        if not isinstance(frame, np.ndarray):
            raise TypeError("The JAX renderer must return an image array.")
        return frame

    def set_render_state(
        self,
        state: NavigationState,
        transition: tuple[int, int],
        actions: np.ndarray | None = None,
    ) -> None:
        """Synchronize a vectorized JAX state into the single-environment renderer."""
        self.map_data.index_for(transition)
        if self._active_transition != transition:
            self._close_renderer()
        self._state = state
        self._active_transition = transition
        self._pre_step_actions = (
            np.full(self.num_agents, None) if actions is None else np.asarray(actions)
        )
        self._t = int(np.asarray(state.timestep))
        self.t_render = self._t
        self._refresh_views(state)
        if self._renderer is None:
            self._create_renderer()
        else:
            self._sync_renderer()

    def close(self) -> None:
        self._close_renderer()

    def _transition_for_options(self, options: dict[str, Any]) -> tuple[int, int]:
        raw_transition = options.get(
            "navigation_task_transition",
            options.get("hl_task"),
        )
        transitions = tuple(self.map_data.transition_to_index)
        if raw_transition is not None:
            try:
                transition = (int(raw_transition[0]), int(raw_transition[1]))
            except (IndexError, TypeError, ValueError) as error:
                raise ValueError(
                    "navigation_task_transition must contain two state IDs."
                ) from error
            self.map_data.index_for(transition)
            return transition

        start_state = int(
            options.get(
                "navigation_task_state",
                options.get("hl_start_state", self.map_data.initial_state),
            )
        )
        for transition in transitions:
            if transition[0] == start_state:
                return transition
        raise ValueError(
            f"No navigation task is configured for start state {start_state}."
        )

    def _spec_with_distribution(
        self,
        spec: NavigationMapSpec,
        task_index: int,
        distribution: dict[str, Any] | None,
    ) -> NavigationMapSpec:
        if distribution is None:
            return spec
        try:
            raw_states = np.asarray(distribution["states"])
            probabilities = np.asarray(distribution["probs"], dtype=np.float64)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                "navigation_init_state_dist must define states and probs."
            ) from error

        if (
            raw_states.ndim != 3
            or raw_states.shape[0] == 0
            or raw_states.shape[1:] != (self.num_agents, 2)
            or probabilities.shape != (raw_states.shape[0],)
        ):
            raise ValueError(
                "navigation_init_state_dist must contain matching non-empty "
                f"states with shape (N, {self.num_agents}, 2) and probabilities."
            )
        try:
            positions = raw_states.astype(np.int32)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("Initial-state positions must be integers.") from error
        if not np.array_equal(raw_states, positions):
            raise ValueError("Initial-state positions must be integers.")
        if (
            not np.all(np.isfinite(probabilities))
            or np.any(probabilities < 0)
            or not np.isclose(probabilities.sum(), 1.0)
        ):
            raise ValueError(
                "Initial-state probabilities must be finite, non-negative, "
                "and sum to 1."
            )
        capacity = spec.start_positions.shape[1]
        if len(positions) > capacity:
            raise ValueError(
                f"Initial-state distribution has {len(positions)} states, "
                f"exceeding the JAX backend capacity of {capacity}."
            )
        walkable = np.asarray(spec.walkable)
        height, width = walkable.shape
        x, y = positions[:, :, 0], positions[:, :, 1]
        in_bounds = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        if not np.all(in_bounds):
            raise ValueError("Initial-state positions must be within the map.")
        if not np.all(walkable[y, x]):
            raise ValueError("Initial-state positions must be walkable.")

        padded_positions = np.zeros(
            (capacity, self.num_agents, 2),
            dtype=np.int32,
        )
        padded_probabilities = np.zeros((capacity,), dtype=np.float32)
        padded_positions[: len(positions)] = positions
        padded_probabilities[: len(probabilities)] = probabilities
        positions_array = jnp.asarray(padded_positions)
        probabilities_array = jnp.asarray(padded_probabilities)
        return spec._replace(
            start_positions=spec.start_positions.at[task_index].set(positions_array),
            start_probabilities=spec.start_probabilities.at[task_index].set(
                probabilities_array
            ),
            near_goal_positions=spec.near_goal_positions.at[task_index].set(
                positions_array
            ),
            near_goal_probabilities=spec.near_goal_probabilities.at[task_index].set(
                probabilities_array
            ),
        )

    def _require_state(self) -> NavigationState:
        if self._state is None:
            raise RuntimeError("Call reset before accessing the JAX environment.")
        return self._state

    def _refresh_views(
        self,
        state: NavigationState,
        observation: jax.Array | np.ndarray | None = None,
    ) -> None:
        if observation is None:
            observation = observe(state, self._spec)
        self._observation = np.asarray(observation, dtype=np.float32).copy()

        task_index = int(np.asarray(state.task_index))
        scale = np.asarray(self._spec.coordinate_scale, dtype=np.float32)
        positions = np.asarray(state.positions, dtype=np.float32) / scale
        goals = (
            np.asarray(self._spec.goal_positions[task_index], dtype=np.float32) / scale
        ).reshape(-1)
        self._state_vector = np.concatenate(
            (
                positions.reshape(-1),
                np.tile(goals, self.num_agents),
                np.asarray(state.delayed_agents, dtype=np.float32),
                np.asarray(
                    state.route_hazard_checked,
                    dtype=np.float32,
                ).reshape(1),
            )
        )

    def _info(self) -> dict[str, Any]:
        state = self._require_state()
        first_goal_hit = np.asarray(state.first_goal_hit)
        valid_hits = first_goal_hit[first_goal_hit >= 0]
        sum_goal_hit_time_difference = sum(
            abs(int(valid_hits[i]) - int(valid_hits[j]))
            for i in range(len(valid_hits))
            for j in range(i + 1, len(valid_hits))
        )
        transition = self._active_transition
        if transition is None:
            raise RuntimeError("The JAX environment has no active transition.")
        return {
            "sum_goal_hit_time_difference": sum_goal_hit_time_difference,
            "task_completed": False,
            "near_goal_start": int(np.asarray(state.near_goal_start)),
            "near_goal_task_completed": 0,
            "full_start_task_completed": 0,
            "episode_delay_steps": int(np.asarray(state.episode_delay_steps)),
            "episode_had_delay": int(np.asarray(state.episode_delay_steps) > 0),
            "navigation_task_state": transition[1],
            "final_state": tuple(
                tuple(int(coordinate) for coordinate in position)
                for position in np.asarray(state.positions)
            ),
            "route_hazard_triggered": False,
            "route_hazard_checked": bool(np.asarray(state.route_hazard_checked)),
            "navigation_failure": False,
        }

    def _sync_renderer_after_reset(self, seed: int | None) -> None:
        if self._renderer is None:
            return
        state = self._require_state()
        transition = self._active_transition
        if transition is None:
            raise RuntimeError("The JAX environment has no active transition.")
        options = {
            "navigation_task_transition": transition,
            "navigation_init_state_dist": {
                "states": [np.asarray(state.positions).tolist()],
                "probs": [1.0],
            },
            "near_goal_start": bool(np.asarray(state.near_goal_start)),
            "project_route_hazard_checked": bool(
                np.asarray(state.route_hazard_checked)
            ),
        }
        self._renderer.reset(seed=seed, options=options)
        self._sync_renderer()

    def _create_renderer(self) -> None:
        self._renderer = TeamNavigationEnv(
            map_name=self.map_data.map_name,
            width=None,
            height=None,
            n_agents=self.num_agents,
            goal_type="simultaneous_arrival",
            chosen_move_prob=self._chosen_move_prob,
            n_agents_delay=self._n_agents_delay,
            team_delay_prob=self._team_delay_prob,
            episode_limit=self._episode_limit,
            navigation_tasks=self._navigation_config.get("tasks", []),
        )
        self._renderer.reward_config.simultaneous_goal_reward_type = (
            "per_step_arrival_group_size"
        )
        self._renderer.render_mode = "rgb_array"
        state = self._require_state()
        transition = self._active_transition
        if transition is None:
            raise RuntimeError("The JAX environment has no active transition.")
        self._renderer.reset(
            seed=0,
            options={
                "navigation_task_transition": transition,
                "navigation_init_state_dist": {
                    "states": [np.asarray(state.positions).tolist()],
                    "probs": [1.0],
                },
                "near_goal_start": bool(np.asarray(state.near_goal_start)),
                "project_route_hazard_checked": bool(
                    np.asarray(state.route_hazard_checked)
                ),
            },
        )
        self._sync_renderer()

    def _sync_renderer(self) -> None:
        if self._renderer is None or self._state is None:
            return
        state = self._state
        positions = np.asarray(state.positions)
        first_goal_hit = np.asarray(state.first_goal_hit)
        for agent in self._renderer.agents:
            if agent.pos is not None:
                self._renderer.grid.set(
                    agent.pos[0],
                    agent.pos[1],
                    self._renderer.init_grid.get(agent.pos[0], agent.pos[1]),
                )
                agent.pos = None
        for index, (agent, position) in enumerate(
            zip(self._renderer.agents, positions, strict=True)
        ):
            agent.pos = tuple(int(coordinate) for coordinate in position)
            agent.t_first_hit_goal = int(first_goal_hit[index])
            self._renderer.grid.set(agent.pos[0], agent.pos[1], agent)

        self._renderer._delayed_agents = np.asarray(state.delayed_agents).copy()
        self._renderer._delay_candidate_agents = np.asarray(
            state.delay_candidates
        ).copy()
        self._renderer._near_goal_start = bool(np.asarray(state.near_goal_start))
        self._renderer._active_navigation_failure_checked = bool(
            np.asarray(state.route_hazard_checked)
        )
        self._renderer._navigation_failure_occurred = bool(
            np.asarray(state.last_navigation_failure)
        )
        self._renderer._episode_delay_steps = int(np.asarray(state.episode_delay_steps))
        self._renderer._t = int(np.asarray(state.timestep))
        self._renderer._pre_step_actions = np.asarray(self._pre_step_actions).copy()
        self._renderer.t_render = self.t_render

    def _close_renderer(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


class JaxBasicGymnasiumWrapper(BasicGymnasiumWrapper):
    def __init__(
        self,
        env_args: dict[str, Any],
        navigation_config: dict[str, Any] | None = None,
    ) -> None:
        self._jax_config_path = Path(
            env_args.get("navigation_config") or DEFAULT_CONFIG_PATH
        )
        super().__init__(env_args=env_args, navigation_config=navigation_config)

    def _build_env(self, env_name: str, env_args: dict[str, Any]) -> gym.Env:
        if env_name != "team-nav-v0":
            raise ValueError(
                "jax_backend is available only for the team-nav-v0 environment."
            )
        return JaxTeamNavigationEnv(
            config_path=self._jax_config_path,
            **env_args,
        )
