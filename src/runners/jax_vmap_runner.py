from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch as th

from src.components.episode_buffer import EpisodeBatch
from src.utils.navigation_curriculum import (
    navigation_start_curriculum_schedule,
    prepare_navigation_reset_options,
    scheduled_near_goal_probability,
)
from src.utils.policy_context import build_policy_context


class JaxVmapRunner:
    """Run batched team-navigation subtask episodes with JAX-vectorized steps."""

    _RESET_SPEC_CACHE_SIZE = 128

    def __init__(self, args, logger) -> None:
        if args.env != "team-nav-v0":
            raise ValueError("runner='jax_vmap' supports only team-nav-v0.")
        if not args.common_reward:
            raise ValueError("runner='jax_vmap' requires common_reward=True.")
        if getattr(args, "live_render", False) or getattr(args, "render", False):
            raise ValueError("runner='jax_vmap' does not support rendering.")
        if getattr(args, "manual_policy", False):
            raise ValueError("runner='jax_vmap' does not support manual_policy.")

        try:
            import jax
            import jax.numpy as jnp

            from src.envs import jax_team_navigation as navigation
            from src.envs.jax_team_navigation import DEFAULT_CONFIG_PATH
            from src.envs.jax_team_navigation_wrapper import JaxTeamNavigationEnv
        except ImportError as error:
            raise ImportError(
                "runner='jax_vmap' requires the optional JAX dependencies; "
                "install requirements-jax.txt."
            ) from error

        self.args = args
        self.logger = logger
        self.batch_size = args.batch_size_run
        if self.batch_size < 1:
            raise ValueError("batch_size_run must be at least one.")
        self._jax = jax
        self._jnp = jnp
        self._navigation = navigation

        env_args = deepcopy(args.env_args)
        # The unified hierarchy selects each low-level task through reset options.
        env_args.pop("hierarchical", None)
        if env_args.pop("hl_env_args", None):
            raise ValueError("runner='jax_vmap' does not support hl_env_args.")
        terminate_on_task_completed = env_args.pop("terminate_on_task_completed", True)
        if (
            not isinstance(terminate_on_task_completed, bool)
            or not terminate_on_task_completed
        ):
            raise ValueError(
                "runner='jax_vmap' requires terminate_on_task_completed=True."
            )
        env_args.pop("msg_budget_per_agent", None)

        self._seed = int(env_args.pop("seed", 0))
        env_args.pop("key", None)
        config_path = env_args.pop("navigation_config", None) or DEFAULT_CONFIG_PATH
        env_args.pop("jax_backend", None)
        self._curriculum_env_args = {}
        if "navigation_start_curriculum" in env_args:
            self._curriculum_env_args["navigation_start_curriculum"] = env_args.pop(
                "navigation_start_curriculum"
            )

        self._env = JaxTeamNavigationEnv(config_path=config_path, **env_args)
        self._spec = self._env._spec
        self._reset_spec_cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._map_data = self._env.map_data
        self.env_info = self._env.get_env_info()
        self.episode_limit = self.env_info["episode_limit"]

        self._rng_keys = jnp.stack(
            [
                jax.random.PRNGKey(self._seed + worker_idx)
                for worker_idx in range(self.batch_size)
            ]
        )
        self._numpy_rngs = [
            np.random.default_rng(self._seed + worker_idx)
            for worker_idx in range(self.batch_size)
        ]

        self.t = 0
        self.t_env = 0
        self.train_returns: list[float] = []
        self.test_returns: list[float] = []
        self.train_stats: dict[str, float] = {}
        self.test_stats: dict[str, float] = {}
        self.log_train_stats_t = -100000
        self._closed = False
        self._fused_rollout = None
        self._recording_remaining = 0
        self._recording_folder: Path | None = None
        self._recording_t_env: int | None = None
        self._recording_prefix = "replay"
        self._recording_run_index = 0
        self._recording_env = None
        self._record_video = None
        self._record_this_run = False

    def setup(self, scheme, groups, preprocess, mac) -> None:
        self.new_batch = partial(
            EpisodeBatch,
            scheme,
            groups,
            self.batch_size,
            self.episode_limit + 1,
            preprocess=preprocess,
            device=self.args.device,
        )
        self.mac = mac
        self._fused_rollout = None
        if (
            callable(getattr(mac, "rollout_policy_step", None))
            and getattr(mac.args, "action_selector", None) == "epsilon_greedy"
        ):
            self._fused_rollout = self._build_fused_rollout(mac)

    def _build_fused_rollout(self, mac):
        navigation = self._navigation
        batch_size = self.batch_size
        n_agents = self.env_info["n_agents"]
        n_actions = self.env_info["n_actions"]

        def rollout(
            states,
            hidden_states,
            rng_key,
            batch_stats,
            policy_context,
            params,
            spec,
            epsilon,
            default_msg_budget,
            *,
            test_mode,
            record_replay,
        ):
            initial_global, initial_obs, initial_avail = navigation.batch_views(
                states, spec
            )
            previous_actions = self._jnp.zeros(
                (batch_size, n_agents, n_actions), dtype=self._jnp.float32
            )
            active = self._jnp.ones((batch_size,), dtype=self._jnp.bool_)
            input_valid = active
            initial_carry = (
                states,
                initial_obs,
                initial_avail,
                hidden_states,
                rng_key,
                batch_stats,
                previous_actions,
                active,
                input_valid,
            )

            def step(carry, _):
                (
                    current_states,
                    observations,
                    avail_actions,
                    current_hidden,
                    current_key,
                    current_batch_stats,
                    last_actions,
                    active_workers,
                    input_valid,
                ) = carry

                active_obs = self._jnp.where(
                    input_valid[:, None, None],
                    observations,
                    self._jnp.zeros_like(observations),
                )
                active_avail = self._jnp.where(
                    input_valid[:, None, None],
                    avail_actions,
                    self._jnp.ones_like(avail_actions),
                )
                active_context = self._jnp.where(
                    input_valid[:, None],
                    policy_context,
                    self._jnp.zeros_like(policy_context),
                )
                inputs = mac._build_inputs_from_arrays(
                    active_obs,
                    last_actions,
                    active_context,
                )
                (
                    next_key,
                    next_hidden,
                    next_batch_stats,
                    selected_actions,
                ) = mac.rollout_policy_step(
                    params,
                    current_batch_stats,
                    inputs,
                    current_hidden,
                    current_key,
                    active_avail,
                    epsilon,
                    active_context,
                    default_msg_budget,
                    test_mode=test_mode,
                )
                actions = self._jnp.where(
                    active_workers[:, None],
                    selected_actions,
                    self._jnp.zeros_like(selected_actions),
                ).astype(self._jnp.int32)
                result = navigation.batch_step_masked(
                    current_states,
                    actions,
                    active_workers,
                    spec,
                )
                next_active = active_workers & ~(result.terminated | result.truncated)
                next_global = navigation.batch_global_state(result.state, spec)
                next_avail = navigation.batch_available_actions(result.state, spec)
                # Keep terminal inputs for one final MAC call before zero padding.
                next_observations = self._jnp.where(
                    active_workers[:, None, None],
                    result.observation,
                    self._jnp.zeros_like(result.observation),
                )
                next_avail_for_policy = self._jnp.where(
                    active_workers[:, None, None],
                    next_avail,
                    self._jnp.zeros_like(next_avail),
                )
                next_last_actions = self._jnp.where(
                    active_workers[:, None, None],
                    self._jax.nn.one_hot(actions, n_actions, dtype=self._jnp.float32),
                    self._jnp.zeros_like(last_actions),
                )

                def mask_active(values):
                    mask = active_workers.reshape(
                        (batch_size,) + (1,) * (values.ndim - 1)
                    )
                    return self._jnp.where(mask, values, self._jnp.zeros_like(values))

                output = (
                    mask_active(next_global),
                    mask_active(result.observation),
                    mask_active(next_avail),
                    actions,
                    self._jnp.where(
                        active_workers,
                        result.reward,
                        self._jnp.zeros_like(result.reward),
                    ),
                    active_workers & result.terminated & ~result.truncated,
                    active_workers & result.truncated,
                    result.info,
                    active_workers,
                )
                if record_replay:
                    output += (result.state,)
                next_carry = (
                    result.state,
                    next_observations,
                    next_avail_for_policy,
                    next_hidden,
                    next_key,
                    next_batch_stats,
                    next_last_actions,
                    next_active,
                    active_workers,
                )
                return next_carry, output

            final_carry, output = self._jax.lax.scan(
                step,
                initial_carry,
                xs=None,
                length=self.episode_limit,
            )
            (
                final_states,
                _,
                _,
                final_hidden,
                final_key,
                final_batch_stats,
                _,
                final_active,
                _,
            ) = final_carry
            if record_replay:
                (
                    post_global,
                    post_obs,
                    post_avail,
                    step_actions,
                    step_rewards,
                    step_terminated,
                    step_truncated,
                    step_infos,
                    step_active,
                    step_states,
                ) = output
            else:
                (
                    post_global,
                    post_obs,
                    post_avail,
                    step_actions,
                    step_rewards,
                    step_terminated,
                    step_truncated,
                    step_infos,
                    step_active,
                ) = output

            def sequence_with_terminal(initial_values, step_values):
                values = self._jnp.concatenate(
                    (initial_values[None, ...], step_values),
                    axis=0,
                )
                return self._jnp.swapaxes(values, 0, 1)

            active_by_episode = self._jnp.swapaxes(step_active, 0, 1)
            filled = self._jnp.concatenate(
                (
                    self._jnp.ones((batch_size, 1), dtype=self._jnp.bool_),
                    active_by_episode,
                ),
                axis=1,
            )[..., None]
            actions_by_episode = self._jnp.swapaxes(step_actions, 0, 1)
            actions_onehot = self._jax.nn.one_hot(
                actions_by_episode,
                n_actions,
                dtype=self._jnp.float32,
            )
            actions_onehot = actions_onehot * active_by_episode[..., None, None].astype(
                self._jnp.float32
            )

            def append_transition_padding(values):
                by_episode = self._jnp.swapaxes(values, 0, 1)
                padding = self._jnp.zeros(
                    (batch_size, 1, *by_episode.shape[2:]),
                    dtype=by_episode.dtype,
                )
                return self._jnp.concatenate((by_episode, padding), axis=1)

            step_indices = self._jnp.arange(self.episode_limit)
            last_active_step = self._jnp.max(
                self._jnp.where(step_active, step_indices[:, None], -1),
                axis=0,
            )
            batch_indices = self._jnp.arange(batch_size)
            final_info = self._jax.tree_util.tree_map(
                lambda values: self._jax.vmap(
                    lambda step_idx, batch_idx: values[step_idx, batch_idx]
                )(last_active_step, batch_indices),
                step_infos,
            )
            final_truncated = self._jax.vmap(
                lambda step_idx, batch_idx: step_truncated[step_idx, batch_idx]
            )(last_active_step, batch_indices)

            rollout_result = {
                "final_states": final_states,
                "final_hidden": final_hidden,
                "final_key": final_key,
                "final_batch_stats": final_batch_stats,
                "states": sequence_with_terminal(initial_global, post_global),
                "obs": sequence_with_terminal(initial_obs, post_obs),
                "avail_actions": sequence_with_terminal(initial_avail, post_avail),
                "actions": append_transition_padding(step_actions)[..., None],
                "actions_onehot": self._jnp.concatenate(
                    (
                        actions_onehot,
                        self._jnp.zeros(
                            (batch_size, 1, n_agents, n_actions),
                            dtype=self._jnp.float32,
                        ),
                    ),
                    axis=1,
                ),
                "reward": append_transition_padding(step_rewards)[..., None],
                "terminated": append_transition_padding(step_terminated)[..., None],
                "filled": filled,
                "final_info": final_info,
                "final_truncated": final_truncated,
                "episode_lengths": active_by_episode.sum(axis=1),
                "episode_returns": self._jnp.swapaxes(step_rewards, 0, 1).sum(axis=1),
                "all_terminated": self._jnp.all(~final_active),
            }
            if record_replay:
                rollout_result["replay_states"] = step_states
            return rollout_result

        return self._jax.jit(
            rollout,
            static_argnames=("test_mode", "default_msg_budget", "record_replay"),
        )

    def get_env_info(self) -> dict[str, Any]:
        return self.env_info

    def close_env(self) -> None:
        if not self._closed:
            self._closed = True
            self._env.close()
            if self._record_video is not None:
                if self._record_video.recording:
                    self._record_video.stop_recording(save=False)
                self._record_video.close()
                self._record_video = None
                self._recording_env = None

    def set_env_attr(self, name: str, value: Any) -> None:
        if name == "terminate_on_task_completed" and isinstance(value, bool):
            # Flat JAX episodes always end when their selected task completes.
            return
        raise NotImplementedError(
            f"runner='jax_vmap' does not support setting environment attribute "
            f"{name!r}."
        )

    def get_env_rng_states(self) -> dict[str, Any]:
        return {
            "jax_keys": np.asarray(self._rng_keys).copy(),
            "numpy_rng_states": [
                deepcopy(rng.bit_generator.state) for rng in self._numpy_rngs
            ],
        }

    def set_env_rng_states(self, states: dict[str, Any]) -> None:
        jax_keys = np.asarray(states["jax_keys"])
        if jax_keys.shape != tuple(self._rng_keys.shape):
            raise ValueError(
                f"Expected JAX RNG keys with shape {self._rng_keys.shape}, "
                f"got {jax_keys.shape}."
            )
        numpy_states = states["numpy_rng_states"]
        if len(numpy_states) != len(self._numpy_rngs):
            raise ValueError(
                "The number of NumPy RNG states must match batch_size_run."
            )

        self._rng_keys = self._jnp.asarray(jax_keys, dtype=self._rng_keys.dtype)
        for rng, rng_state in zip(self._numpy_rngs, numpy_states, strict=True):
            rng.bit_generator.state = deepcopy(rng_state)

    def start_recording(
        self,
        n_test_replays_save: int,
        video_prefix: str = "replay",
        t_env: int | None = None,
    ) -> None:
        if n_test_replays_save <= 0:
            return
        if self._record_video is not None:
            raise RuntimeError("A JAX replay recording session is already active.")
        if self.logger is None or not getattr(self.logger, "dir", None):
            raise RuntimeError(
                "JAX replay recording requires a logger output directory."
            )

        from src.envs.jax_team_navigation_wrapper import JaxTeamNavigationEnv
        from src.utils.record_video import RecordVideoExtended

        safe_prefix = "".join(
            character if character.isalnum() or character in ("-", "_") else "_"
            for character in video_prefix
        )
        self._recording_t_env = self.t_env if t_env is None else int(t_env)
        self._recording_folder = (
            Path(self.logger.dir)
            / "replays"
            / f"t_{self._recording_t_env}"
            / safe_prefix
        )
        self._recording_folder.mkdir(parents=True, exist_ok=True)
        self._recording_prefix = safe_prefix
        self._recording_run_index = 0
        self._recording_remaining = int(n_test_replays_save)
        self._recording_env = JaxTeamNavigationEnv(
            config_path=self._env._navigation_config_path,
            map_name=self._env.map_data.map_name,
            n_agents=self.env_info["n_agents"],
            n_agents_delay=self._env._n_agents_delay,
            team_delay_prob=self._env._team_delay_prob,
            chosen_move_prob=self._env._chosen_move_prob,
            goal_type="simultaneous_arrival",
            reward_config={
                "simultaneous_goal_reward_type": "per_step_arrival_group_size"
            },
            episode_limit=self.episode_limit,
        )
        self._record_video = RecordVideoExtended(
            self._recording_env,
            video_folder=str(self._recording_folder),
            episode_trigger=lambda _: False,
            name_prefix=safe_prefix,
            disable_logger=True,
        )
        log_info = getattr(self.logger, "info", None)
        if callable(log_info):
            log_info(
                f"Saving {n_test_replays_save} JAX test episode replays "
                f"for {video_prefix}"
            )

    def stop_recording(
        self, t_env: int | None = None, video_prefix: str = "replays"
    ) -> None:
        if self._record_video is None:
            return
        recorder = self._record_video
        if recorder.recording:
            recorder.stop_recording()
        folder = self._recording_folder
        log_videos = getattr(self.logger, "log_videos", None)
        try:
            if folder is not None:
                if not callable(log_videos):
                    raise RuntimeError("The logger cannot store JAX replay videos.")
                log_videos(
                    dir=str(folder),
                    t=(self._recording_t_env if t_env is None else int(t_env)),
                    video_prefix=video_prefix,
                )
        finally:
            recorder.close()
            self._record_video = None
            self._recording_env = None
            self._recording_folder = None
            self._recording_t_env = None
            self._recording_remaining = 0

    def _start_recorded_episode(self) -> None:
        recorder = self._record_video
        replay_env = self._recording_env
        if recorder is None or replay_env is None:
            raise RuntimeError("JAX replay recording was not initialized.")
        state = self._jax.tree_util.tree_map(lambda value: value[0], self._states)
        replay_env.set_render_state(state, self._transitions[0])
        recorder.start_recording(
            f"{self._recording_prefix}-episode-{self._recording_run_index}"
        )
        self._recording_run_index += 1

    def _capture_replay_frame(
        self,
        state,
        transition: tuple[int, int],
        *,
        actions: np.ndarray | None,
    ) -> None:
        if self._record_video is None or self._recording_env is None:
            raise RuntimeError("JAX replay recording was not initialized.")
        self._recording_env.set_render_state(state, transition, actions=actions)
        self._record_video._capture_frame()

    def _stop_recorded_episode(self) -> None:
        if self._record_video is None:
            raise RuntimeError("JAX replay recording was not initialized.")
        if self._record_video.recording:
            self._record_video.stop_recording()
        self._recording_remaining -= 1

    @staticmethod
    def _reset_spec_cache_key(
        task_index: int,
        distribution: dict[str, Any] | None,
    ) -> tuple[Any, ...] | None:
        if distribution is None:
            return None
        try:
            states = np.asarray(distribution["states"])
            probabilities = np.asarray(distribution["probs"], dtype=np.float64)
        except (KeyError, TypeError, ValueError, OverflowError):
            return None
        if states.dtype.hasobject:
            return None
        return (
            task_index,
            states.shape,
            states.dtype.str,
            states.tobytes(),
            probabilities.shape,
            probabilities.tobytes(),
        )

    def run(
        self,
        test_mode: bool = False,
        return_log_stats: bool = True,
        reset_options: dict | list[dict] | None = None,
    ) -> EpisodeBatch | dict:
        if not hasattr(self, "mac"):
            raise RuntimeError("Call setup before running episodes.")

        options = self._prepare_options(
            reset_options,
            test_mode=test_mode,
        )
        self.batch = self.new_batch()
        self.t = 0
        self._episode_lengths = [0] * self.batch_size
        self._episode_returns = [0.0] * self.batch_size
        self._final_infos: list[dict | None] = [None] * self.batch_size
        self._transitions = []
        task_indices = []
        near_goal_starts = []
        route_hazard_checked = []
        specs = []
        self._policy_contexts = []

        for worker_idx, worker_options in enumerate(options):
            if worker_options.get("select_navigation_task_from_policy", False):
                raise ValueError(
                    "runner='jax_vmap' requires each reset to specify its "
                    "navigation task; policy-selected hierarchical tasks are "
                    "not supported."
                )
            transition = self._env._transition_for_options(worker_options)
            task_index = self._map_data.index_for(transition)
            self._transitions.append(transition)
            task_indices.append(task_index)
            near_goal_start = worker_options.get("near_goal_start", False)
            route_is_checked = worker_options.get("project_route_hazard_checked", False)
            if not isinstance(near_goal_start, (bool, np.bool_)):
                raise TypeError("near_goal_start must be a boolean.")
            if not isinstance(route_is_checked, (bool, np.bool_)):
                raise TypeError("project_route_hazard_checked must be a boolean.")
            near_goal_starts.append(bool(near_goal_start))
            route_hazard_checked.append(bool(route_is_checked))
            distribution = worker_options.get("navigation_init_state_dist")
            cache_key = self._reset_spec_cache_key(task_index, distribution)
            spec = (
                self._reset_spec_cache.get(cache_key) if cache_key is not None else None
            )
            if spec is None:
                spec = self._env._spec_with_distribution(
                    self._spec,
                    task_index,
                    distribution,
                )
                if cache_key is not None:
                    if len(self._reset_spec_cache) >= self._RESET_SPEC_CACHE_SIZE:
                        self._reset_spec_cache.popitem(last=False)
                    self._reset_spec_cache[cache_key] = spec
            elif cache_key is not None:
                self._reset_spec_cache.move_to_end(cache_key)
            specs.append(spec)
            self._policy_contexts.append(
                build_policy_context(self.args, worker_options)
            )

        reset_key_pairs = self._jax.vmap(lambda key: self._jax.random.split(key, 2))(
            self._rng_keys
        )
        self._rng_keys = reset_key_pairs[:, 0]
        reset_keys = reset_key_pairs[:, 1]
        batched_specs = self._jax.tree_util.tree_map(
            lambda *leaves: self._jnp.stack(leaves),
            *specs,
        )
        self._states = self._navigation.batch_reset_per_spec(
            reset_keys,
            self._jnp.asarray(task_indices, dtype=self._jnp.int32),
            self._jnp.asarray(near_goal_starts, dtype=self._jnp.bool_),
            batched_specs,
            route_hazard_checked=self._jnp.asarray(
                route_hazard_checked, dtype=self._jnp.bool_
            ),
        )
        self.mac.init_hidden(batch_size=self.batch_size)
        self._record_this_run = test_mode and self._recording_remaining > 0
        if self._record_this_run:
            self._start_recorded_episode()
        if self._fused_rollout is None:
            self._run_stepwise_rollout(test_mode)
        else:
            self._run_fused_rollout(test_mode)
        if self._record_this_run:
            self._capture_replay_frame(
                self._jax.tree_util.tree_map(lambda value: value[0], self._states),
                self._transitions[0],
                actions=None,
            )
            self._stop_recorded_episode()

        if not test_mode:
            self.t_env += self.env_steps_this_run
        final_infos = [info for info in self._final_infos if info is not None]
        if len(final_infos) != self.batch_size:
            raise RuntimeError(
                "JAX runner did not produce terminal info for every episode."
            )
        self._collect_stats(test_mode, final_infos)

        if not test_mode:
            if self.t_env - self.log_train_stats_t >= self.args.runner_log_interval:
                log_stats = self._get_log_stats(
                    self.train_returns,
                    self.train_stats,
                    prefix="",
                )
                for key, value in log_stats.items():
                    self.logger.log_stat(key, value, self.t_env)
                action_selector = getattr(self.mac, "action_selector", None)
                if hasattr(action_selector, "epsilon"):
                    self.logger.log_stat(
                        "epsilon",
                        action_selector.epsilon,
                        self.t_env,
                    )
                self.log_train_stats_t = self.t_env
            return self.batch

        result_dict: dict[str, Any] = {
            "batch": self.batch,
            "final_infos": final_infos,
        }
        if return_log_stats:
            result_dict["log_stats"] = self._get_log_stats(
                self.test_returns,
                self.test_stats,
                prefix="test_",
            )
        return result_dict

    def _run_stepwise_rollout(self, test_mode: bool) -> None:
        self._write_pre_transition_data(ts=0, bs=list(range(self.batch_size)))
        terminated = [False] * self.batch_size
        self.env_steps_this_run = 0
        while not all(terminated):
            active = [idx for idx, done in enumerate(terminated) if not done]
            actions = self._select_actions(active, test_mode=test_mode)
            if self._record_this_run and 0 in active:
                self._capture_replay_frame(
                    self._jax.tree_util.tree_map(
                        lambda value: value[0],
                        self._states,
                    ),
                    self._transitions[0],
                    actions=actions[active.index(0)],
                )

            batch_actions = np.zeros(
                (self.batch_size, self.env_info["n_agents"]),
                dtype=np.int32,
            )
            batch_actions[active] = actions
            result = self._navigation.batch_step_masked(
                self._states,
                self._jnp.asarray(batch_actions, dtype=self._jnp.int32),
                self._jnp.asarray(
                    [idx in active for idx in range(self.batch_size)],
                    dtype=self._jnp.bool_,
                ),
                self._spec,
            )
            self._states = result.state

            rewards = np.asarray(result.reward)
            env_terminated = np.asarray(result.terminated)
            truncated = np.asarray(result.truncated)
            post_data = {"reward": [], "terminated": []}
            for idx in active:
                done = bool(env_terminated[idx] or truncated[idx])
                self._episode_returns[idx] += float(rewards[idx])
                self._episode_lengths[idx] += 1
                self.env_steps_this_run += int(not test_mode)
                terminated[idx] = done
                post_data["reward"].append((float(rewards[idx]),))
                post_data["terminated"].append(
                    (bool(env_terminated[idx] and not truncated[idx]),)
                )
                if done:
                    self._final_infos[idx] = self._step_info(
                        result.info,
                        idx,
                        truncated=bool(truncated[idx]),
                    )

            transition_data: dict[str, Any] = {"actions": actions}
            transition_data.update(post_data)
            self.batch.update(
                transition_data,
                bs=active,
                ts=self.t,
                mark_filled=False,
            )
            self.t += 1
            self.batch.update(
                self._pre_transition_data(active),
                bs=active,
                ts=self.t,
                mark_filled=True,
            )

    def _run_fused_rollout(self, test_mode: bool) -> None:
        initial_replay_state = (
            self._jax.tree_util.tree_map(lambda value: value[0], self._states)
            if self._record_this_run
            else None
        )
        contexts_host = (
            np.stack(self._policy_contexts).astype(np.float32, copy=False)
            if self._policy_contexts and self._policy_contexts[0] is not None
            else None
        )
        policy_context = (
            self._jnp.asarray(contexts_host, dtype=self._jnp.float32)
            if contexts_host is not None
            else self._jnp.zeros((self.batch_size, 0), dtype=self._jnp.float32)
        )
        if test_mode:
            epsilon = float(self.args.evaluation_epsilon)
        else:
            epsilon = self.mac.action_selector.schedule.eval(self.t_env)
        self.mac.action_selector.epsilon = epsilon

        result = self._fused_rollout(
            self._states,
            self.mac.hidden_states,
            self.mac._rng_key,
            self.mac.batch_stats,
            policy_context,
            self.mac.params,
            self._spec,
            epsilon,
            self.mac.msg_budget_per_agent,
            test_mode=test_mode,
            record_replay=self._record_this_run,
        )
        self._states = result["final_states"]
        self.mac.hidden_states = result["final_hidden"]
        self.mac._rng_key = result["final_key"]
        self.mac.batch_stats = result["final_batch_stats"]

        host_result = self._jax.device_get(
            {
                name: value
                for name, value in result.items()
                if name
                not in {
                    "final_states",
                    "final_hidden",
                    "final_key",
                    "final_batch_stats",
                }
            }
        )
        if not bool(host_result["all_terminated"]):
            raise RuntimeError(
                "JAX fused rollout did not terminate all episodes within episode_limit."
            )
        if self._record_this_run:
            if initial_replay_state is None:
                raise RuntimeError("The JAX replay recorder has no initial state.")
            replay_states = host_result["replay_states"]
            actions = host_result["actions"]
            episode_length = int(host_result["episode_lengths"][0])
            replay_state = initial_replay_state
            for step_index in range(episode_length):
                self._capture_replay_frame(
                    replay_state,
                    self._transitions[0],
                    actions=np.asarray(actions[0, step_index, :, 0]),
                )
                replay_state = self._jax.tree_util.tree_map(
                    lambda values, index=step_index: values[index, 0],
                    replay_states,
                )

        transition_data = {
            name: np.array(host_result[source], copy=True)
            for name, source in (
                ("state", "states"),
                ("obs", "obs"),
                ("avail_actions", "avail_actions"),
                ("actions", "actions"),
                ("reward", "reward"),
                ("terminated", "terminated"),
                ("filled", "filled"),
            )
        }
        if "actions_onehot" in self.batch.scheme:
            transition_data["actions_onehot"] = np.array(
                host_result["actions_onehot"],
                copy=True,
            )
        if contexts_host is not None:
            filled = host_result["filled"]
            transition_data["policy_context"] = np.where(
                filled,
                np.broadcast_to(
                    contexts_host[:, None, :],
                    (
                        self.batch_size,
                        self.episode_limit + 1,
                        contexts_host.shape[-1],
                    ),
                ),
                np.zeros(
                    (
                        self.batch_size,
                        self.episode_limit + 1,
                        contexts_host.shape[-1],
                    ),
                    dtype=np.float32,
                ),
            )
        self.batch.update(
            transition_data,
            ts=slice(None),
            mark_filled=False,
        )

        self._episode_lengths = [
            int(length) for length in host_result["episode_lengths"]
        ]
        self._episode_returns = [
            float(value) for value in host_result["episode_returns"]
        ]
        self.t = max(self._episode_lengths)
        self.env_steps_this_run = 0 if test_mode else sum(self._episode_lengths)
        self._final_infos = [
            self._step_info(
                host_result["final_info"],
                idx,
                truncated=bool(host_result["final_truncated"][idx]),
            )
            for idx in range(self.batch_size)
        ]

    def _prepare_options(
        self,
        reset_options: dict | list[dict] | None,
        *,
        test_mode: bool,
    ) -> list[dict]:
        prepared = prepare_navigation_reset_options(
            self.args,
            reset_options,
            test_mode=test_mode,
            t_env=self.t_env,
        )
        if isinstance(prepared, list):
            if len(prepared) != self.batch_size:
                raise ValueError("Per-episode reset options must match batch_size_run.")
            options = []
            for item in prepared:
                if item is not None and not isinstance(item, dict):
                    raise TypeError("Each reset option must be a mapping or None.")
                options.append(deepcopy(item) if item is not None else {})
        else:
            if prepared is not None and not isinstance(prepared, dict):
                raise TypeError("Reset options must be a mapping, list, or None.")
            options = [
                deepcopy(prepared) if prepared is not None else {}
                for _ in range(self.batch_size)
            ]

        schedule = navigation_start_curriculum_schedule(
            self._curriculum_env_args,
            self._env._navigation_config,
        )
        for idx, worker_options in enumerate(options):
            training = bool(worker_options.pop("_navigation_training", False))
            t_env = int(worker_options.pop("_navigation_curriculum_t_env", 0))
            t_max = int(worker_options.pop("_navigation_curriculum_t_max", 0))
            if not training or schedule is None or "near_goal_start" in worker_options:
                continue
            if worker_options.get("select_navigation_task_from_policy", False):
                continue
            transition = self._env._transition_for_options(worker_options)
            task = next(
                (
                    task
                    for task in self._env._navigation_config.get("tasks", [])
                    if (task.get("from_state"), task.get("to_state")) == transition
                ),
                None,
            )
            near_goal_distribution = (
                task.get("near_goal_init_state_dist") if task is not None else None
            )
            if not isinstance(
                near_goal_distribution, dict
            ) or not near_goal_distribution.get("states"):
                raise ValueError(
                    "The navigation start curriculum is enabled, but task "
                    f"{transition} has no near_goal_init_state_dist."
                )
            probability = scheduled_near_goal_probability(schedule, t_env, t_max)
            near_goal_start = bool(self._numpy_rngs[idx].random() < probability)
            worker_options["near_goal_start"] = near_goal_start
            if near_goal_start:
                worker_options["navigation_init_state_dist"] = deepcopy(
                    near_goal_distribution
                )
        return options

    def _select_actions(self, active: list[int], *, test_mode: bool) -> np.ndarray:
        if getattr(self.args, "action_selector", None) == "action_space":
            return np.stack(
                [
                    self._numpy_rngs[idx].integers(
                        self.env_info["n_actions"],
                        size=self.env_info["n_agents"],
                    )
                    for idx in active
                ]
            ).astype(np.int32)

        with th.no_grad():
            actions = self.mac.select_actions(
                self.batch,
                t_ep=self.t,
                t_env=self.t_env,
                bs=active,
                test_mode=test_mode,
            )
        if isinstance(actions, dict):
            actions = actions.get("env_actions")
            if actions is None:
                raise ValueError("The policy action dictionary has no env_actions.")
        if isinstance(actions, th.Tensor):
            actions = actions.detach().cpu().numpy()
        actions = np.asarray(actions)
        if actions.ndim == 1 and len(active) == 1:
            actions = actions[None, :]
        if actions.ndim == 3 and actions.shape[-1] == 1:
            actions = actions[..., 0]
        expected_shape = (len(active), self.env_info["n_agents"])
        if actions.shape != expected_shape:
            raise ValueError(
                f"Policy actions must have shape {expected_shape}, got {actions.shape}."
            )
        if not np.issubdtype(actions.dtype, np.integer):
            raise TypeError("Policy actions must contain integer action IDs.")
        if np.any(actions < 0) or np.any(actions >= self.env_info["n_actions"]):
            raise ValueError(
                "Policy action IDs are outside the environment action range."
            )
        return actions.astype(np.int32, copy=False)

    def _pre_transition_data(self, indices: list[int]) -> dict[str, np.ndarray]:
        states, observations, avail_actions = self._navigation.batch_views(
            self._states,
            self._spec,
        )
        data = {
            "state": np.asarray(states, dtype=np.float32)[indices],
            "obs": np.asarray(observations, dtype=np.float32)[indices],
            "avail_actions": np.asarray(avail_actions, dtype=np.int32)[indices],
        }
        if self._policy_contexts and self._policy_contexts[0] is not None:
            data["policy_context"] = np.stack(
                [self._policy_contexts[idx] for idx in indices]
            )
        return data

    def _write_pre_transition_data(self, *, ts: int, bs: list[int]) -> None:
        self.batch.update(
            self._pre_transition_data(bs),
            bs=bs,
            ts=ts,
            mark_filled=True,
        )

    def _step_info(self, info, idx: int, *, truncated: bool) -> dict[str, Any]:
        def value(name: str):
            return np.asarray(getattr(info, name))[idx]

        transition = self._transitions[idx]
        final_state = tuple(
            tuple(int(coordinate) for coordinate in position)
            for position in np.asarray(value("final_state"))
        )
        return {
            "sum_goal_hit_time_difference": int(value("sum_goal_hit_time_difference")),
            "task_completed": bool(value("task_completed")),
            "near_goal_start": int(value("near_goal_start")),
            "near_goal_task_completed": int(value("near_goal_task_completed")),
            "full_start_task_completed": int(value("full_start_task_completed")),
            "episode_delay_steps": int(value("episode_delay_steps")),
            "episode_had_delay": int(value("episode_had_delay")),
            "navigation_task_state": int(value("navigation_task_state")),
            "navigation_task_transition": transition,
            "hl_task": transition,
            "final_state": final_state,
            "route_hazard_triggered": bool(value("route_hazard_triggered")),
            "route_hazard_checked": bool(value("route_hazard_checked")),
            "navigation_failure": bool(value("navigation_failure")),
            "episode_limit": truncated,
        }

    def _collect_stats(self, test_mode: bool, final_infos: list[dict]) -> None:
        returns = self.test_returns if test_mode else self.train_returns
        returns.extend(self._episode_returns)
        stats = self.test_stats if test_mode else self.train_stats
        stats["n_episodes"] = stats.get("n_episodes", 0) + self.batch_size
        stats["ep_length"] = stats.get("ep_length", 0) + sum(self._episode_lengths)
        for info in final_infos:
            for key, value in info.items():
                if key == "final_state" or not isinstance(
                    value, (bool, int, float, np.number)
                ):
                    continue
                stats[key] = stats.get(key, 0) + value

    def _get_log_stats(
        self,
        returns: list[float],
        stats: dict[str, float],
        *,
        prefix: str,
    ) -> dict[str, float]:
        log_stats = {
            "return_mean": float(np.mean(returns)),
            "return_std": float(np.std(returns)),
        }
        for key, value in stats.items():
            if key == "n_episodes":
                log_stats[key] = value
            else:
                log_stats[f"{key}_mean"] = value / stats["n_episodes"]

        near_goal_episodes = stats.get("near_goal_start", 0)
        full_start_episodes = stats["n_episodes"] - near_goal_episodes
        if near_goal_episodes:
            log_stats["near_goal_task_completed_rate"] = (
                stats.get("near_goal_task_completed", 0) / near_goal_episodes
            )
        if full_start_episodes:
            log_stats["full_start_task_completed_rate"] = (
                stats.get("full_start_task_completed", 0) / full_start_episodes
            )
        if stats.get("ep_length", 0):
            log_stats["team_delay_step_rate"] = (
                stats.get("episode_delay_steps", 0) / stats["ep_length"]
            )
        prefixed = {f"{prefix}{key}": value for key, value in log_stats.items()}
        returns.clear()
        stats.clear()
        return prefixed

    @property
    def t(self) -> int:
        return self._t

    @t.setter
    def t(self, value: int) -> None:
        self._t = value
