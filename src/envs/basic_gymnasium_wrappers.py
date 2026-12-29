from copy import deepcopy
from typing import Any, Optional

import gymnasium as gym
import join1
import lbforaging as lbf
import numpy as np
import yaml
from gym_multigrid.envs.mdp import ProjectMDP
from gymnasium.utils.env_checker import check_env
from numpy.typing import NDArray

from src.utils.navigation_curriculum import (
    navigation_start_curriculum_schedule,
    scheduled_near_goal_probability,
)

SUPPORTED_ENVS = (
    "foraging-v2",
    "join1-v0",
    "join1_original",
    "multigrid-lbf-extended-v0",
    "team-nav-v0",
)

NON_GYMNASIUM_ENVS = {"join1_original": join1.Join1EnvOriginal}


class GymnasiumEnvWrapper(gym.Env):
    def __init__(self, env, env_args: dict) -> None:
        self.env = env
        self.env_args = env_args

        self._episode_limit = self.env_args.get("max_episode_steps")

    def get_env_info(self) -> dict[str, Any]:
        info: dict = self.env.get_env_info()
        info["episode_limit"] = self.episode_limit

        return info

    @property
    def state(self) -> NDArray:
        return self.env.state

    @property
    def avail_actions(self) -> NDArray:
        return self.env.avail_actions

    @property
    def obs(self) -> NDArray:
        return self.env.obs

    @property
    def episode_limit(self):
        return self._episode_limit

    def step(self, actions: NDArray) -> tuple[NDArray, float, bool, bool, dict]:
        """
        Parameters
        ----------
        actions : NDArray
            team's joint action of size (n_agents,)
        """
        # only for the non-Gymnasium version of the env
        reward, terminated, env_info = self.env.step(actions)
        obs = None
        truncated = None

        # convert from np.bool to python bool
        terminated = bool(terminated)

        return obs, reward, terminated, truncated, env_info


class BasicGymnasiumWrapper(gym.Wrapper):
    """
    Basic wrapper that supports Gymnasium and non-gymnasium envs to ensure they conform to the Gymnasium API standards. Designed for the join1 env from MAIC, but may be extended to support other envs too.
    """

    def __init__(self, env_args: dict, navigation_config: dict | None = None) -> None:
        env_name: str = env_args.pop("key")
        seed: int = env_args.pop("seed")
        self._env_name = env_name
        navigation_config_path = env_args.pop("navigation_config", None)
        self._navigation_curriculum_args = {}
        if "navigation_start_curriculum" in env_args:
            self._navigation_curriculum_args["navigation_start_curriculum"] = (
                env_args.pop("navigation_start_curriculum")
            )
        if (
            env_name == "team-nav-v0"
            and navigation_config is None
            and navigation_config_path is not None
            and navigation_start_curriculum_schedule(
                self._navigation_curriculum_args,
                {},
            )
            is not None
        ):
            with open(navigation_config_path) as config_file:
                navigation_config = yaml.safe_load(config_file) or {}
        self._navigation_config = navigation_config or {}
        curriculum_enabled = (
            navigation_start_curriculum_schedule(
                self._navigation_curriculum_args,
                self._navigation_config,
            )
            is not None
        )
        if (
            env_name == "team-nav-v0"
            and "tasks" in self._navigation_config
            and curriculum_enabled
        ):
            env_args["navigation_tasks"] = self._navigation_config["tasks"]
        self._episode_limit = env_args.get("max_episode_steps")

        # hacky way to pass episode_limit into the env class for internal use
        # make() prevents max_episode_steps from being passed to the
        # env's __init__ and creates a TimeLimit wrapper instead
        env_args["episode_limit"] = env_args.get("max_episode_steps")

        # register envs, get ID
        self._register_envs()

        # make the env
        self.env = self._build_env(env_name, env_args)

        # initialize the env's PRNG
        self._set_env_seed(seed)

        # run basic checks to ensure the env follows the Gymnasium API
        # and does not have obvious issues
        # self._check_env()

        # init as a proper env wrapper
        super().__init__(self.env)

    def _navigation_task_for_reset(self, options: dict) -> dict:
        tasks = self._navigation_config.get("tasks", [])
        transition = options.get("navigation_task_transition", options.get("hl_task"))
        if transition is not None:
            try:
                edge = (int(transition[0]), int(transition[1]))
            except (IndexError, TypeError, ValueError) as error:
                raise ValueError(
                    "navigation_task_transition must contain two state IDs."
                ) from error
        else:
            mdp_config = self._navigation_config.get("mdp", self._navigation_config)
            start_state = int(
                options.get(
                    "navigation_task_state",
                    options.get("hl_start_state", mdp_config.get("initial_state", 0)),
                )
            )
            matching_tasks = [
                task for task in tasks if int(task.get("from_state", -1)) == start_state
            ]
            if not matching_tasks:
                raise ValueError(
                    "No navigation task is configured for curriculum start state "
                    f"{start_state}."
                )
            return matching_tasks[0]

        for task in tasks:
            if (
                int(task.get("from_state", -1)) == edge[0]
                and int(task.get("to_state", -1)) == edge[1]
            ):
                return task
        raise ValueError(f"No navigation task is configured for transition {edge}.")

    def navigation_start_curriculum_options(
        self,
        task_options: dict,
        *,
        training: bool,
        seed: int | None,
        t_env: int,
        t_max: int,
    ) -> dict:
        if not training:
            return {}
        schedule = navigation_start_curriculum_schedule(
            self._navigation_curriculum_args,
            self._navigation_config,
        )
        if schedule is None:
            return {}

        task = self._navigation_task_for_reset(task_options)
        near_goal_dist = task.get("near_goal_init_state_dist")
        if not isinstance(near_goal_dist, dict) or not near_goal_dist.get("states"):
            edge = (task.get("from_state"), task.get("to_state"))
            raise ValueError(
                "The navigation start curriculum is enabled, but task "
                f"{edge} has no near_goal_init_state_dist."
            )

        probability = scheduled_near_goal_probability(schedule, t_env, t_max)
        if seed is None:
            rng = self.env.unwrapped.np_random
        else:
            rng = np.random.default_rng(seed)
        near_goal_start = bool(rng.random() < probability)
        curriculum_options = {"near_goal_start": near_goal_start}
        if near_goal_start:
            curriculum_options["navigation_init_state_dist"] = deepcopy(near_goal_dist)
        return curriculum_options

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        reset_options = deepcopy(options) if options is not None else {}
        training = bool(reset_options.pop("_navigation_training", False))
        t_env = int(reset_options.pop("_navigation_curriculum_t_env", 0))
        t_max = int(reset_options.pop("_navigation_curriculum_t_max", 0))
        select_task_from_policy = bool(
            reset_options.pop("select_navigation_task_from_policy", False)
        )

        if (
            self._env_name == "team-nav-v0"
            and training
            and "near_goal_start" not in reset_options
            and not select_task_from_policy
        ):
            reset_options.update(
                self.navigation_start_curriculum_options(
                    reset_options,
                    training=True,
                    seed=seed,
                    t_env=t_env,
                    t_max=t_max,
                )
            )

        return self.env.reset(
            seed=seed,
            options=reset_options if reset_options else None,
        )

    def _build_env(self, env_name: str, env_args: dict) -> gym.Env:
        if env_name in ["foraging-v2"]:
            # special way for envs that pre-register their envs with kwargs under specific names
            # normal way that follows the Gymnasium website's example
            env_id = self._get_env_id(env_name, env_args)
            return gym.make(env_id, max_episode_steps=self._episode_limit)

        elif env_name in NON_GYMNASIUM_ENVS:
            # for envs that do not meet the Gymnasium API standards on their own
            env = NON_GYMNASIUM_ENVS[env_name](**env_args)
            return GymnasiumEnvWrapper(env, env_args)

        else:
            # normal way that follows Gymnasium's example
            return gym.make(env_name, **env_args)

    def _register_envs(self) -> None:
        # register envs supported by this wrapper
        lbf.register_envs(max_episode_steps=self._episode_limit)
        join1.register_envs()

    def _get_env_id(self, env_name: str, env_args: dict) -> str:
        match env_name:
            case "foraging-v2":
                # foraging pre-registers their envs with kwargs under specific names
                id_args = {
                    "s": env_args["field_size"],
                    "p": env_args["players"],
                    "f": env_args["max_num_food"],
                    "c": env_args["force_coop"],
                    "po": env_args["partially_observe"],
                    "pen": env_args["penalty"],
                    "mfl": (
                        env_args["max_food_level"]
                        if "max_food_level" in env_args.keys()
                        else None
                    ),
                }

                env_id = lbf.get_env_id(**id_args)

            case _:
                env_id = env_name

        return env_id

    def _set_env_seed(self, seed: int) -> None:
        # print(f"Setting env seed to {seed}")
        self.env.reset(seed=seed)

    def _check_env(self) -> None:
        try:
            check_env(self.env.unwrapped, skip_render_check=True)
        except Exception as e:
            print(f"Env has issues: {e}")

    def get_env_info(self) -> dict[str, Any]:
        info: dict = self.env.unwrapped.get_env_info()
        info["episode_limit"] = self._episode_limit
        return info

    @property
    def state(self) -> NDArray:
        """
        Returns
        -------
        NDArray
            system state with shape (n_samples=1, n_state_features)
        """
        # you can't call self.get_wrapper_attr since that will cause an infinite loop, you have to call get_wrapper_attr for the next level in the wrapped env
        state = self.env.get_wrapper_attr("state")

        # expand 0th dimension to be size (n_samples=1, n_state_features)
        return np.expand_dims(state, 0)

    @property
    def avail_actions(self) -> list:
        return self.env.get_wrapper_attr("avail_actions")

    @property
    def obs(self) -> NDArray:
        """
        Returns
        -------
        NDArray
            team obs with shape (n_samples=1, n_agents, n_obs_features)
        """
        obs = self.env.get_wrapper_attr("obs")

        # expand 0th dimension to be size (n_samples=1, n_agents, n_obs_features)
        return np.expand_dims(obs, 0)

    @property
    def episode_limit(self):
        return self._episode_limit

    def step(self, actions: NDArray) -> tuple[NDArray, float, bool, bool, dict]:
        """
        Parameters
        ----------
        actions : NDArray
            team's joint action of size (n_agents,)
        """
        obs, reward, terminated, truncated, env_info = self.env.step(actions)

        # convert from np.bool to python bool
        terminated = bool(terminated)

        return obs, reward, terminated, truncated, env_info


class HLMDPEnvWrapper(gym.Wrapper):
    def __init__(
        self,
        env_args: dict,
        hl_env_args: Optional[dict] = None,
        low_level_wrapper: type[BasicGymnasiumWrapper] = BasicGymnasiumWrapper,
    ) -> None:
        # if hl_env_args is not None:
        #     self.task_type: Literal["atomic", "composed"] = hl_env_args.pop("task_type")
        self.num_rooms: int = env_args.pop("num_rooms", 2)

        # default of n_agents-1 since agent can't send itself a message

        msg_budget_per_agent: list[int] = env_args.pop(
            "msg_budget_per_agent", [env_args["n_agents"] - 1]
        )
        # optional behavior: end episode when low-level reports task_completed
        # (useful during evaluation). Default False to preserve training behavior.
        self.terminate_on_task_completed: bool = env_args.pop(
            "terminate_on_task_completed", False
        )

        navigation_config_path = env_args.pop("navigation_config", None)
        navigation_config = {}
        if navigation_config_path is not None:
            with open(navigation_config_path) as config_file:
                navigation_config = yaml.safe_load(config_file) or {}
            env_args["navigation_tasks"] = navigation_config.get("tasks", [])
            env_args["navigation_config"] = navigation_config_path

        mdp_config = navigation_config.get("mdp", navigation_config)
        transitions = [
            (int(transition["from_state"]), int(transition["to_state"]))
            for transition in mdp_config.get("transitions", [])
        ] or None

        # low-level environment
        self.env = low_level_wrapper(
            env_args=env_args,
            navigation_config=navigation_config,
        )
        super().__init__(self.env)

        # high-level MDP tracks valid goal transitions
        self.hlmdp = ProjectMDP(
            num_rooms=self.num_rooms,
            msg_budget_per_agent=msg_budget_per_agent,
            transitions=transitions,
            states=mdp_config.get("states"),
            initial_state=int(mdp_config.get("initial_state", 0)),
            goal_states=mdp_config.get("goal_states"),
            add_post_goal_state=transitions is None,
        )

        # this thing's action space should be a Cartesian product of the low-level env's and the MDP action space
        # you can use a dict to represent that since they're factored and different structure
        # similar for the obs space
        self._awaiting_next_navigation_task = False
        self._active_navigation_task: tuple[int, int] | None = None
        self._dependent_navigation_init_state_dists: dict[int, dict] | None = None
        self._navigation_training_context = {
            "training": False,
            "t_env": 0,
            "t_max": 0,
        }
        self._navigation_curriculum_pending = False

    def set_dependent_navigation_init_state_dists(
        self, state_init_state_dists: dict[int, dict]
    ) -> None:
        self._dependent_navigation_init_state_dists = state_init_state_dists

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        if options is None:
            options = {}

        self._navigation_training_context = {
            "training": bool(options.get("_navigation_training", False)),
            "t_env": int(options.get("_navigation_curriculum_t_env", 0)),
            "t_max": int(options.get("_navigation_curriculum_t_max", 0)),
        }
        self._navigation_curriculum_pending = (
            self._navigation_training_context["training"]
            and bool(options.get("select_navigation_task_from_policy", False))
        )
        hl_options = {}
        ll_options = {}
        self._active_navigation_task = None

        if "hl_start_state" in options:
            hl_options["hl_start_state"] = options["hl_start_state"]
            ll_options["hl_start_state"] = options["hl_start_state"]

        if "hl_task" in options:
            hl_task = options["hl_task"]
            self._active_navigation_task = (
                int(hl_task[0]),
                int(hl_task[1]),
            )
            ll_options["navigation_task_transition"] = (
                int(hl_task[0]),
                int(hl_task[1]),
            )

        if "navigation_init_state_dist" in options:
            # dependent subtasks pass the predecessor's learned successful
            # final-state distribution to override the catalog's fixed spawn config
            init_state_dist = options["navigation_init_state_dist"]
            states = init_state_dist.get("states", []) if isinstance(
                init_state_dist, dict
            ) else ()
            has_position_states = bool(states) and all(
                isinstance(joint_state, (list, tuple))
                and all(
                    isinstance(position, (list, tuple))
                    and len(position) >= 2
                    for position in joint_state
                )
                for joint_state in states
            )
            if has_position_states:
                ll_options["navigation_init_state_dist"] = init_state_dist

        if "project_route_hazard_checked" in options:
            ll_options["project_route_hazard_checked"] = options[
                "project_route_hazard_checked"
            ]

        for key in (
            "near_goal_start",
            "_navigation_training",
            "_navigation_curriculum_t_env",
            "_navigation_curriculum_t_max",
            "select_navigation_task_from_policy",
        ):
            if key in options:
                ll_options[key] = options[key]

        _, hl_info = self.hlmdp.reset(seed=seed, options=hl_options)
        ll_obs, ll_info = self.env.reset(seed=seed, options=ll_options)

        # only used for rendering HLMDP actions
        self._pre_step_hl_actions = None
        self._awaiting_next_navigation_task = bool(
            options.get("select_navigation_task_from_policy", False)
        )

        ll_info.update(hl_info)
        return ll_obs, ll_info

    def step(self, actions: dict | NDArray) -> tuple[NDArray, float, bool, bool, dict]:
        """
        Execute one step of the environment.

        Parameters
        ----------
        actions :
            High-level actions from agents, shape (n_agents,)
            Action indices into the MDP's action space
        """
        # Hierarchical controllers return both actions; ordinary controllers
        # return only the low-level joint action for an independently selected task.
        if isinstance(actions, dict):
            hl_actions = actions["hl_actions"]
            ll_actions = actions["env_actions"]
        else:
            if self._active_navigation_task is None:
                raise RuntimeError(
                    "A low-level-only action requires an active navigation task."
                )
            hl_actions = {
                "chosen_next_state": self._active_navigation_task[1],
                "comms_budget": 0.0,
            }
            ll_actions = actions

        if self._awaiting_next_navigation_task:
            next_state, _ = self.hlmdp.get_action_tuple(hl_actions)
            from_state = self.hlmdp.agent.state
            curriculum_options = {}
            if self._navigation_curriculum_pending:
                curriculum_options = self.env.navigation_start_curriculum_options(
                    {"navigation_task_transition": [from_state, next_state]},
                    training=True,
                    seed=None,
                    t_env=self._navigation_training_context["t_env"],
                    t_max=self._navigation_training_context["t_max"],
                )
                self._navigation_curriculum_pending = False
            near_goal_start = curriculum_options.get("near_goal_start")
            init_state_dist = curriculum_options.get("navigation_init_state_dist")
            try:
                activate_task = self.env.get_wrapper_attr("activate_navigation_task")
            except AttributeError:
                activate_task = None
            if activate_task is not None:
                if self._dependent_navigation_init_state_dists is None:
                    activate_task(
                        from_state=from_state,
                        to_state=next_state,
                        init_state_dist=init_state_dist,
                        near_goal_start=near_goal_start,
                    )
                else:
                    if init_state_dist is None:
                        try:
                            init_state_dist = self._dependent_navigation_init_state_dists[
                                from_state
                            ]
                        except KeyError as error:
                            raise ValueError(
                                f"No learned navigation initial-state distribution "
                                f"was installed for high-level state {from_state}."
                            ) from error
                    activate_task(
                        from_state=from_state,
                        to_state=next_state,
                        init_state_dist=init_state_dist,
                        near_goal_start=near_goal_start,
                    )
            self._awaiting_next_navigation_task = False

        # Advance the team MDP to the next goal state
        # hl_reward: float
        # I think this would just be =1 if you reach the goal state, but we're not modeling reward so not necessary

        # Low-level agents now execute towards the shared goal
        ll_obs, ll_reward, ll_terminated, ll_truncated, ll_info = self.env.step(
            ll_actions
        )

        # stop showing the action since the agent just reached a new state the HLMDP
        if ll_info["task_completed"]:
            self._pre_step_hl_actions = None
            self._awaiting_next_navigation_task = True
            # may want to end the episode at task completion, like during evaluation
            if self.terminate_on_task_completed:
                ll_terminated = True

        # A low-level termination without task completion is an unsuccessful task.
        project_failed = ll_truncated or (
            ll_terminated and not ll_info["task_completed"]
        )

        # the HLMDP's step depends on if the task was completed successfully or not and the chosen next state
        failure_from_state = int(self.hlmdp.agent.state)
        hl_obs, hl_reward, hl_terminated, hl_truncated, hl_info = self.hlmdp.step(
            hl_actions, ll_info["task_completed"], project_failed
        )
        if project_failed:
            self._pre_step_hl_actions = {"failure_from_state": failure_from_state}

        # Combine rewards: HL rewards for goal transitions + LL rewards
        total_reward = hl_reward + ll_reward
        terminated = ll_terminated or hl_terminated
        truncated = ll_truncated or hl_truncated

        # Merge HL and LL info
        info = ll_info | hl_info

        return ll_obs, total_reward, terminated, truncated, info

    @property
    def state(self) -> dict:
        """
        Returns combined low-level and high-level state.

        Returns
        -------
        NDArray
            Joint state including LL and HL components
        """
        state = {"ll_state": self.env.state, "hl_state": self.hlmdp.state}

        return state

    @property
    def obs(self) -> NDArray:
        """
        Returns low-level obs since high-level obs not used in our alg.

        Returns
        -------
        NDArray
            shape (n_samples=1, n_agents, n_obs_features)
        """
        return self.env.obs

    @property
    def avail_actions(self) -> list:
        return self.env.avail_actions

    @property
    def episode_limit(self):
        return self.env.episode_limit

    def get_env_info(self) -> dict[str, Any]:
        ll_info: dict = self.env.get_env_info()

        hl_info = self.hlmdp.get_env_info()
        # add hl prefix to stuff in the hl info dict
        for k in list(hl_info.keys()):
            hl_info[f"hl_{k}"] = hl_info.pop(k)

        info = ll_info | hl_info

        return info

    def render(self):
        ll_img = self.env.render()
        _, ll_width = ll_img.shape[:2]
        hl_img = self.hlmdp.render(self._pre_step_hl_actions)

        # Get dimensions
        _, hl_width = hl_img.shape[:2]
        max_width = max(ll_width, hl_width)

        # pad the smaller image so it is centered
        if ll_width < max_width:
            pad_total = max_width - ll_width
            pad_left = pad_total // 2
            pad_right = pad_total - pad_left
            ll_img = np.pad(
                ll_img,
                ((0, 0), (pad_left, pad_right), (0, 0)),
                mode="constant",
                constant_values=0,
            )
        if hl_width < max_width:
            pad_total = max_width - hl_width
            pad_left = pad_total // 2
            pad_right = pad_total - pad_left
            hl_img = np.pad(
                hl_img,
                ((0, 0), (pad_left, pad_right), (0, 0)),
                mode="constant",
                constant_values=0,
            )

        # Stack vertically with LL on bottom
        combined_img = np.vstack([hl_img, ll_img])

        return combined_img
