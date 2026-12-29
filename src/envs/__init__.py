from typing import Optional
import os
import sys
import gymnasium as gym
from .multiagentenv import MultiAgentEnv
from .gymma import GymmaWrapper
from .smaclite_wrapper import SMACliteWrapper

# Additional environments
from .gym_multigrid_wrapper import GymMultiGridWrapper
from .mock_hierarchical_env import MockHierarchicalEnv
from .basic_gymnasium_wrappers import (
    BasicGymnasiumWrapper,
    HLMDPEnvWrapper,
    SUPPORTED_ENVS as basic_supported_envs,
)

if sys.platform == "linux":
    os.environ.setdefault(
        "SC2PATH", os.path.join(os.getcwd(), "3rdparty", "StarCraftII")
    )


def __check_and_prepare_smac_kwargs(kwargs):
    assert "common_reward" in kwargs and "reward_scalarisation" in kwargs
    assert kwargs["common_reward"], (
        "SMAC only supports common reward. Please set `common_reward=True` or choose a different environment that supports general sum rewards."
    )
    del kwargs["common_reward"]
    del kwargs["reward_scalarisation"]
    assert "map_name" in kwargs, "Please specify the map_name in the env_args"
    return kwargs


# registering both smac and smacv2 causes a pysc2 error
# --> dynamically register the needed env
def register_smac() -> None:
    from .smac_wrapper import SMACWrapper

    def smac_fn(**kwargs) -> MultiAgentEnv:
        kwargs = __check_and_prepare_smac_kwargs(kwargs)
        return SMACWrapper(**kwargs)

    REGISTRY["sc2"] = smac_fn


def register_smacv2() -> None:
    from .smacv2_wrapper import SMACv2Wrapper

    def smacv2_fn(**kwargs) -> MultiAgentEnv:
        kwargs = __check_and_prepare_smac_kwargs(kwargs)
        return SMACv2Wrapper(**kwargs)

    REGISTRY["sc2v2"] = smacv2_fn


REGISTRY = {}


def smaclite_fn(**kwargs) -> MultiAgentEnv:
    kwargs = __check_and_prepare_smac_kwargs(kwargs)
    return SMACliteWrapper(**kwargs)


REGISTRY["smaclite"] = smaclite_fn


def gymma_fn(**kwargs) -> MultiAgentEnv:
    assert "common_reward" in kwargs and "reward_scalarisation" in kwargs
    return GymmaWrapper(**kwargs)


REGISTRY["gymma"] = gymma_fn


# Additional environments
def gym_multigrid_fn(**kwargs) -> gym.Env:
    return GymMultiGridWrapper(**kwargs)


REGISTRY["gym_multigrid"] = gym_multigrid_fn


def mock_hierarchical_fn(**kwargs) -> MockHierarchicalEnv:
    return MockHierarchicalEnv(**kwargs)


REGISTRY["mock-hierarchical-v0"] = mock_hierarchical_fn


def gym_env_fn(common_reward=None, reward_scalarisation=None, **env_args) -> gym.Env:
    hierarchical = env_args.pop("hierarchical", False)
    hl_env_args: Optional[dict] = env_args.pop("hl_env_args", None)
    jax_backend = env_args.pop("jax_backend", False)
    if not isinstance(jax_backend, bool):
        raise TypeError("env_args.jax_backend must be a boolean.")

    low_level_wrapper = BasicGymnasiumWrapper
    if jax_backend:
        from .jax_team_navigation_wrapper import JaxBasicGymnasiumWrapper

        low_level_wrapper = JaxBasicGymnasiumWrapper

    if hierarchical:
        env = HLMDPEnvWrapper(
            env_args=env_args,
            hl_env_args=hl_env_args,
            low_level_wrapper=low_level_wrapper,
        )
    else:
        env = low_level_wrapper(env_args=env_args)

    return env


for env in basic_supported_envs:
    REGISTRY[env] = gym_env_fn
