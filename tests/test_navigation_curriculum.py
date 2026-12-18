from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from src.envs.basic_gymnasium_wrappers import BasicGymnasiumWrapper, HLMDPEnvWrapper
from src.utils.navigation_curriculum import (
    navigation_start_curriculum_schedule,
    prepare_navigation_reset_options,
    scheduled_near_goal_probability,
)

ROOT = Path(__file__).parents[1]
MAP_CONFIG = (
    ROOT
    / "submodules"
    / "gym-multigrid"
    / "gym_multigrid"
    / "envs"
    / "maps"
    / "team_navigation"
    / "navigation_two_hallway_merge_3_agents.yaml"
)
MAP_NAME = "3ga_2h_merge_project_goal"


def _curriculum_config(enabled=True, initial=1.0, final=1.0):
    return {
        "enabled": enabled,
        "initial_near_goal_probability": initial,
        "final_near_goal_probability": final,
    }


def _wrapper_args(*, navigation_config=MAP_CONFIG):
    return {
        "key": "team-nav-v0",
        "seed": 17,
        "map_name": MAP_NAME,
        "width": None,
        "height": None,
        "n_agents": 3,
        "n_agents_delay": 0,
        "team_delay_prob": 0.0,
        "goal_type": "simultaneous_arrival",
        "max_episode_steps": 30,
        "navigation_config": str(navigation_config),
        "navigation_start_curriculum": _curriculum_config(),
    }


def _agent_positions(env):
    navigation_env = env.unwrapped
    return [tuple(agent.pos) for agent in navigation_env.agents]


def test_experiment_setting_overrides_map_schedule_and_anneals():
    legacy_map_schedule = {
        "training_start_curriculum": {
            "initial_near_goal_probability": 0.8,
            "final_near_goal_probability": 0.2,
        }
    }
    assert (
        navigation_start_curriculum_schedule(
            {"navigation_start_curriculum": {"enabled": False}},
            legacy_map_schedule,
        )
        is None
    )

    schedule = navigation_start_curriculum_schedule(
        {"navigation_start_curriculum": _curriculum_config(True, 0.2, 0.05)},
        legacy_map_schedule,
    )
    assert schedule == {
        "initial_near_goal_probability": 0.2,
        "final_near_goal_probability": 0.05,
    }
    assert scheduled_near_goal_probability(schedule, 0, 100) == 0.2
    assert scheduled_near_goal_probability(schedule, 50, 100) == pytest.approx(0.125)
    assert scheduled_near_goal_probability(schedule, 100, 100) == pytest.approx(0.05)


def test_reset_context_marks_training_but_preserves_caller_options():
    args = SimpleNamespace(
        env="team-nav-v0",
        env_args={
            "navigation_start_curriculum": _curriculum_config(),
        },
        t_max=100,
    )
    original = [{"hl_task": [0, 1]}, {"hl_task": [0, 3]}]
    prepared = prepare_navigation_reset_options(
        args,
        original,
        test_mode=False,
        t_env=25,
    )

    assert original == [{"hl_task": [0, 1]}, {"hl_task": [0, 3]}]
    assert all(option["_navigation_training"] for option in prepared)
    assert all(option["_navigation_curriculum_t_env"] == 25 for option in prepared)
    assert all(option["_navigation_curriculum_t_max"] == 100 for option in prepared)

    evaluation_options = prepare_navigation_reset_options(
        args,
        {"hl_task": [0, 1]},
        test_mode=True,
        t_env=25,
    )
    assert evaluation_options["_navigation_training"] is False
    assert "_navigation_curriculum_t_env" not in evaluation_options


@pytest.mark.parametrize("hierarchical", [False, True])
def test_training_curriculum_uses_task_distribution_and_evaluation_does_not(
    hierarchical,
):
    env = (
        HLMDPEnvWrapper(_wrapper_args())
        if hierarchical
        else BasicGymnasiumWrapper(_wrapper_args())
    )
    near_goal_positions = [(6, 1), (6, 2), (6, 3)]

    try:
        reset_options = {
            "_navigation_training": True,
            "_navigation_curriculum_t_env": 0,
            "_navigation_curriculum_t_max": 100,
        }
        if hierarchical:
            reset_options["hl_task"] = [0, 1]
        _, info = env.reset(options=reset_options)
        assert info["near_goal_start"] == 1
        assert _agent_positions(env) == near_goal_positions

        eval_options = dict(reset_options)
        eval_options["_navigation_training"] = False
        _, info = env.reset(options=eval_options)
        assert info["near_goal_start"] == 0
        assert set(_agent_positions(env)).issubset(
            {(1, 5), (2, 5), (1, 6), (2, 6), (1, 7), (2, 7)}
        )
    finally:
        env.close()


def test_policy_selected_transition_gets_its_own_near_goal_spawn():
    env = HLMDPEnvWrapper(_wrapper_args())
    try:
        _, reset_info = env.reset(
            options={
                "hl_start_state": 0,
                "select_navigation_task_from_policy": True,
                "_navigation_training": True,
                "_navigation_curriculum_t_env": 0,
                "_navigation_curriculum_t_max": 100,
            }
        )
        assert reset_info["near_goal_start"] == 0

        _, _, _, _, info = env.step(
            {
                "hl_actions": {
                    "chosen_next_state": 3,
                    "comms_budget": 0.0,
                },
                "env_actions": np.zeros((1, 3), dtype=int),
            }
        )

        assert env.unwrapped.current_task == 3
        assert info["near_goal_start"] == 1
        assert _agent_positions(env) == [(6, 7), (6, 8), (6, 9)]
        assert not info["route_hazard_checked"]
        assert not info["route_hazard_triggered"]
        assert not info["navigation_failure"]
    finally:
        env.close()


def test_upper_goal_left_variant_has_adjacent_near_goal_starts():
    config_path = (
        MAP_CONFIG.parent
        / "navigation_two_hallway_merge_3_agents_upper_goals_left_1.yaml"
    )
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    upper_task = next(
        task
        for task in config["tasks"]
        if (task["from_state"], task["to_state"]) == (0, 1)
    )
    upper_successor = next(
        task
        for task in config["tasks"]
        if (task["from_state"], task["to_state"]) == (1, 2)
    )

    assert upper_task["goal_positions"] == [[6, 1], [6, 2], [6, 3]]
    assert upper_task["near_goal_init_state_dist"]["states"] == [
        [[5, 1], [5, 2], [5, 3]]
    ]
    assert upper_successor["shared_init_state_options"] == [
        [6, 1],
        [6, 2],
        [6, 3],
    ]

    env = BasicGymnasiumWrapper(
        _wrapper_args(navigation_config=config_path)
        | {"navigation_start_curriculum": _curriculum_config()}
    )
    try:
        _, info = env.reset(
            options={
                "navigation_task_transition": [0, 1],
                "_navigation_training": True,
                "_navigation_curriculum_t_env": 0,
                "_navigation_curriculum_t_max": 1,
            }
        )
        assert info["near_goal_start"] == 1
        assert _agent_positions(env) == [(5, 1), (5, 2), (5, 3)]
    finally:
        env.close()
