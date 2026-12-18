from collections.abc import Mapping
from copy import deepcopy
from typing import Any

import numpy as np


def navigation_start_curriculum_schedule(
    env_args: Mapping[str, Any],
    navigation_config: Mapping[str, Any],
) -> dict[str, float] | None:
    """Resolve the experiment-level curriculum override and validate its schedule."""
    legacy_schedule = navigation_config.get("training_start_curriculum")
    if "navigation_start_curriculum" in env_args:
        setting = env_args["navigation_start_curriculum"]
    else:
        setting = legacy_schedule

    if setting is None or setting is False:
        return None
    if isinstance(setting, bool):
        setting = {}
    if not isinstance(setting, Mapping):
        raise TypeError("navigation_start_curriculum must be a mapping or boolean.")

    enabled = setting.get("enabled", True)
    if not isinstance(enabled, bool):
        raise TypeError("navigation_start_curriculum.enabled must be a boolean.")
    if not enabled:
        return None

    fallback = legacy_schedule if isinstance(legacy_schedule, Mapping) else {}
    schedule = {
        "initial_near_goal_probability": setting.get(
            "initial_near_goal_probability",
            fallback.get("initial_near_goal_probability", 0.2),
        ),
        "final_near_goal_probability": setting.get(
            "final_near_goal_probability",
            fallback.get("final_near_goal_probability", 0.05),
        ),
    }
    for key, value in schedule.items():
        if isinstance(value, bool):
            raise TypeError(f"{key} must be a finite number in [0, 1].")
        try:
            probability = float(value)
        except (TypeError, ValueError) as error:
            raise TypeError(f"{key} must be a finite number in [0, 1].") from error
        if not np.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError(f"{key} must be a finite number in [0, 1].")
        schedule[key] = probability
    return schedule


def scheduled_near_goal_probability(
    schedule: Mapping[str, Any],
    t_env: int,
    t_max: int,
) -> float:
    """Linearly anneal the near-goal episode probability over training."""
    if t_max <= 0 or t_env < 0:
        raise ValueError("Curriculum progress requires t_max > 0 and t_env >= 0.")
    initial = float(schedule["initial_near_goal_probability"])
    final = float(schedule["final_near_goal_probability"])
    progress = min(float(t_env) / float(t_max), 1.0)
    return initial + progress * (final - initial)


def prepare_navigation_reset_options(
    args: Any,
    reset_options: dict | list[dict] | None,
    *,
    test_mode: bool,
    t_env: int,
) -> dict | list[dict] | None:
    """Mark team-navigation resets so the shared env wrapper can gate curriculum."""
    env_args = getattr(args, "env_args", {})
    if not isinstance(env_args, Mapping):
        env_args = {}
    schedule = navigation_start_curriculum_schedule(env_args, {})
    env_name = getattr(args, "env", None)
    if schedule is not None and env_name != "team-nav-v0":
        raise ValueError(
            "navigation_start_curriculum is only supported for team-nav-v0."
        )
    if env_name != "team-nav-v0" or schedule is None:
        return reset_options

    t_max = int(getattr(args, "t_max", 0))

    def prepare(options: dict | None) -> dict:
        prepared = deepcopy(options) if options is not None else {}
        prepared["_navigation_training"] = not test_mode
        if not test_mode:
            prepared["_navigation_curriculum_t_env"] = int(t_env)
            prepared["_navigation_curriculum_t_max"] = t_max
        return prepared

    if isinstance(reset_options, list):
        return [prepare(options) for options in reset_options]
    return prepare(reset_options)
