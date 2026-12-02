"""Empirical runner RAM estimates from the project parallelization worksheet."""

from __future__ import annotations

from itertools import pairwise
from math import isfinite
from numbers import Integral

# "parallelization RAM and runtimes.ods" measurements of parallel environments
# per runner and measured incremental RAM in GiB.
_RAM_USAGE_GB_BY_PARALLEL_ENVS = (
    (1, 2.41),
    (5, 5.75),
    (10, 10.15),
    (20, 18.274181438999),
    (25, 22.54),
    (40, 34.9092179353493),
    (50, 43.14),
    (75, 63.6),
    (100, 85.13),
    (250, 213.0),
)


def estimate_runner_ram_gb(parallel_envs: int) -> float:
    """Interpolate measured RAM, extrapolating beyond the worksheet's endpoints."""
    if (
        isinstance(parallel_envs, bool)
        or not isinstance(parallel_envs, Integral)
        or parallel_envs <= 0
    ):
        raise ValueError("parallel_envs must be a positive integer.")
    parallel_envs = int(parallel_envs)

    measurements = _RAM_USAGE_GB_BY_PARALLEL_ENVS
    if parallel_envs <= measurements[0][0]:
        lower, upper = measurements[:2]
    elif parallel_envs >= measurements[-1][0]:
        lower, upper = measurements[-2:]
    else:
        lower, upper = next(
            (left, right)
            for left, right in pairwise(measurements)
            if left[0] <= parallel_envs <= right[0]
        )

    fraction = (parallel_envs - lower[0]) / (upper[0] - lower[0])
    estimated_ram_gb = lower[1] + fraction * (upper[1] - lower[1])
    if not isfinite(estimated_ram_gb) or estimated_ram_gb <= 0:
        raise RuntimeError("The spreadsheet RAM estimate is not finite and positive.")
    return estimated_ram_gb
