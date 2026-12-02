"""Demonstrate calibration support reduction for exchangeable agents.

The experiment uses a permutation-invariant mock success-rate function. It
compares the full labeled initial-state support with the canonical support used
when agent labels are exchangeable.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
from pathlib import Path

from src.simulation.hierarchical_types import canonicalize_joint_position_state
from src.simulation.unified_hierarchical_runner import _flatten_navigation_states


def _reset_options(
    states: tuple[tuple[tuple[int, int], ...], ...],
    aggregate: bool,
) -> dict:
    return {
        "navigation_init_state_dist": {
            "states": [
                [list(position) for position in state]
                for state in states
            ],
            "probs": [1.0 / len(states)] * len(states),
        },
        "aggregate_initial_states": aggregate,
    }


def _true_success_rate(start_state: tuple, capacity: float) -> float:
    """Mock rate invariant to agent-label permutations."""
    position_sum = sum(int(value) for value in start_state)
    return min(0.95, 0.45 + 0.08 * capacity + 0.01 * (position_sum % 5))


def _sample_rate(seed: int, state: tuple, capacity: float, n_episodes: int) -> float:
    canonical_state = canonicalize_joint_position_state(state)
    rng = random.Random(f"{seed}:{capacity}:{canonical_state!r}")
    success_rate = _true_success_rate(canonical_state, capacity)
    successes = sum(rng.random() < success_rate for _ in range(n_episodes))
    return successes / n_episodes


def run_experiment(
    *,
    seed: int = 17,
    n_agents: int = 3,
    n_episodes: int = 200,
) -> dict[str, object]:
    if n_agents < 1:
        raise ValueError("n_agents must be positive.")
    if n_episodes < 1:
        raise ValueError("n_episodes must be positive.")

    support = ((1, 1), (1, 4), (1, 7), (1, 8), (1, 10), (1, 11))
    labeled_states = tuple(itertools.permutations(support, n_agents))
    labeled_options = _reset_options(labeled_states, aggregate=False)
    aggregate_options = _reset_options(labeled_states, aggregate=True)

    labeled_support = _flatten_navigation_states(labeled_options)
    aggregate_support = _flatten_navigation_states(aggregate_options)
    assert len(labeled_support) == len(labeled_states)
    assert len(aggregate_support) == len(set(aggregate_support))

    capacities = (0.0, 1.0, 2.0)
    rate_disagreements = []
    estimation_errors = []
    for capacity in capacities:
        aggregate_rates = {
            state: _sample_rate(seed, state, capacity, n_episodes)
            for state in aggregate_support
        }
        for state in labeled_support:
            canonical_state = canonicalize_joint_position_state(state)
            rate_disagreements.append(
                abs(
                    _sample_rate(seed, state, capacity, n_episodes)
                    - aggregate_rates[canonical_state]
                )
            )
        estimation_errors.extend(
            abs(
                aggregate_rates[state]
                - _true_success_rate(state, capacity)
            )
            for state in aggregate_support
        )

    return {
        "seed": seed,
        "n_agents": n_agents,
        "n_episodes_per_setting": n_episodes,
        "labeled_support_size": len(labeled_support),
        "aggregate_support_size": len(aggregate_support),
        "support_reduction_factor": len(labeled_support) / len(aggregate_support),
        "capacities": list(capacities),
        "max_permutation_rate_disagreement": max(rate_disagreements, default=0.0),
        "max_aggregate_estimation_error": max(estimation_errors, default=0.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--n-agents", type=int, default=3)
    parser.add_argument("--n-episodes", type=int, default=200)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    result = run_experiment(
        seed=args.seed,
        n_agents=args.n_agents,
        n_episodes=args.n_episodes,
    )
    serialized = json.dumps(result, indent=2, sort_keys=True)
    print(serialized)
    if args.output is not None:
        args.output.write_text(serialized + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
