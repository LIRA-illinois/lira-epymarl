"""Render all navigation tasks from a branching navigation YAML file."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import yaml
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

REPO_ROOT = Path(__file__).resolve().parents[1]


def render_navigation_tasks(
    config_path: Path,
    output_path: Path,
    seed: int,
    dpi: int,
    map_name: str,
    n_agents: int | None = None,
) -> None:
    sys.path.insert(0, str(REPO_ROOT / "submodules" / "gym-multigrid"))
    from gym_multigrid.envs.team_navigation import TeamNavigationEnv

    config = yaml.safe_load(config_path.read_text())
    tasks = config["tasks"]
    tasks_by_transition = {
        (task["from_state"], task["to_state"]): task for task in tasks
    }
    transitions = list(tasks_by_transition)
    configured_n_agents = n_agents or config.get("n_agents")
    if configured_n_agents is None:
        if tasks[0].get("goal_assignment") == "shared_goal_set":
            raise ValueError(
                "Shared-goal navigation configs require --n-agents for rendering."
            )
        configured_n_agents = len(tasks[0]["goal_positions"])

    env = TeamNavigationEnv(
        map_name=map_name,
        n_agents=int(configured_n_agents),
        navigation_tasks=tasks,
    )

    frames = []
    try:
        for transition in transitions:
            env.reset(
                seed=seed,
                options={"navigation_task_transition": transition},
            )
            frame = env.render_grid()
            if frame is None:
                raise RuntimeError(
                    f"Environment returned no image for transition {transition}."
                )
            frames.append((transition, frame, tasks_by_transition[transition]))
        render_extent = (
            -0.5,
            env.width - 0.5,
            env.height - 0.5,
            -0.5,
        )
    finally:
        env.close()

    columns = 2
    rows = (len(frames) + columns - 1) // columns
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(8 * columns, 4 * rows),
        dpi=dpi,
        squeeze=False,
    )

    for ax, (transition, frame, task) in zip(axes.flat, frames):
        ax.imshow(frame, origin="upper", extent=render_extent)
        start_options = task.get("shared_init_state_options", [])
        if start_options:
            ax.scatter(
                [position[0] for position in start_options],
                [position[1] for position in start_options],
                s=85,
                marker="o",
                facecolors="none",
                edgecolors="deepskyblue",
                linewidths=1.6,
                zorder=4,
            )
        near_goal_states = task.get("near_goal_init_state_dist", {}).get("states", [])
        for joint_state in near_goal_states:
            ax.scatter(
                [position[0] for position in joint_state],
                [position[1] for position in joint_state],
                s=150,
                marker="*",
                color="magenta",
                edgecolors="white",
                linewidths=0.6,
                zorder=5,
            )

        title = f"Task {transition[0]} -> {transition[1]}"
        task_id = task.get("id")
        if task_id:
            title += f"\n{task_id.replace('_', ' ')}"
        failure_region = task.get("failure_region")
        if failure_region is not None:
            x_min, x_max = failure_region["x"]
            y_min, y_max = failure_region["y"]
            ax.add_patch(
                Rectangle(
                    (x_min - 0.5, y_min - 0.5),
                    x_max - x_min + 1,
                    y_max - y_min + 1,
                    facecolor="red",
                    edgecolor="darkred",
                    alpha=0.15,
                    hatch="///",
                    linewidth=2,
                )
            )
            title += f"\nHazard: {task.get('failure_probability', 0):.0%} once/team"
        ax.set_title(title, fontsize=12)
        ax.axis("off")

    for ax in axes.flat[len(frames) :]:
        ax.axis("off")

    fig.suptitle(
        "Navigation tasks (hatched red = route hazard)",
        fontsize=18,
    )
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                markerfacecolor="none",
                markeredgecolor="deepskyblue",
                linestyle="none",
                label="full-start support",
            ),
            Line2D(
                [],
                [],
                marker="*",
                color="magenta",
                markeredgecolor="white",
                linestyle="none",
                label="near-goal curriculum state",
            ),
            Line2D(
                [],
                [],
                marker="s",
                color="#e0bf32",
                linestyle="none",
                label="goal set",
            ),
        ],
        loc="lower center",
        ncol=3,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT
        / "submodules/gym-multigrid/gym_multigrid/envs/maps/team_navigation/navigation_branching_two_goals_small_hall_3_agents.yaml",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "scratch" / "navigation_branching_two_goals.png",
    )
    parser.add_argument("--map-name", default="3ga_1r_two_level_small_hall")
    parser.add_argument("--n-agents", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dpi", type=int, default=160)
    args = parser.parse_args()

    render_navigation_tasks(
        args.config,
        args.output,
        args.seed,
        args.dpi,
        args.map_name,
        args.n_agents,
    )
    print(f"Saved image to {args.output}")
