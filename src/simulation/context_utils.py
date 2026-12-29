import ast
from collections.abc import Mapping, Sequence
from os import makedirs
from os.path import join

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch

from src.utils.navigation_rendering import load_navigation_mdp

plt.switch_backend("agg")

CONTEXT_EVALUATION_METRICS = (
    "test_return_mean",
    "test_return_std",
    "test_task_completed_mean",
    "test_ep_length_mean",
)


def evaluation_context_label(log_stats: Mapping[str, object]) -> str:
    context_parts = []
    for key in ("hl_task", "subtask_idx", "msg_budget_per_agent"):
        if key not in log_stats:
            continue
        value = log_stats[key]
        if isinstance(value, (list, tuple)):
            value = "_".join(str(item) for item in value)
        elif isinstance(value, (float, np.floating)) and value.is_integer():
            value = int(value)
        context_parts.append(f"{key}_{value}")
    return "/".join(context_parts) or "default"


def context_sample_count_label(data: pd.DataFrame) -> str:
    if "test_n_episodes" not in data:
        return "episodes per (context, seed) unavailable"
    counts = sorted(
        {
            int(count)
            for count in pd.to_numeric(
                data["test_n_episodes"], errors="coerce"
            ).dropna()
        }
    )
    if not counts:
        return "episodes per (context, seed) unavailable"
    count_label = str(counts[0]) if len(counts) == 1 else f"{counts[0]}-{counts[-1]}"
    return f"{count_label} episodes per (context, seed)"


def aggregate_eval_context_rows(
    data: pd.DataFrame, group_columns: list[str]
) -> pd.DataFrame:
    records = []
    for context, rows in data.groupby(
        group_columns, dropna=False, sort=True, observed=True
    ):
        context_values = context if isinstance(context, tuple) else (context,)
        record = dict(zip(group_columns, context_values))
        counts = (
            pd.to_numeric(rows["test_n_episodes"], errors="coerce")
            if "test_n_episodes" in rows
            else pd.Series(1.0, index=rows.index)
        )
        weights = counts.fillna(0).to_numpy(dtype=float)
        total_count = float(weights.sum())
        if "test_n_episodes" in rows:
            record["test_n_episodes"] = int(total_count)

        numeric_columns = rows.select_dtypes(include="number").columns
        for column in numeric_columns:
            if column in group_columns or column == "test_n_episodes":
                continue
            values = pd.to_numeric(rows[column], errors="coerce").to_numpy(dtype=float)
            valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
            if not valid.any():
                record[column] = np.nan
                continue
            if column.endswith("_std"):
                mean_column = f"{column[:-4]}_mean"
                means = pd.to_numeric(
                    rows.get(mean_column, pd.Series(np.nan, index=rows.index)),
                    errors="coerce",
                ).to_numpy(dtype=float)
                valid &= np.isfinite(means)
                if valid.any() and total_count > 0:
                    combined_mean = float(
                        np.average(means[valid], weights=weights[valid])
                    )
                    variance = np.average(
                        values[valid] ** 2 + (means[valid] - combined_mean) ** 2,
                        weights=weights[valid],
                    )
                    record[column] = float(np.sqrt(variance))
                else:
                    record[column] = np.nan
            elif column.endswith("_mean") and total_count > 0:
                record[column] = float(
                    np.average(values[valid], weights=weights[valid])
                )
            else:
                record[column] = float(np.mean(values[valid]))
        records.append(record)
    return pd.DataFrame.from_records(records)


def context_columns(data: pd.DataFrame) -> list[str]:
    return [
        column
        for column in (
            "hl_task",
            "hl_start_state",
            "subtask_idx",
            "msg_budget_per_agent",
        )
        if column in data
    ]


def plot_context_evaluation(
    data: pd.DataFrame,
    output_dir: str,
    info_str: str = "",
) -> list[str]:
    """Plot metrics by subtask panel and communication-level line."""
    df = data.copy()
    df["msg_budget_per_agent"] = pd.to_numeric(
        df["msg_budget_per_agent"], errors="coerce"
    )
    makedirs(output_dir, exist_ok=True)

    if "hl_task" not in df:
        df["hl_task"] = df.get("subtask_idx", "")
    metrics = [metric for metric in CONTEXT_EVALUATION_METRICS if metric in df]
    if not metrics:
        return []
    df["hl_task"] = df["hl_task"].apply(
        lambda value: tuple(value) if isinstance(value, (list, tuple)) else value
    )
    subtasks = sorted(
        df["hl_task"].dropna().unique(),
        key=lambda value: str(value),
    )
    comms_levels = sorted(
        df["msg_budget_per_agent"].dropna().unique(),
        key=float,
    )
    if not subtasks:
        subtasks = [("all",)]

    image_paths = []
    for metric in metrics:
        figure, axes = plt.subplots(
            nrows=len(subtasks),
            ncols=1,
            figsize=(7.2, 3.2 * len(subtasks)),
            squeeze=False,
            sharex=True,
        )
        axes = axes[:, 0]
        legend_title = context_sample_count_label(df)

        for axis, subtask in zip(axes, subtasks):
            subtask_df = df[
                df["hl_task"].apply(lambda value, target=subtask: value == target)
            ] if subtasks != [("all",)] else df
            seed_values = (
                sorted(subtask_df["seed"].dropna().unique())
                if "seed" in subtask_df
                else []
            )
            seed_title = ""
            if len(seed_values) == 1:
                seed_title = f" — Seed {int(seed_values[0])}"
            elif len(seed_values) > 1:
                seed_title = " — Seeds " + ", ".join(
                    str(int(seed)) for seed in seed_values
                )
            for comms in comms_levels:
                comms_df = subtask_df[
                    subtask_df["msg_budget_per_agent"] == comms
                ].sort_values("t_env")
                if comms_df.empty:
                    continue
                axis.plot(
                    comms_df["t_env"],
                    comms_df[metric],
                    marker="o",
                    alpha=1.0,
                    label=f"Comms {int(comms)}",
                )
            if metric == "test_task_completed_mean":
                axis.set_ylim(-0.05, 1.05)
            axis.set_ylabel(metric)
            axis.set_title(f"Subtask {subtask}{seed_title}", loc="left")
            axis.grid(True)
            axis.legend(title=legend_title, fontsize="small")

        axes[-1].set_xlabel("t_env")
        title = f"{metric} ({info_str})" if info_str else metric
        figure.suptitle(title)

        image_path = join(output_dir, f"{metric}.png")
        figure.tight_layout()
        figure.savefig(image_path)
        plt.close(figure)
        image_paths.append(image_path)

    return image_paths


def plot_task_completion_by_subtask(
    data: pd.DataFrame,
    output_dir: str,
    info_str: str = "",
) -> list[str]:
    """Plot mean final task-completion rates by subtask and budget."""
    required = {
        "hl_task",
        "msg_budget_per_agent",
        "test_task_completed_mean",
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(
            "Task-completion plot data is missing columns: "
            f"{sorted(missing)}."
        )

    df = data.copy()
    df["hl_task"] = df["hl_task"].apply(
        lambda value: (
            tuple(ast.literal_eval(value))
            if isinstance(value, str)
            else tuple(value)
            if isinstance(value, (list, tuple))
            else value
        )
    )
    df["msg_budget_per_agent"] = pd.to_numeric(
        df["msg_budget_per_agent"],
        errors="coerce",
    )
    df["test_task_completed_mean"] = pd.to_numeric(
        df["test_task_completed_mean"],
        errors="coerce",
    )
    if "test_n_episodes" in df:
        df["test_n_episodes"] = pd.to_numeric(
            df["test_n_episodes"],
            errors="coerce",
        )
    else:
        df["test_n_episodes"] = 1

    makedirs(output_dir, exist_ok=True)
    seeds = sorted(df["seed"].dropna().unique()) if "seed" in df else [None]
    image_paths = []
    for seed in seeds:
        seed_df = df[df["seed"] == seed].copy() if seed is not None else df.copy()
        seed_output_dir = (
            join(output_dir, f"seed_{int(seed)}")
            if seed is not None
            else output_dir
        )
        makedirs(seed_output_dir, exist_ok=True)
        subtasks = sorted(
            seed_df["hl_task"].dropna().unique(),
            key=lambda value: str(value),
        )
        budgets = sorted(
            seed_df["msg_budget_per_agent"].dropna().unique(),
            key=float,
        )
        if not subtasks or not budgets:
            continue

        summary_rows = []
        for subtask in subtasks:
            subtask_df = seed_df[
                seed_df["hl_task"].apply(
                    lambda value, target=subtask: value == target
                )
            ]
            for budget in budgets:
                context_df = subtask_df[
                    subtask_df["msg_budget_per_agent"] == budget
                ]
                rates = context_df["test_task_completed_mean"].to_numpy(
                    dtype=float
                )
                episode_counts = context_df["test_n_episodes"].to_numpy(
                    dtype=float
                )
                valid = np.isfinite(rates) & np.isfinite(episode_counts)
                rates = rates[valid]
                episode_counts = episode_counts[valid]
                if not len(rates):
                    continue
                weights = np.where(episode_counts > 0, episode_counts, 0.0)
                if weights.sum() == 0:
                    weights = np.ones_like(rates)
                mean = float(np.average(rates, weights=weights))
                state_keys = (
                    context_df.loc[valid, "start_state"].map(repr).to_list()
                    if "start_state" in context_df
                    else list(range(len(rates)))
                )
                state_samples = {}
                for state_key, rate, weight in zip(
                    state_keys,
                    rates,
                    episode_counts,
                ):
                    state_samples.setdefault(state_key, []).append(
                        (rate, weight)
                    )
                state_rates = []
                for samples in state_samples.values():
                    state_values = np.asarray(
                        [sample[0] for sample in samples],
                        dtype=float,
                    )
                    state_weights = np.asarray(
                        [sample[1] for sample in samples],
                        dtype=float,
                    )
                    if state_weights.sum() <= 0:
                        state_weights = np.ones_like(state_values)
                    state_rates.append(
                        float(
                            np.average(
                                state_values,
                                weights=state_weights,
                            )
                        )
                    )
                summary_rows.append(
                    {
                        "seed": seed,
                        "hl_task": subtask,
                        "msg_budget_per_agent": float(budget),
                        "n_start_states": len(state_rates),
                        "n_episodes": int(weights.sum()),
                        "test_task_completed_mean": mean,
                        "start_state_min": float(np.min(state_rates)),
                        "start_state_max": float(np.max(state_rates)),
                    }
                )

        if not summary_rows:
            continue
        summary = pd.DataFrame.from_records(summary_rows)
        ncols = min(2, len(subtasks))
        nrows = int(np.ceil(len(subtasks) / ncols))
        figure, axes = plt.subplots(
            nrows=nrows,
            ncols=ncols,
            figsize=(5.2 * ncols, 3.3 * nrows),
            squeeze=False,
            sharey=True,
        )
        positions = np.arange(len(budgets))
        for axis, subtask in zip(axes.flat, subtasks):
            task_summary = summary[
                summary["hl_task"].apply(
                    lambda value, target=subtask: value == target
                )
            ]
            means = []
            lower_errors = []
            upper_errors = []
            for budget in budgets:
                context_summary = task_summary[
                    task_summary["msg_budget_per_agent"] == budget
                ]
                if context_summary.empty:
                    means.append(np.nan)
                    lower_errors.append(np.nan)
                    upper_errors.append(np.nan)
                    continue
                mean = float(
                    context_summary["test_task_completed_mean"].iloc[0]
                )
                means.append(mean)
                lower_errors.append(
                    max(
                        0.0,
                        mean
                        - float(
                            context_summary["start_state_min"].iloc[0]
                        ),
                    )
                )
                upper_errors.append(
                    max(
                        0.0,
                        float(
                            context_summary["start_state_max"].iloc[0]
                        )
                        - mean,
                    )
                )
            axis.errorbar(
                positions,
                means,
                yerr=np.asarray([lower_errors, upper_errors]),
                marker="o",
                linewidth=1.8,
                capsize=4,
            )
            axis.set_xticks(positions, [f"{budget:g}" for budget in budgets])
            axis.set_ylim(-0.05, 1.05)
            axis.set_xlabel("Communication capacity per agent")
            axis.set_ylabel("Mean test task completion rate")
            axis.set_title(
                f"Subtask {subtask[0]} -> {subtask[1]}"
                if isinstance(subtask, tuple) and len(subtask) == 2
                else f"Subtask {subtask}"
            )
            axis.grid(axis="y", alpha=0.3)
        for axis in axes.flat[len(subtasks) :]:
            axis.set_visible(False)
        title = "Per-subtask test completion"
        if info_str:
            title += f" ({info_str})"
        title += "; whiskers show start-state min-max"
        figure.suptitle(
            title
        )
        figure.tight_layout(rect=(0, 0, 1, 0.98))

        csv_path = join(
            seed_output_dir,
            "test_task_completed_mean_by_subtask.csv",
        )
        png_path = join(
            seed_output_dir,
            "test_task_completed_mean_by_subtask.png",
        )
        pdf_path = join(
            seed_output_dir,
            "test_task_completed_mean_by_subtask.pdf",
        )
        summary.to_csv(csv_path, index=False)
        figure.savefig(png_path, dpi=300)
        figure.savefig(pdf_path)
        plt.close(figure)
        image_paths.extend([png_path, pdf_path, csv_path])

    return image_paths


def merge_state_distributions(
    distributions: Sequence[dict],
    weights: Sequence[float],
) -> dict:
    """Merge weighted `{"states","probs"}` distributions."""
    if len(distributions) != len(weights):
        raise ValueError("State distributions and weights must have the same length.")
    total_weight = float(sum(weights))
    if total_weight <= 0:
        weights = [1.0] * len(weights)
        total_weight = float(len(weights))

    state_probabilities: dict[tuple, float] = {}
    for distribution, weight in zip(distributions, weights, strict=True):
        weight = float(weight)
        if not np.isfinite(weight) or weight < 0:
            raise ValueError(
                "State-distribution weights must be finite and non-negative."
            )
        states = distribution.get("states", [])
        probabilities = distribution.get("probs", [])
        if len(states) != len(probabilities):
            raise ValueError("Distribution states and probabilities must align.")
        for state, probability in zip(states, probabilities, strict=True):
            if isinstance(state, (list, tuple)) and all(
                isinstance(item, (list, tuple)) for item in state
            ):
                state_key = tuple(
                    tuple(
                        int(item) if isinstance(item, (int, np.integer)) else item
                        for item in position
                    )
                    for position in state
                )
            elif isinstance(state, (list, tuple)):
                state_key = tuple(
                    int(item) if isinstance(item, (int, np.integer)) else item
                    for item in state
                )
            else:
                state_key = (state,)
            state_probabilities[state_key] = state_probabilities.get(
                state_key, 0.0
            ) + weight * float(probability)

    if not state_probabilities:
        raise ValueError(
            "No successful terminal states available to build the next "
            "subtask's spawn distribution; predecessor subtask(s) never succeeded."
        )

    states = sorted(state_probabilities)
    probabilities = [state_probabilities[state] / total_weight for state in states]
    rendered_states = []
    for state in states:
        rendered_states.append(list(state))
    return {
        "states": rendered_states,
        "probs": probabilities,
    }


def plot_high_level_environment(axis, source_run, map_name: str) -> None:
    """Render high-level navigation states and transitions on an axis."""
    mdp = load_navigation_mdp(source_run.config, logger=None)
    states = mdp.get("states", [])
    transitions = mdp.get("transitions", [])
    if not states or not transitions:
        axis.text(0.5, 0.5, "high-level graph unavailable", ha="center", va="center")
        axis.axis("off")
        return

    levels = {states[0]: 0}
    for _ in states:
        for transition in transitions:
            start = transition["from_state"]
            end = transition["to_state"]
            if start in levels:
                levels[end] = max(levels.get(end, 0), levels[start] + 1)
    positions = {}
    for level in sorted(set(levels.values())):
        level_states = [state for state in levels if levels[state] == level]
        offset = (len(level_states) - 1) / 2
        positions.update(
            {state: (level, offset - index) for index, state in enumerate(level_states)}
        )

    for transition in transitions:
        start = positions.get(transition["from_state"])
        end = positions.get(transition["to_state"])
        if start is not None and end is not None:
            axis.add_patch(
                FancyArrowPatch(
                    start,
                    end,
                    arrowstyle="->",
                    mutation_scale=12,
                    linewidth=1.2,
                    color="0.35",
                    connectionstyle="arc3,rad=0.08",
                )
            )

    goal_states = set(mdp.get("goal_states", []))
    for state, position in positions.items():
        axis.scatter(
            *position,
            s=500,
            color="tab:green" if state in goal_states else "white",
            edgecolor="0.2",
            zorder=2,
        )
        axis.text(*position, state, ha="center", va="center", zorder=3)
    axis.set_title(f"high-level env: {map_name}", fontsize="small")
    axis.set_xlim(-0.5, max(levels.values()) + 0.5)
    axis.set_ylim(
        min(position[1] for position in positions.values()) - 0.7,
        1.0,
    )
    axis.axis("off")


def plot_mixed_initial_distributions(
    data: pd.DataFrame,
    output_dir: str,
) -> list[str]:
    """Plot candidate-induced start-state distributions across synthesis iterations."""
    required = {
        "pg",
        "iteration",
        "state",
        "start_state",
        "probability",
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(
            "Mixed initial-distribution data is missing required columns: "
            f"{sorted(missing)}."
        )
    if data.empty:
        return []

    makedirs(output_dir, exist_ok=True)
    csv_path = join(output_dir, "distributions.csv")
    data = (
        data.groupby(
            ["pg", "iteration", "state", "start_state"],
            as_index=False,
            dropna=False,
        )["probability"]
        .mean()
        .sort_values(["pg", "iteration", "state", "start_state"])
    )
    data.to_csv(csv_path, index=False)

    pg_values = sorted(data["pg"].dropna().unique())
    states = sorted(data["state"].dropna().unique())
    if not pg_values or not states:
        return [csv_path]

    start_states = sorted(data["start_state"].dropna().unique())
    start_labels = {
        start_state: chr(ord("A") + index)
        for index, start_state in enumerate(start_states)
    }
    if len(start_states) > 26:
        start_labels = {
            start_state: f"S{index + 1}"
            for index, start_state in enumerate(start_states)
        }

    image_paths = [csv_path]
    all_positive = data["probability"].to_numpy(dtype=float)
    all_positive = all_positive[all_positive > 0.0]
    if all_positive.size:
        probability_min = float(np.min(all_positive))
        probability_max = float(np.max(all_positive))
    else:
        probability_min, probability_max = 0.0, 1.0
    if np.isclose(probability_min, probability_max):
        probability_min = max(0.0, probability_min - 0.01)
        probability_max = probability_max + 0.01

    for pg in pg_values:
        pg_data = data[data["pg"] == pg]
        figure, axes = plt.subplots(
            nrows=len(states),
            ncols=1,
            figsize=(11.0, 2.2 * len(states)),
            squeeze=False,
            sharex=True,
        )
        for row_index, state in enumerate(states):
            axis = axes[row_index, 0]
            state_data = pg_data[pg_data["state"] == state]
            state_data = state_data.assign(
                start_label=state_data["start_state"].map(start_labels)
            )
            iterations = sorted(state_data["iteration"].dropna().unique())
            labels = [
                start_labels[start_state]
                for start_state in start_states
                if start_state in set(state_data["start_state"])
            ]
            matrix = state_data.pivot_table(
                index="iteration",
                columns="start_label",
                values="probability",
                aggfunc="mean",
                fill_value=0.0,
            )
            matrix = matrix.reindex(index=iterations)
            matrix = matrix.reindex(
                columns=labels,
                fill_value=0.0,
            )
            image = axis.imshow(
                matrix.to_numpy(dtype=float),
                aspect="auto",
                origin="upper",
                vmin=probability_min,
                vmax=probability_max,
                cmap="viridis",
            )
            for row_index, iteration_row in enumerate(matrix.to_numpy(dtype=float)):
                for column_index, probability in enumerate(iteration_row):
                    axis.text(
                        column_index,
                        row_index,
                        f"{probability:.3f}",
                        ha="center",
                        va="center",
                        fontsize="x-small",
                        color=(
                            "white"
                            if probability
                            > (
                                probability_min
                                + 0.55
                                * (probability_max - probability_min)
                            )
                            else "black"
                        ),
                    )
            axis.set_xticks(range(len(matrix.columns)))
            axis.set_xticklabels(matrix.columns)
            axis.set_yticks(range(len(matrix.index)))
            axis.set_yticklabels([str(int(value)) for value in matrix.index])
            axis.set_ylabel("Iteration")
            axis.set_title(f"Source state {state}", loc="left")
        axes[-1, 0].set_xlabel("Start-state combination")
        mapping_text = "  ".join(
            f"{start_labels[start_state]}={start_state}"
            for start_state in start_states
        )
        figure.suptitle(
            f"Mixed start-state distributions, $p_g={float(pg):.2f}$",
            fontsize=14,
            y=0.995,
        )
        figure.text(
            0.5,
            0.01,
            mapping_text,
            ha="center",
            va="bottom",
            fontsize="x-small",
            wrap=True,
        )
        figure.subplots_adjust(bottom=0.18)
        figure.colorbar(
            image,
            ax=axes.ravel().tolist(),
            label="State probability",
            fraction=0.02,
            pad=0.02,
        )
        pg_token = f"{float(pg):.2f}".replace(".", "p")
        png_path = join(output_dir, f"pg_{pg_token}.png")
        pdf_path = join(output_dir, f"pg_{pg_token}.pdf")
        figure.savefig(png_path, dpi=500)
        figure.savefig(pdf_path)
        plt.close(figure)
        image_paths.extend([png_path, pdf_path])
    return image_paths


def plot_pg_iteration_verification(
    data: pd.DataFrame,
    output_dir: str,
) -> list[str]:
    """Plot empirical success and policy cost across synthesis iterations."""
    required = {"pg", "iteration", "empirical_goal_probability", "empirical_cost"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(
            f"Iteration verification data is missing required columns: "
            f"{sorted(missing)}."
        )

    makedirs(output_dir, exist_ok=True)
    data = data.sort_values(["pg", "iteration"])
    csv_path = join(output_dir, "verification.csv")
    data.to_csv(csv_path, index=False)

    figure, axes = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(7.2, 6.4),
        sharex=True,
    )
    for pg, pg_data in data.groupby("pg", sort=True):
        axes[0].plot(
            pg_data["iteration"],
            pg_data["empirical_goal_probability"],
            marker="o",
            label=f"$p_g={float(pg):.2f}$",
        )
        axes[1].plot(
            pg_data["iteration"],
            pg_data["empirical_cost"],
            marker="o",
            label=f"$p_g={float(pg):.2f}$",
        )
    axes[0].axhline(1.0, color="0.75", linestyle="--", linewidth=1)
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].set_ylabel("Empirical success")
    axes[0].set_title("Iterative high-level policy verification")
    axes[0].grid(True)
    axes[0].legend()
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Policy communication cost")
    axes[1].grid(True)
    axes[1].legend()
    figure.tight_layout()

    png_path = join(output_dir, "verification.png")
    pdf_path = join(output_dir, "verification.pdf")
    figure.savefig(png_path, dpi=500)
    figure.savefig(pdf_path)
    plt.close(figure)
    return [png_path, pdf_path, csv_path]


def plot_high_level_policy_by_pg(
    data: pd.DataFrame,
    output_dir: str,
    *,
    pg_values: Sequence[float] | None = None,
) -> list[str]:
    """Plot high-level task-edge probability flow across success targets."""
    required = {"pg", "context_id", "state", "next_state", "occupancy"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(
            "High-level policy data is missing required columns: "
            f"{sorted(missing)}."
        )
    if data.empty:
        return []

    makedirs(output_dir, exist_ok=True)
    policy_data = data.copy()
    policy_data["pg"] = pd.to_numeric(policy_data["pg"], errors="coerce")
    policy_data["state"] = pd.to_numeric(policy_data["state"], errors="coerce")
    policy_data["next_state"] = pd.to_numeric(
        policy_data["next_state"],
        errors="coerce",
    )
    policy_data["occupancy"] = pd.to_numeric(
        policy_data["occupancy"],
        errors="coerce",
    )
    numeric_columns = ["pg", "state", "next_state", "occupancy"]
    if not np.isfinite(policy_data[numeric_columns].to_numpy(dtype=float)).all():
        raise ValueError("High-level policy data contains non-finite values.")
    policy_data = policy_data.sort_values(
        ["context_id", "pg", "state", "next_state"]
    )
    csv_path = join(output_dir, "policy_edge_flows.csv")
    policy_data.to_csv(csv_path, index=False)

    targets = sorted(
        {
            float(value)
            for value in (
                pg_values
                if pg_values is not None
                else policy_data["pg"].unique()
            )
        }
    )
    image_paths = [csv_path]
    contexts = sorted(policy_data["context_id"].astype(str).unique())
    for context_index, context_id in enumerate(contexts):
        context_data = policy_data[
            policy_data["context_id"].astype(str) == context_id
        ]
        edges = sorted(
            {
                (int(row.state), int(row.next_state))
                for row in context_data.itertuples()
            }
        )
        figure, axis = plt.subplots(figsize=(7.2, 4.8))
        for state, next_state in edges:
            edge_data = context_data.loc[
                (context_data["state"] == state)
                & (context_data["next_state"] == next_state)
            ]
            flow_by_target = edge_data.groupby("pg")["occupancy"].mean()
            flow = flow_by_target.reindex(targets)
            axis.plot(
                targets,
                flow.to_numpy(dtype=float),
                marker="o",
                linewidth=2,
                label=f"{state}->{next_state}",
            )

        axis.set_xticks(targets)
        axis.set_ylim(-0.05, 1.05)
        axis.set_xlabel("Target success probability, $p_g$")
        axis.set_ylabel("Probability flow on task edge")
        axis.set_title(f"High-level task policy ({context_id})")
        axis.grid(True)
        axis.legend(title="Task edge", ncol=2)
        figure.tight_layout()

        context_token = (
            context_id.replace("/", "_")
            .replace("\\", "_")
            .replace(" ", "_")
        )
        if not context_token:
            context_token = f"context_{context_index}"
        png_path = join(
            output_dir,
            f"policy_edge_flows_{context_token}.png",
        )
        pdf_path = join(
            output_dir,
            f"policy_edge_flows_{context_token}.pdf",
        )
        figure.savefig(png_path, dpi=500)
        figure.savefig(pdf_path)
        plt.close(figure)
        image_paths.extend([png_path, pdf_path])
    return image_paths


def plot_success_vs_cost_frontier(
    data: pd.DataFrame,
    output_dir: str,
    epsilon_p: float = 0.0,
    *,
    x_label: str = "Target Success Prob., $p_g$",
    y_label: str = "Communication Cost",
) -> list[str]:
    """Plot mission-success versus normalized communication cost."""
    required = {
        "pg",
        "ours_cost",
        "baseline_cost",
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(
            f"Frontier data is missing required columns: {sorted(missing)}."
        )

    makedirs(output_dir, exist_ok=True)
    frontier = data.sort_values("pg").copy()
    epsilon_p = float(epsilon_p)
    infeasible_masks = {}
    if "empirical_goal_probability" in frontier:
        ours_feasible = (
            frontier["empirical_goal_probability"]
            >= frontier["pg"] + epsilon_p - 1e-12
        )
    else:
        ours_feasible = frontier["ours_cost"].notna()
    infeasible_masks["Ours"] = ~ours_feasible
    frontier.loc[~ours_feasible, "ours_cost"] = np.nan

    for label, cost_column, success_column in (
        ("Task Greedy", "task_greedy_cost", "task_greedy_success"),
        ("Comms Greedy", "comms_greedy_cost", "comms_greedy_success"),
    ):
        if cost_column not in frontier:
            continue
        if success_column in frontier:
            feasible = (
                frontier[success_column]
                >= frontier["pg"] + epsilon_p - 1e-12
            )
        else:
            feasible = frontier[cost_column].notna()
        infeasible_masks[label] = ~feasible
        frontier.loc[~feasible, cost_column] = np.nan
    infeasible_masks["Fixed Comms. Baseline"] = (
        frontier["baseline_cost"].isna()
    )
    image_paths = []

    figure, axis = plt.subplots(figsize=(6.4, 4.8))

    def plot_series(
        label: str,
        cost_column: str,
        color: str,
        marker: str,
        *,
        markersize: int = 7,
        alpha: float = 0.9,
        linestyle: str = "-",
    ) -> None:
        if cost_column not in frontier:
            return
        sd_column = f"{cost_column}_sd"
        yerr = None
        if sd_column in frontier:
            yerr = pd.to_numeric(frontier[sd_column], errors="coerce").fillna(0.0)
        axis.errorbar(
            frontier["pg"],
            frontier[cost_column],
            yerr=yerr,
            marker=marker,
            markersize=markersize,
            color=color,
            linewidth=2,
            alpha=alpha,
            linestyle=linestyle,
            capsize=3 if yerr is not None else 0,
            label=label,
        )
        count_column = f"{cost_column}_n"
        if count_column not in frontier:
            return
        text_offset = {
            "Fixed Comms. Baseline": (0, 8),
            "Ours": (-16, 8),
            "Task Greedy": (0, 8),
            "Comms Greedy": (16, -14),
        }.get(label, (0, 8))
        for pg, cost, count in zip(
            frontier["pg"],
            frontier[cost_column],
            frontier[count_column],
            strict=True,
        ):
            if pd.isna(cost) or pd.isna(count):
                continue
            axis.annotate(
                f"n={int(count)}",
                (float(pg), float(cost)),
                xytext=text_offset,
                textcoords="offset points",
                ha="center",
                va="top" if text_offset[1] < 0 else "bottom",
                color=color,
                fontsize=7,
            )

    plot_series(
        "Fixed Comms. Baseline",
        "baseline_cost",
        "darkorange",
        "o",
        markersize=8,
        alpha=0.85,
        linestyle="--",
    )
    plot_series("Ours", "ours_cost", "black", "^")
    plot_series("Task Greedy", "task_greedy_cost", "tab:blue", "s")
    plot_series(
        "Comms Greedy",
        "comms_greedy_cost",
        "tab:green",
        "D",
        linestyle=":",
    )
    pg_values = pd.to_numeric(frontier["pg"], errors="coerce").dropna()
    if not pg_values.empty:
        pg_min = float(pg_values.min())
        pg_max = float(pg_values.max())
        pg_padding = max((pg_max - pg_min) * 0.05, 0.02)
        axis.set_xlim(pg_min - pg_padding, pg_max + pg_padding)
    plotted_cost_columns = [
        column
        for column in (
            "baseline_cost",
            "ours_cost",
            "task_greedy_cost",
            "comms_greedy_cost",
        )
        if column in frontier
    ]
    if not any(frontier[column].notna().any() for column in plotted_cost_columns):
        axis.set_ylim(0, 1)

    annotation_rows = (
        ("Fixed Comms. Baseline", "darkorange", 0.035),
        ("Ours", "black", 0.095),
        ("Task Greedy", "tab:blue", 0.155),
        ("Comms Greedy", "tab:green", 0.215),
    )
    for label, color, y_position in annotation_rows:
        mask = infeasible_masks.get(label)
        if mask is None:
            continue
        for pg in frontier.loc[mask, "pg"]:
            axis.text(
                float(pg),
                y_position,
                "N/A",
                transform=axis.get_xaxis_transform(),
                color=color,
                fontsize=7,
                ha="center",
                va="bottom",
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.8,
                    "pad": 0.5,
                },
            )
    axis.set_xlabel(x_label)
    axis.set_ylabel(y_label)
    axis.grid(True)
    axis.legend()
    figure.text(
        0.5,
        0.035,
        "N/A marks unavailable policies; n labels count contributing seeds.",
        ha="center",
        fontsize=8,
    )
    figure.subplots_adjust(left=0.13, right=0.98, top=0.96, bottom=0.22)

    png_path = join(output_dir, "frontier.png")
    pdf_path = join(output_dir, "frontier.pdf")
    csv_path = join(output_dir, "frontier.csv")
    figure.savefig(png_path, dpi=500)
    figure.savefig(pdf_path)
    plt.close(figure)
    frontier.to_csv(csv_path, index=False)
    image_paths.extend([png_path, pdf_path, csv_path])
    return image_paths


def plot_combined_context_evaluation(
    groups: Sequence[tuple[str, pd.DataFrame, object]],
    output_dir: str,
) -> dict[str, str]:
    """Plot context metrics as vertically stacked task panels."""
    if not groups:
        return {}
    makedirs(output_dir, exist_ok=True)

    image_paths = {}
    for metric in CONTEXT_EVALUATION_METRICS:
        figure, axes = plt.subplots(
            nrows=len(groups),
            ncols=1,
            figsize=(8, max(3.5 * len(groups), 4.0)),
            squeeze=False,
            sharex=True,
        )
        axes = axes[:, 0]

        for axis, (task_label, data, _) in zip(axes, groups):
            budgets = sorted(data["msg_budget_per_agent"].dropna().unique())
            for budget in budgets:
                budget_data = data[data["msg_budget_per_agent"] == budget]
                sample_count = context_sample_count_label(budget_data)
                axis.plot(
                    budget_data["t_env"],
                    budget_data[metric],
                    marker="o",
                    label=f"Comms: {budget} ({sample_count})",
                )

            axis.set_title(task_label, loc="left")
            axis.set_ylabel(metric)
            axis.grid(True)
            if metric == "test_task_completed_mean":
                axis.set_ylim(-0.05, 1.05)
            axis.legend()

        axes[-1].set_xlabel("t_env")
        figure.suptitle(metric)
        figure.tight_layout()
        image_path = join(output_dir, f"comms_eval_combined_{metric}.png")
        figure.savefig(image_path)
        plt.close(figure)
        image_paths[metric] = image_path

    return image_paths
