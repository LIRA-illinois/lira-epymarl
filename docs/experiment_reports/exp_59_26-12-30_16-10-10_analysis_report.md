# Exp59: MAIC-JAX three-agent hierarchical run

**Scope and evaluation coverage:** Exp59 (`exp_59_26-12-30_16-10-10`) trained the shared-across-contexts MAIC-JAX low-level policies for the 3-agent two-hallway merge task, with communication capacities 0, 1, and 2. All three seeds (492060, 229037, 177390) reached approximately 8.0M environment steps for each capacity. Each seed has 16 checkpoint evaluations per capacity across five task edges. Final low-level evaluation covered 61 task/start-state contexts per capacity, with 200 test episodes per context. High-level candidate validation produced six selectable seed/PG candidates across two seeds; each was evaluated on 738 held-out project rollouts.

**Broad takeaways:** Exp59 is an end-to-end JAX run with Exp55 as the intended PyTorch+NumPy baseline. They use the same three-agent two-hallway-merge map, task graph, delay settings, 8M-step budget, and the exact same 61 final-evaluation task/start-state contexts. On those contexts, capacity-1 success is nearly identical (Exp55 32.9%, Exp59 32.6%); capacity 2 is much lower in Exp59 (33.0% vs. 71.7%) and more seed-variable. Seeds are not matched, and rollout batch size, worker count, and final-evaluation episode counts differ, so this is informative but not a strict backend-parity test.

**Post-analysis debugging caveat:** A regression test found that the JAX fused rollout handled finished episodes differently from its stepwise path: it discarded the terminal observation/context immediately and kept the last action through later padding. Because MAIC batch normalization spans the episode batch, these inactive rows can affect still-active policies. The [runner](../../src/runners/jax_vmap_runner.py) was corrected after Exp59, and the [fused/stepwise regression](../../tests/test_jax_vmap_runner.py) now passes. Exp59 itself predates the fix, so the size of its effect is unknown and its results need a rerun before any backend-parity claim.

## Exp55 three-agent two-hallway-merge baseline

Exp55 is the intended PyTorch+NumPy reference. It and Exp59 share the same two-hallway-merge environment and five task transitions. I also compared the `(task edge, start_state)` keys in the final evaluation artifacts: both cover the same 61 contexts. The main settings are:

| Setting | Exp55 PyTorch+NumPy | Exp59 JAX |
|---|---|---|
| Runner / learner | `parallel_shared_memory` / `maic_learner` | `jax_vmap` / `maic_jax_learner` |
| Map / task edges | `2h_merge_project_goal_3_agents`; 0->1, 0->3, 1->2, 3->2, 2->4 | Same |
| Agents / delay | 3 agents; delay probability 0.1; 3 delay-eligible agents | Same |
| Communication capacities | 0, 1, 2 | 0, 1, 2 |
| Training horizon / epsilon anneal / learning rate | 8M / 3M / 5e-5 | Same |
| `batch_size_run` | 40 | 32 |
| Per-capacity policy workers | 1 | 3 |
| Seeds | 126807, 587157, 642993 | 492060, 229037, 177390 |
| Final evaluation | Same 61 contexts; 100 episodes per context | Same 61 contexts; 200 episodes per context |
| High-level search | 5 PG values; 100 calibration and 50 held-out episodes | 11 PG values; 200 calibration and 738 held-out episodes |

The table below gives the mean over the 61 identical contexts for each seed, followed by the mean and sample SD across the three training seeds. Each context gets equal weight; this is not a pooled episode rate. Exp55 contributes 6,100 episodes per seed/capacity and Exp59 contributes 12,200.

| Communication capacity | Exp55 success mean +/- seed SD | Exp59 success mean +/- seed SD |
|---:|---:|---:|
| 0 | 0.0% +/- 0.0 pp | 11.9% +/- 0.1 pp |
| 1 | 32.9% +/- 4.1 pp | 32.6% +/- 12.2 pp |
| 2 | 71.7% +/- 17.7 pp | 33.0% +/- 27.1 pp |

![Checkpoint progress in the same environment and task graph](figures/exp_59_26-12-30_16-10-10_vs_exp55_training.png)

The clearest discrepancy is capacity 2. Exp55 versus Exp59 mean success is 73.5% vs. 19.0% on 0->1, 78.8% vs. 23.6% on 0->3, and 78.0% vs. 11.3% on 1->2; the 3->2 gap is smaller (68.3% vs. 55.3%), while 2->4 is similar (56.7% vs. 60.0%). Exp59's capacity-0 success comes almost entirely from 2->4; Exp55 had no capacity-0 completions in its final evaluation. At capacity 1, the overall context-weighted means are almost equal, though Exp59's seed-to-seed spread is larger. The plot shows checkpoint task-completion means (50 episodes per transition) with SD across training seeds; the endpoint can differ from the final-context table because the latter evaluates more episodes and 61 contexts.

This is a meaningful same-environment comparison, but not a fully paired parity experiment: seeds are independent rather than matched, `batch_size_run` differs, and the number of per-capacity policy workers differs. The final evaluation episode counts also differ. High-level search results should be compared especially cautiously because the PG grids and calibration/held-out sample sizes are not the same.

## JAX low-level results

The JAX checkpoint CSVs show that all nine seed/capacity runs reached the requested horizon (about 8M each; 24M low-level steps per seed across the three capacities). The final success rates below average start-state contexts within each seed and then report the mean and sample SD across the three seeds. Context counts differ by task and are shown in the column labels.

| Capacity | 0->1 (20 contexts) | 0->3 (20) | 1->2 (1) | 3->2 (10) | 2->4 (10) |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.000 +/- 0.000 | 0.000 +/- 0.000 | 0.000 +/- 0.000 | 0.0002 +/- 0.0003 | 0.728 +/- 0.005 |
| 1 | 0.111 +/- 0.112 | 0.218 +/- 0.244 | 0.535 +/- 0.168 | 0.540 +/- 0.044 | 0.738 +/- 0.017 |
| 2 | 0.190 +/- 0.257 | 0.236 +/- 0.376 | 0.113 +/- 0.188 | 0.553 +/- 0.223 | 0.600 +/- 0.191 |

![Exp55 and Exp59 final success by task and communication capacity on the same contexts](figures/exp_59_26-12-30_16-10-10_vs_exp55_final_context.png)

The clearest positive result is that capacity 1 supports substantial success on the later edges (1->2, 3->2, 2->4), while capacity 2 can help the initial edges in some seeds. The effect is not monotonic in capacity: capacity 2 has lower mean success than capacity 1 on 1->2 and 2->4, and its initial-edge results vary sharply across seeds. At capacity 0, the strong 2->4 result does not compensate for near-zero success on the preceding edges. These edge-level numbers therefore do not imply high end-to-end project success.

## High-level policy and held-out project evaluation

The synthesis search considered 11 requested PG values (0.0 through 1.0 in 0.1 increments) for each seed. It returned candidates for only six of the 33 seed/PG pairs: four for seed 229037 (PG 0.0-0.3), two for seed 177390 (PG 0.0-0.1), and none for seed 492060. No candidate was found at PG >= 0.4 for any seed.

For each selected candidate, I recomputed project-level success from the saved held-out episode records, counting each `episode_index` once because the file contains one row per visited subtask in a project rollout. The intervals below are pointwise 95% Wilson intervals over 738 held-out project rollouts per candidate. “Frontier estimate” is the calibration/model estimate, not the held-out result. Observed communication cost is the mean sum of selected capacities across visited subtasks in one project rollout.

| Seed | Requested PG | Frontier estimate | Held-out successes / 738 | Held-out project success (95% interval) | Mean summed capacity / project |
|---:|---:|---:|---:|---:|---:|
| 229037 | 0.0 | 0.05 | 40 / 738 | 5.4% (4.0%-7.3%) | 0.47 |
| 229037 | 0.1 | 0.15 | 87 / 738 | 11.8% (9.7%-14.3%) | 1.18 |
| 229037 | 0.2 | 0.25 | 162 / 738 | 22.0% (19.1%-25.1%) | 1.96 |
| 229037 | 0.3 | 0.35 | 222 / 738 | 30.1% (26.9%-33.5%) | 2.83 |
| 177390 | 0.0 | 0.05 | 1 / 738 | 0.1% (0.02%-0.8%) | 0.20 |
| 177390 | 0.1 | 0.15 | 17 / 738 | 2.3% (1.4%-3.7%) | 0.78 |
| 492060 | - | - | No candidate | Not evaluated | - |

![Calibration estimates, independent held-out success, and communication cost](figures/exp_59_26-12-30_16-10-10_jax_high_level_heldout.png)

This is the main paper-level caution. The seed 229037 candidates achieve success near their requested PG thresholds, but seed 177390's PG 0.1 candidate achieves only 2.3% held-out project success, and seed 492060 has no candidate at all. The within-candidate intervals are useful for describing each held-out evaluation; they do not replace replication across training seeds. With only two seeds producing candidates and large between-seed differences, the current result does not show reliable high-level performance.

There are also two logging/interpretation traps:

- The W&B `high_level_tables/held_out` table records `empirical_goal_probability` from the frontier row while labeling the row with 738 episodes. It is not the measured held-out success. This is visible in [`unified_hierarchical_runner.py`](../../src/simulation/unified_hierarchical_runner.py#L3881-L3894); use the candidate-specific `held_out_episode_results.csv` files for actual outcomes.
- The final context CSV's `test_return_mean` is explicitly assigned the task success rate, with `test_return_std=0`, rather than the environment return ([same runner](../../src/simulation/unified_hierarchical_runner.py#L2434-L2439)). The final low-level table above therefore uses `test_task_completed_mean`. The Exp55-vs-Exp59 checkpoint plot also uses `test_task_completed_mean`.

The reward configuration is shaped: `per_step_arrival_group_size` returns the square of the number of agents arriving on a step divided by the square of the team size ([environment implementation](../../submodules/gym-multigrid/gym_multigrid/envs/team_navigation.py#L1117-L1127)). With three agents, one or two arrivals can produce positive reward (1/9 or 4/9) without completing the full team task. This makes plausible-looking reward curves compatible with low task-completion and project-success rates.

## Paper-readiness assessment

The defensible conclusion is that the JAX implementation completed a full three-seed, three-capacity training and evaluation workflow, and learned useful but uneven low-level behaviors. It is not yet evidence of training parity with PyTorch/NumPy, nor of robust project-level success. For a paper, I would present this as an implementation/pipeline validation or exploratory result, not as the main efficacy comparison.

Before making a strict backend-parity claim:

1. Rerun paired PyTorch+NumPy and JAX seeds with the same collection batch, per-capacity worker count, and final-evaluation episode count. Exp55 already matches the environment, task graph, delay eligibility, training horizon, and exact final contexts, but its seeds and those execution/evaluation settings differ.
2. Keep the high-level held-out rollout records as the source of truth and correct the W&B held-out summary logging so its probability field reflects those actual rollouts.
3. Investigate the capacity-2 drop and seed sensitivity (especially seed 492060) before simply extending training. The current final results show that more communication does not uniformly improve every edge.

## Data sources, caveats, and artifacts

The comparison uses local Exp55 W&B exports and Exp59 hierarchical-run artifacts. Exp55 and Exp59 final evaluations use the same 61 `(task, start_state)` contexts; the comparison CSVs retain per-seed estimates and summary statistics. The run-level JAX W&B summary shows `t_env=0` after synthesis; per-budget checkpoint CSVs are the source used to verify the 8M training coverage.

- [Exp55 reference analysis](exp_55_26-12-18_13-50-25_analysis_report.md)
- [Exp55/Exp59 comparison settings](data/exp_59_26-12-30_16-10-10/comparison_run_settings.csv)
- [Exp55 final context evaluations](data/exp_55_26-12-18_13-50-25/final_context_evaluation.csv)
- [Exp55 checkpoint evaluation history](data/exp_55_26-12-18_13-50-25/policy_evaluation_history.csv)
- [Exp55 training progress by seed and budget](data/exp_55_26-12-18_13-50-25/training_progress.csv)
- [Exp55/Exp59 checkpoint macro data](data/exp_59_26-12-30_16-10-10/exp55_exp59_macro_checkpoint_curves.csv)
- [Exp55/Exp59 final context by seed and budget](data/exp_59_26-12-30_16-10-10/exp55_exp59_final_context_by_seed_budget.csv)
- [Exp55/Exp59 final context summary](data/exp_59_26-12-30_16-10-10/exp55_exp59_final_context_summary.csv)
- [Exp55/Exp59 final context by task](data/exp_59_26-12-30_16-10-10/exp55_exp59_final_task_summary.csv)
- [JAX training checkpoint evaluations, all seeds](data/exp_59_26-12-30_16-10-10/jax_training_checkpoint_eval_all_seeds.csv)
- [JAX final context evaluations, all seeds](data/exp_59_26-12-30_16-10-10/jax_final_context_eval_all_seeds.csv)
- [Final task success by seed, budget, and task](data/exp_59_26-12-30_16-10-10/jax_final_success_by_seed_budget_task.csv)
- [Across-seed final task success summary](data/exp_59_26-12-30_16-10-10/jax_final_success_summary_budget_task.csv)
- [Calibration/frontier model estimates](data/exp_59_26-12-30_16-10-10/jax_high_level_frontier_model_estimates.csv)
- [Deduplicated held-out project rollouts](data/exp_59_26-12-30_16-10-10/jax_held_out_project_episodes.csv)
- [Held-out project success and cost summary](data/exp_59_26-12-30_16-10-10/jax_held_out_project_summary.csv)
- Experiment configs: [Exp55](../../experiments/exp_55/exp_config.yaml), [Exp59](../../experiments/exp_59/exp_config.yaml)
