# Exp55 completed-run analysis: `exp_55_26-12-18_13-50-25`

**Updated after run completion.** This report replaces the earlier incomplete-run snapshot. The three W&B runs are now marked `finished`, and the refreshed histories and evaluation tables contain results for all three message budgets.

## Scope and evaluation coverage

Exp55 trains on the `upper-goals-left` map with three agents, `n_agents_delay=3`, and `team_delay_prob=0.1`. It compares per-agent message budgets 0, 1, and 2, using three seeds (126807, 587157, 642993) and a target of 8 million environment steps per budget. Training uses batch size 40, a 3 million-step epsilon anneal, and a near-goal-start curriculum scheduled from 20% to 5%.

The refreshed data covers:

- **Training and checkpoint evaluations:** 9 seed-budget training runs, each reaching approximately 8M steps; 16 evaluations per seed-budget (144 records total), with 250 episodes per checkpoint: 50 episodes for each of five task transitions.
- **Final full-start context evaluation:** 61 contexts per seed-budget, 100 episodes per context (6,100 per seed-budget; 54,900 total). The context counts are 20 for 0 -> 1, 20 for 0 -> 3, 1 for 1 -> 2, 10 for 2 -> 4, and 10 for 3 -> 2.
- **High-level frontier and held-out evaluation:** five `pg` settings (0, 0.1, 0.25, 0.4, 0.5) per seed. Twelve of the 15 settings were certified; those certified settings have 50 held-out episodes each.

<img src="figures/exp_55_26-12-18_13-50-25_environment_subtasks.png" alt="Native environment renders for all five Exp55 subtasks" width="800">

Each panel shows one configured task transition, rendered directly from the navigation environment using a seeded example from that task's configured start distribution. Orange squares are agents, gold squares are goals, and the dark red strip marks the lower-route failure region.

<img src="figures/exp_55_26-12-18_13-50-25_environment_task_graph_tikz.png" alt="TikZ schematic of the Exp55 map and task graph" width="800">

The schematic is retained with editable [TikZ source](figures/exp_55_26-12-18_13-50-25_environment_subtasks.tex) for reuse in the paper.

## Main findings

1. **The sweep completed across all three budgets.** Every seed-budget policy reached approximately the 8M-step target. All three W&B runs finished, with reported run runtimes of 155.8-160.3 hours per seed across its sequential budget runs and associated evaluations.
2. **More communication coincided with higher final greedy success.** Equal-weighted across the five task transitions, budget 0 scored 0% for all seeds; budget 1 averaged 46.5% (seed range 42.0-49.6%, sample SD 4.0 percentage points); budget 2 averaged 75.7% (63.6-83.2%, SD 10.6 points). This is a descriptive three-seed comparison, not a population-level estimate.
3. **The full-context results show the same overall ordering but substantial seed variation at budget 2.** Context-weighted completion averaged 0.0%, 32.9%, and 71.7% at budgets 0, 1, and 2. Budget-2 seed averages range from 51.2% to 82.5%.
4. **The per-task benefit is not uniform.** Budget 2 improved the seed-averaged final checkpoint score on four transitions versus budget 1, but declined on 2 -> 4 (51.3% versus 59.3%). That task also has a large seed spread at budget 2.
5. **The high-level synthesis outputs are now present.** Twelve of 15 settings are marked certified. Seed 587157 has certified settings at `pg=0` and `pg=0.1`, but settings at 0.25, 0.4, and 0.5 are marked infeasible by the synthesis procedure. Across certified settings, mean held-out project success rises from 0.050 at `pg=0` to 0.550 at `pg=0.5`, while mean expected communication cost rises from 0.093 to 0.882; the latter three averages use two certified seeds.

## Training completion and checkpoint learning

All seed-budget policies reached the 8M-step target to within about 0.1%; the last logged training step ranges from 7,993,944 to 8,000,564. Each seed's run covered the three budgets sequentially, so the runtime is not a per-budget measurement.

| Seed | W&B run | State | Runtime (hours) | Final steps, budgets 0 / 1 / 2 |
|---:|---|---|---:|---|
| 126807 | [`h8zfe0e5`](https://wandb.ai/jheglun2-phd-projects/comm_experiments/runs/h8zfe0e5) | finished | 158.0 | 7,999,876 / 7,993,944 / 7,994,533 |
| 587157 | [`racw7fjp`](https://wandb.ai/jheglun2-phd-projects/comm_experiments/runs/racw7fjp) | finished | 155.8 | 8,000,564 / 7,994,447 / 7,999,279 |
| 642993 | [`l7fidqrh`](https://wandb.ai/jheglun2-phd-projects/comm_experiments/runs/l7fidqrh) | finished | 160.3 | 7,997,633 / 7,998,738 / 7,997,238 |

Final greedy checkpoint success is calculated from 50 episodes per task (250 episodes per seed-budget), giving equal weight to all five transitions.

| Budget | Seed 126807 | Seed 587157 | Seed 642993 | Mean +/- sample SD |
|---:|---:|---:|---:|---:|
| 0 | 0.0% | 0.0% | 0.0% | 0.0% +/- 0.0 pp |
| 1 | 42.0% | 49.6% | 48.0% | 46.5% +/- 4.0 pp |
| 2 | 83.2% | 63.6% | 80.4% | 75.7% +/- 10.6 pp |

The checkpoint curves show that budgets 1 and 2 improve substantially over training, while budget 0 ends at zero task completion for all three seeds. Budget 2 reaches strong final performance but varies more between seeds.

<img src="figures/exp_55_26-12-18_13-50-25_training_coverage.png" alt="Training completion by seed and budget" width="800">

<img src="figures/exp_55_26-12-18_13-50-25_policy_evaluation.png" alt="Checkpoint evaluation history" width="800">

### Final checkpoint results by task

Values below are means across the three seeds. The +/- values are sample standard deviations across seeds, in percentage points.

| Task transition | Budget 0 | Budget 1 | Budget 2 |
|---|---:|---:|---:|
| 0 -> 1 | 0.0% | 21.3% +/- 11.0 pp | 80.7% +/- 15.3 pp |
| 0 -> 3 | 0.0% | 37.3% +/- 20.0 pp | 80.7% +/- 3.1 pp |
| 1 -> 2 | 0.0% | 58.0% +/- 18.3 pp | 86.0% +/- 12.2 pp |
| 2 -> 4 | 0.0% | 59.3% +/- 15.1 pp | 51.3% +/- 29.1 pp |
| 3 -> 2 | 0.0% | 56.7% +/- 5.0 pp | 80.0% +/- 13.9 pp |

The 2 -> 4 result is a notable exception to the overall budget trend: budget 2 has lower mean completion than budget 1, driven in part by seed 587157's 28% score. Each per-seed task estimate is based on 50 episodes, so small percentage differences should not be overinterpreted.

<img src="figures/exp_55_26-12-18_13-50-25_last_test_by_task.png" alt="Final checkpoint completion by task and seed" width="800">

## Full-start context evaluation

Each seed-budget pair was tested on the same 61 full-start contexts, with 100 episodes per context. The table shows the unweighted average across those 61 per-context success rates; each context has equal episode count. This context-weighted aggregate is not the same estimand as the checkpoint test above, which weights the five tasks equally.

| Seed | Budget 0 | Budget 1 | Budget 2 |
|---:|---:|---:|---:|
| 126807 | 0.0% | 28.4% | 81.3% |
| 587157 | 0.0% | 36.5% | 51.2% |
| 642993 | 0.0% | 33.8% | 82.5% |
| **Mean across seeds** | **0.0%** | **32.9%** | **71.7%** |

The context distribution is uneven by task: 0 -> 1 and 0 -> 3 each have 20 contexts, 2 -> 4 and 3 -> 2 each have 10, and 1 -> 2 has only one. The single-context 1 -> 2 result is therefore not broad coverage of that transition's starting-state space. See the task-level checkpoint evaluation for a balanced five-task comparison.

<img src="figures/exp_55_26-12-18_13-50-25_final_context_success.png" alt="Final full-start success across contexts" width="800">

## High-level frontier and held-out results

The W&B frontier marks 12 of 15 seed-`pg` settings as `certified`; three settings for seed 587157 (`pg` 0.25, 0.4, 0.5) are `infeasible`. The table shows each certified setting's saved `project_success_probability` and `empirical_cost`. Project success is measured on held-out episodes; communication cost is the synthesized policy's expected cost propagated from the calibrated task-edge estimates, not a held-out episode mean. Infeasible entries have no held-out success estimate.

| `pg` | Seed 126807: success / cost | Seed 587157: success / cost | Seed 642993: success / cost |
|---:|---:|---:|---:|
| 0.00 | 0.050 / 0.075 | 0.050 / 0.128 | 0.050 / 0.075 |
| 0.10 | 0.150 / 0.224 | 0.214 / 0.420 | 0.150 / 0.224 |
| 0.25 | 0.300 / 0.447 | infeasible | 0.300 / 0.449 |
| 0.40 | 0.450 / 0.671 | infeasible | 0.450 / 0.673 |
| 0.50 | 0.550 / 0.941 | infeasible | 0.550 / 0.823 |

Each certified setting's success estimate uses 50 held-out episodes; neither these estimates nor the synthesized expected costs guarantee future performance. `candidate_count=10` in the frontier data is a synthesis-output count, not the held-out episode count. An `infeasible` status is the procedure's result for that seed and setting; it does not establish that no feasible policy exists by another method.

<img src="figures/exp_55_26-12-18_13-50-25_high_level_frontier.png" alt="High-level frontier outcomes" width="800">

The W&B exports provide high-level verification metrics and frontier evaluations, but not saved `task_policy` or `comms_budget_policy` action-probability arrays. The plots below therefore show project-level policy verification and performance, not per-transition action distributions.

<img src="figures/exp_55_26-12-18_13-50-25_high_level_policy_iterations.png" alt="High-level policy verification averaged across available seeds" width="800">

The iteration curves show the mean empirical success and communication cost with sample-SD bands. The bottom panel shows how many available seeds were certified at each iteration. There are three seed traces for `pg=0` and `pg=0.1`, and two for `pg=0.25`, `0.4`, and `0.5`; seed 587157 had no candidate iterations for the latter settings. Iteration metrics include returned candidates even at iterations marked uncertified, with certification counts shown separately.

<img src="figures/exp_55_26-12-18_13-50-25_high_level_policy_mean_frontier.png" alt="Mean high-level policy communication cost versus target probability" width="800">

The plot uses `pg` on the x-axis and expected policy communication cost on the y-axis. Points and sample-SD error bars aggregate certified seeds; `n` labels the number of seeds in each mean. The current experiment sampled only `pg=0`, `0.1`, `0.25`, `0.4`, and `0.5`. Filling in 0.2, 0.3, and 0.6-1.0 requires re-synthesizing policies at those thresholds; the W&B exports do not include the statewise calibration outcomes needed to do that. The success estimates in the table below use 50 held-out episodes per certified setting.

| `pg` | Certified seeds | Held-out success, mean +/- SD | Policy expected communication cost, mean +/- SD |
|---:|---:|---:|---:|
| 0.00 | 3 / 3 | 0.050 +/- 0.000 | 0.093 +/- 0.031 |
| 0.10 | 3 / 3 | 0.171 +/- 0.037 | 0.289 +/- 0.113 |
| 0.25 | 2 / 3 | 0.300 +/- 0.000 | 0.448 +/- 0.001 |
| 0.40 | 2 / 3 | 0.450 +/- 0.000 | 0.672 +/- 0.002 |
| 0.50 | 2 / 3 | 0.550 +/- 0.000 | 0.882 +/- 0.084 |

## Policy cost comparison by target

The figure compares the synthesized policy with three baselines. Fixed Comms selects the lowest-cost constant budget among 0, 1, and 2 that meets the target. Task Greedy and Comms Greedy are evaluated at each target and shown only when their calibrated success estimate meets `pg + epsilon_p` (`epsilon_p=0.05`). Points show means across eligible seeds, error bars show sample SD, and `n` labels give the number of eligible seeds. Costs are normalized by the five task edges and propagated from calibration results; they are not held-out episode communication-cost averages. A missing point means no eligible policy was available at that target.

<img src="figures/exp_55_26-12-18_13-50-25_high_level_policy_cost_comparison.png" alt="High-level expected communication cost by target for the synthesized policy, fixed communication, task-greedy, and communication-greedy baselines" width="800">

The synthesized policy has lower mean expected cost than the feasible baselines at each sampled target. Targets with no eligible policy are labeled `N/A`; at `pg=0`, Comms Greedy does not meet the minimum success threshold. At `pg=0.25` and above, the reported means include two seeds because seed 587157's synthesis was infeasible.

## Caveats and data provenance

- The experiment uses three seeds on one map/task setup. Seed variation is especially visible for budget 2 and for task 2 -> 4; treat the aggregates as descriptive.
- High-level means for `pg` 0.25, 0.4, and 0.5 exclude seed 587157 because synthesis marked those settings infeasible; they are based on two certified seeds, not three.
- Checkpoint evaluation uses 50 episodes per task, while context evaluation uses 100 episodes at each of an unequal number of contexts. Their overall rates therefore have different task weighting and should not be compared as if calculated from the same sample.
- The final context set contains only one context for 1 -> 2. Context-level generalization for that transition is poorly sampled.
- The per-seed W&B runtime covers sequential budget runs and associated work; per-budget wall-clock runtimes and hardware-utilization data are not reported here.
- This refresh uses the completed W&B run histories and tables. The local hierarchical artifact bundle was absent, and replay videos were not inspected for this report.

### Data and source files

- [Training progress](data/exp_55_26-12-18_13-50-25/training_progress.csv)
- [Checkpoint evaluation history](data/exp_55_26-12-18_13-50-25/policy_evaluation_history.csv)
- [Final checkpoint result by task](data/exp_55_26-12-18_13-50-25/latest_test_by_task.csv)
- [Full-start context evaluation](data/exp_55_26-12-18_13-50-25/final_context_evaluation.csv)
- [High-level frontier](data/exp_55_26-12-18_13-50-25/high_level_frontier.csv)
- [High-level held-out outcomes](data/exp_55_26-12-18_13-50-25/high_level_held_out.csv)
- [High-level synthesis iterations by seed](data/exp_55_26-12-18_13-50-25/high_level_pg_iterations.csv)
- [High-level iteration means and certification counts](data/exp_55_26-12-18_13-50-25/high_level_policy_iteration_summary.csv)
- [High-level held-out seed averages](data/exp_55_26-12-18_13-50-25/high_level_policy_seed_summary.csv)
- [High-level policy cost comparison summary](data/exp_55_26-12-18_13-50-25/high_level_policy_cost_comparison_summary.csv)
- [Downloaded W&B table files](data/exp_55_26-12-18_13-50-25/latest_wandb_tables/)

The W&B run pages are linked in the completion table above. The experiment configuration and launch command are also available in [`exp_config.yaml`](../../experiments/exp_55/exp_config.yaml) and [`job_lab_exp_55_26-12-18_13-50-25.txt`](../../experiments/exp_55/jobs/job_lab_exp_55_26-12-18_13-50-25.txt).
