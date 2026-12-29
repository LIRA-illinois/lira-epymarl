# Exp57 analysis report: `exp_57_26-12-22_23-03-33`

## Scope and evaluation coverage

This report covers three completed W&B seed runs: `236445`, `332420`, and `503615`. It uses the exported low-level checkpoint and final evaluations, training-context samples, high-level frontier and rollout rows, plus W&B run configurations and summary metrics.

- **Final low-level evaluation:** 3 seeds x 3 communication budgets x 5 task transitions x 100 episodes = 4,500 episodes. Each seed/budget/task row uses one configured full-start state.
- **Checkpoint evaluation:** 3 seeds x 3 budgets x 10 checkpoints x 5 task transitions x 50 episodes = 22,500 episodes, from about 0.5M through 5M environment steps.
- **Training curriculum:** 900 context-sample rows and 90 seed/budget/window summaries across ten half-million-step windows.
- **High-level evaluation:** 15 seed/`pg` settings were attempted; 6 were certified and 9 were marked infeasible by the bounded procedure. The route-rollout summary contains 50 project rollouts for each of the 6 certified policies.

All three W&B runs finished near 5M steps. W&B reports runtimes of 42.5-44.7 hours. The run names are dated Dec 22, while W&B records them as created on Dec 25. Because the recorded config uses offline W&B mode, the later W&B creation time is consistent with a subsequent sync.

## Broad takeaways

- **The run includes the intended communication-budget sweep.** Across the 4,500 final task episodes, mean completion was 20.0% at budget 0, 41.7% at budget 1, and 42.3% at budget 2. Budgets 1 and 2 are nearly tied overall; task- and seed-level variation is large, so this is not a uniform or monotonic benefit from more communication.
- **Seed variation changes which budget looks best.** Budget 1 is strongest for seed `236445`; budget 2 is strongest for seeds `332420` and `503615`. For seed `503615`, budget 1 is worse than budget 0. The three-seed mean alone hides these reversals.
- **The training curriculum was realized close to its schedule, but delay eligibility was not configured as three agents.** The W&B config omits `n_agents_delay`; the environment default is 1. Thus the run used a 10% team-delay probability with one delay-eligible agent per episode, not three.
- **High-level synthesis found useful but seed-sensitive candidates.** Six of 15 `pg` settings were certified, all at `pg <= 0.25`. Route tests show success/cost trade-offs, but only 50 project rollouts per candidate and few certified seeds do not establish a stable frontier.
- **No resource-utilization conclusion is possible from the available telemetry.** W&B summary and sampled history exposed no system/GPU/memory/CPU metrics. Replay videos are present in W&B, but they were not individually reviewed for this analysis.

## Experiment setup

| Item | Recorded setting |
|---|---|
| Seeds | 236445, 332420, 503615 |
| Environment and map | Three-agent `team-nav-v0`; `3ga_1r_long_hall` |
| Task transitions | `0 -> 1`, `0 -> 2`, `1 -> 3`, `2 -> 3`, `3 -> 4` |
| Communication | Hard top-k; budgets 0, 1, and 2 per agent |
| Training | 5M environment steps per budget; epsilon annealed over 2.5M; `batch_size_run=25` |
| Delay | `team_delay_prob=0.1`; `n_agents_delay` omitted, so `TeamNavigation` used its default of 1 |
| Training starts | Near-goal start probability annealed from 0.20 to 0.05; full-start evaluation |
| High-level search | Shared across contexts; `pg` values 0, 0.1, 0.25, 0.4, 0.5; bounded to 10 iterations |
| W&B | `use_cuda=true` in config; this is not utilization evidence |

The map uses long full-start paths of about 10-11 moves, with near-goal starts mixed into training. The map and task layout are shown below.

![Exp57 long-hall map and task transitions](assets/exp57_long_hall_subtasks.png)

The actual W&B configuration is preserved in [run metadata](data/exp_57_26-12-22_23-03-33/wandb_run_metadata.json). The environment constructor default is visible in [`team_navigation.py`](../../submodules/gym-multigrid/gym_multigrid/envs/team_navigation.py).

## Training-start curriculum

Across the 90 seed/budget/window summaries, observed near-goal start fractions stayed within 0.55 percentage points of the scheduled probability. The sample-weighted pooled share varies slightly by budget because the number of sampled starts differs by window.

| Budget | Near-goal starts | Full starts | Pooled near-goal share |
|---:|---:|---:|---:|
| 0 | 91,421 | 686,779 | 11.75% |
| 1 | 91,249 | 671,501 | 11.96% |
| 2 | 85,115 | 605,085 | 12.33% |

![Observed training start mix and scheduled curriculum](assets/exp_57_26-12-22_23-03-33_curriculum.png)

Checkpoint evaluation remained full-start: `test_near_goal_start_mean` is zero throughout the checkpoint export. Delays were present in those tests (`test_episode_had_delay_mean` ranged from 0.52 to 1.00), so the reported evaluations were not delay-free.

## Final low-level policy evaluation

Each final seed/budget mean below averages five transition-specific tests of 100 episodes each. The standard deviation is across the three seed means, in percentage points; it is descriptive, not a confidence interval.

| Budget | Seed 236445 | Seed 332420 | Seed 503615 | Mean +/- seed SD | Completed episodes |
|---:|---:|---:|---:|---:|---:|
| 0 | 6.8% | 18.6% | 34.6% | 20.0% +/- 14.0 pp | 300 / 1,500 |
| 1 | 66.4% | 35.2% | 23.6% | 41.7% +/- 22.1 pp | 626 / 1,500 |
| 2 | 33.2% | 40.6% | 53.2% | 42.3% +/- 10.1 pp | 635 / 1,500 |

![Final completion by task, budget, and seed](assets/exp_57_26-12-22_23-03-33_final_by_task_budget.png)

The task averages show where the pooled result comes from:

| Task | Budget 0 | Budget 1 | Budget 2 |
|---|---:|---:|---:|
| `0 -> 1` | 23.7% +/- 15.4 pp | 33.7% +/- 32.7 pp | 45.3% +/- 29.3 pp |
| `0 -> 2` | 16.0% +/- 18.3 pp | 51.7% +/- 30.9 pp | 24.0% +/- 28.2 pp |
| `1 -> 3` | 26.3% +/- 22.9 pp | 42.0% +/- 28.4 pp | 48.3% +/- 16.4 pp |
| `2 -> 3` | 21.0% +/- 18.4 pp | 42.3% +/- 26.7 pp | 47.0% +/- 17.5 pp |
| `3 -> 4` | 13.0% +/- 16.1 pp | 39.0% +/- 29.7 pp | 47.0% +/- 26.5 pp |

Budget 2 has a higher mean than budget 1 on four transitions, but budget 1 is much better on `0 -> 2`. The seed-level table also shows substantial interaction: for example, seed `236445` reaches 66.4% at budget 1 but 33.2% at budget 2, while seed `503615` reaches 23.6% at budget 1 and 53.2% at budget 2. The overall ordering should therefore be treated as suggestive, not a universal per-task effect.

The final-evaluation CSV contains one spatial start state per task, repeated for 100 episodes. The repeated episodes measure stochastic outcomes from those states, not robustness across many start locations. Also, `test_return_std` is 0 and `test_ep_length_mean` is 15 in every final row despite mixed completion rates and a 30-step episode cap. This report uses `test_task_completed_mean` as the primary outcome and does not interpret return or episode length as independent evidence.

Underlying counts are in [final context evaluation](data/exp_57_26-12-22_23-03-33/final_context_evaluation.csv), [per-seed/budget completion](data/exp_57_26-12-22_23-03-33/final_by_seed_budget.csv), and [task-by-budget summary](data/exp_57_26-12-22_23-03-33/final_task_by_budget.csv).

## Checkpoint progression

The ten checkpoint tests used 50 episodes per task and seed/budget. The final checkpoint means across the five task transitions are:

| Seed | Budget 0 | Budget 1 | Budget 2 |
|---:|---:|---:|---:|
| 236445 | 5.2% | 64.0% | 26.8% |
| 332420 | 22.8% | 40.8% | 44.4% |
| 503615 | 36.0% | 24.4% | 52.8% |

![Checkpoint task completion over training](assets/exp_57_26-12-22_23-03-33_checkpoint_curves.png)

These are greedy checkpoint evaluations, distinct from exploratory training-window statistics. The last checkpoint values are broadly consistent with the separate 100-episode final tests, but budget rankings still vary by seed and task. W&B's final per-budget summary metrics match the last checkpoint evaluation export.

## High-level frontier and budget policies

The bounded synthesis procedure certified 6 of 15 seed/`pg` settings. Certification counts were 3/3 at `pg=0`, 2/3 at `pg=0.1`, 1/3 at `pg=0.25`, and 0/3 at `pg=0.4` or `0.5`.

| Seed | `pg` | Held-out goal probability | Frontier cost | Baseline cost | Relative cost saving |
|---:|---:|---:|---:|---:|---:|
| 236445 | 0.00 | 0.050 | 0.0351 | 0.4251 | 91.7% |
| 236445 | 0.10 | 0.150 | 0.1053 | 0.4251 | 75.2% |
| 236445 | 0.25 | 0.300 | 0.3915 | 0.4251 | 7.9% |
| 332420 | 0.00 | 0.050 | 0.1554 | 0.5923 | 73.8% |
| 503615 | 0.00 | 0.091 | 0.0490 | 0.7377 | 93.4% |
| 503615 | 0.10 | 0.150 | 0.2263 | 0.7377 | 69.3% |

![High-level frontier status and certified candidate metrics](assets/exp_57_26-12-22_23-03-33_high_level_frontier.png)

The certified budget policies do use the 0/1/2 action space, but their average choices differ by seed and `pg`. Averaged over the five task edges, the budget-0/1/2 probabilities are: seed `236445`, `pg=0` or `0.1`: 0.60/0.40/0.00; seed `236445`, `pg=0.25`: 0.40/0.60/0.00; seed `332420`, `pg=0`: 0.20/0.40/0.40; seed `503615`, `pg=0`: 0.60/0.00/0.40; seed `503615`, `pg=0.1`: 0.60/0.20/0.20. These are averages across edges, not probabilities that every route uses a fixed budget. See [budget-policy summaries](data/exp_57_26-12-22_23-03-33/high_level_budget_policy_summary.csv).

“Infeasible” is the bounded synthesis result (maximum 10 iterations), not proof that no feasible policy exists. The frontier's objective cost/savings are kept separate from the raw route-rollout communication-cost means below; they are different reported quantities.

## Project route rollouts

The route-rollout export contains 50 project rollouts for each certified seed/`pg` candidate. The success counts are small and intervals wide:

| Seed | `pg` | Project successes | Mean total communication cost | Mean subtasks visited |
|---:|---:|---:|---:|---:|
| 236445 | 0.00 | 1 / 50 (2%) | 0.12 | 1.12 |
| 236445 | 0.10 | 11 / 50 (22%) | 0.64 | 1.64 |
| 236445 | 0.25 | 18 / 50 (36%) | 2.08 | 2.18 |
| 332420 | 0.00 | 5 / 50 (10%) | 0.60 | 1.34 |
| 503615 | 0.00 | 5 / 50 (10%) | 0.24 | 1.34 |
| 503615 | 0.10 | 6 / 50 (12%) | 1.10 | 1.66 |

![High-level route-rollout success and communication-cost trade-off](assets/exp_57_26-12-22_23-03-33_project_rollout_tradeoffs.png)

For seed `236445`, observed route success rises from 2% at `pg=0` to 22% at `pg=0.1` and 36% at `pg=0.25`, alongside higher mean communication cost and more subtasks visited. Seed `503615` changes less between `pg=0` and `0.1`; seed `332420` has no certified candidate above `pg=0`. With only 50 rollouts per candidate, this is a seed-specific trade-off signal rather than a precise probability estimate. For example, the 18/50 result at `pg=0.25` has a 95% Wilson interval of about 24%-50%, which does not establish that its true success probability exceeds 25%.

The rollout summary is at [high-level route results](data/exp_57_26-12-22_23-03-33/high_level_route_rollout_summary.csv); the [row-level rollout export](data/exp_57_26-12-22_23-03-33/high_level_route_rollout_rows.csv) records visited task edges, not one row per complete project.

## Data limits and omitted evidence

- Only three seeds were run. Seed-level standard deviations above are descriptive and should not be read as inferential confidence intervals.
- Final low-level tests use one configured full-start state per transition; multiple spatial starts were not evaluated.
- The W&B config omits `env_args.n_agents_delay`. The environment defaults to 1 eligible agent, so conclusions should not be generalized to a three-delay-eligible-agent setup.
- The final return-standard-deviation and episode-length fields are constant despite varied completion; task completion is the relied-upon endpoint.
- The W&B summary and sampled history expose no system resource metrics. CUDA was requested in config, but GPU use/utilization and RAM/VRAM spikes cannot be established.
- W&B run artifacts include replay videos, but no frame-by-frame replay audit was performed. The numeric analysis uses the exported CSV tables and cross-checks final checkpoint rates against W&B summary scalars.
- Frontier infeasibility and route-rollout success estimates are based on bounded search and small evaluation samples. Neither implies global impossibility or a stable success probability.

## Sources and data

**W&B runs:** [seed 236445](https://wandb.ai/jheglun2-phd-projects/comm_experiments/runs/ayd5fe78), [seed 332420](https://wandb.ai/jheglun2-phd-projects/comm_experiments/runs/eelx06bh), and [seed 503615](https://wandb.ai/jheglun2-phd-projects/comm_experiments/runs/dcg4vadi).

**W&B config and run summaries:** [exported run metadata](data/exp_57_26-12-22_23-03-33/wandb_run_metadata.json).

**Row-level exports:** [checkpoint evaluations](data/exp_57_26-12-22_23-03-33/training_checkpoint_eval.csv), [final task contexts](data/exp_57_26-12-22_23-03-33/final_context_evaluation.csv), [final task/budget means](data/exp_57_26-12-22_23-03-33/final_task_by_budget.csv), [per-seed final rates](data/exp_57_26-12-22_23-03-33/final_by_seed_budget.csv), [curriculum-window rates](data/exp_57_26-12-22_23-03-33/curriculum_by_seed_budget_window.csv), [training contexts](data/exp_57_26-12-22_23-03-33/training_context_samples.csv), [frontier rows](data/exp_57_26-12-22_23-03-33/high_level_frontier.csv), [held-out results](data/exp_57_26-12-22_23-03-33/high_level_held_out_results.csv), [budget policies](data/exp_57_26-12-22_23-03-33/high_level_budget_policy_summary.csv), and [route rollouts](data/exp_57_26-12-22_23-03-33/high_level_route_rollout_rows.csv).

**Configuration and map:** [Exp57 config](../../experiments/exp_57/exp_config.yaml) and [long-hall task map](../../submodules/gym-multigrid/gym_multigrid/envs/maps/team_navigation/navigation_branching_long_hall.yaml).
