# exp_66: JAX learner recurrent scan unrolling

**Scope and evaluation coverage:** Compared `jax_learner_scan_unroll=1` and `4` in sequential full-training runs on an NVIDIA GeForce RTX 2060. Each variant used `batch_size=32`, `batch_size_run=32`, the Exp64 environment and curriculum used in Exp65, a 100,000-timestep target, and seeds 580081, 580082, and 580083. The run measured startup, cold JAX compilation, collection, replay, and learner updates; evaluation and checkpoint saving were disabled. This is a systems-throughput comparison, not a learning-quality evaluation.

**Broad takeaways:** Unroll 4 reduced mean wall time from 112.84 s to 107.18 s (5.0%) and increased mean throughput from 30.82 to 32.44 episodes/s (5.3%). Every seed was faster, with paired wall-time reductions of 4.6–5.6%. The learner's first JIT update compiled more slowly with unroll 4, but the complete 100K-step run was still faster. Exp66 initially set the MAIC-JAX default to 4; Exp67 later changed it to 8. Replay update blocks remain disabled (`jax_update_block_size=1`).

![Paired wall time and episode throughput for each seed](figures/exp_66_26-12-29_11-27-00_scan_unroll_comparison.png)

## Results

| Seed | Episodes (both) | Unroll 1 wall, s | Unroll 4 wall, s | Wall reduction | Unroll 1 episodes/s | Unroll 4 episodes/s |
|---:|---:|---:|---:|---:|---:|---:|
| 580081 | 3,488 | 112.70 | 107.53 | 4.6% | 30.95 | 32.44 |
| 580082 | 3,488 | 113.06 | 107.49 | 4.9% | 30.85 | 32.45 |
| 580083 | 3,456 | 112.77 | 106.51 | 5.6% | 30.65 | 32.45 |
| **Mean** | — | **112.84** | **107.18** | **5.0%** | **30.82** | **32.44** |

Actual environment steps and episode counts matched exactly between variants for each seed. The learner update JIT compile took 3.12–3.25 s at unroll 1 and 10.47–10.66 s at unroll 4; those cold-start costs are included in wall time.

## Profile findings and optimization

The earlier Exp62 stage profile found the learner update was the largest warmed stage: 15.38 ms per update versus 6.14 ms for a fused rollout of four episodes, while replay sampling and insertion were below 0.5 ms each. Its learner GPU trace was dominated by fused kernels (40.7%), GEMMs (40.6%), and reductions (15.2%), but did not isolate target unroll, online unroll, or optimizer time. See the [Exp62 profile](exp_62_26-12-28_17-00-57_summary.md) for its workload and caveats.

The learner's recurrent target and online passes each scan over the episode time dimension. Setting the scan's `unroll` factor to 4 lowers loop overhead while preserving the ordered recurrent computation. This change does not alter `batch_size`, the number of replay updates, or update-block behavior. The full-run comparison supports a modest speedup on this workload; it does not establish that 4 is optimal on other sequence lengths or devices.

## Method and caveats

- Both variants used the same seed, environment map, three delayed agents, delay probability 0.1, 30-step episode cap, message budget 2, learning rate, replay capacity, and training settings. Runs were executed sequentially, with separate empty JAX compilation-cache directories.
- `batch_size` and `batch_size_run` stayed fixed at 32; no asynchronous collection or learning was used.
- The run target was 100K environment steps and stopped after a full collection batch, so actual steps overshot slightly. Within each seed, both variants had identical overshoot and episode counts.
- This is a three-seed runtime comparison on one GPU and one low-level workload. It did not evaluate held-out returns, policy quality, or the full hierarchical training workflow.
- Unroll 8 was faster in a warmed learner-only microbenchmark but incurred much larger cold compilation cost; it was not tested end-to-end here. Unroll 4 is the measured default, not a universal optimum.

## Data and artifacts

- [Per-run settings and timings](data/exp_66_26-12-29_11-27-00/runs.csv)
- Raw logs: [seed 580081, unroll 1](data/exp_66_26-12-29_11-27-00/scan1_seed_580081.log), [seed 580082, unroll 1](data/exp_66_26-12-29_11-27-00/scan1_seed_580082.log), [seed 580083, unroll 1](data/exp_66_26-12-29_11-27-00/scan1_seed_580083.log), [seed 580081, unroll 4](data/exp_66_26-12-29_11-27-00/scan4_seed_580081.log), [seed 580082, unroll 4](data/exp_66_26-12-29_11-27-00/scan4_seed_580082.log), [seed 580083, unroll 4](data/exp_66_26-12-29_11-27-00/scan4_seed_580083.log)
- [Comparison plot](figures/exp_66_26-12-29_11-27-00_scan_unroll_comparison.png)
- [Exp65 collection batch-size baseline](exp_65_26-12-29_09-47-42_analysis_report.md)
