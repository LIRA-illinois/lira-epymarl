# exp_67: Short JAX learner scan-unroll sweep

**Scope and evaluation coverage:** Compared unroll factors 8, 16, and 32 in sequential 100K-step MAIC-JAX runs on an NVIDIA GeForce RTX 2060, with fixed `batch_size=32`, `batch_size_run=32`, and seed 580081. Used the Exp64 environment and curriculum from Exp65. The unroll-4 result is a same-seed, same-settings, cold-cache reference from Exp66. The runs measured startup, cold JAX compilation, collection, replay, and learner updates; evaluation and checkpoint saving were disabled. This is a one-seed systems-throughput check, not a learning-quality evaluation.

**Broad takeaways:** None of the larger factors beat the unroll-4 reference in total cold wall time: 114.65 s at 8, 144.39 s at 16, and 135.08 s at 32 versus 107.53 s at 4. However, the post-compilation target-sync markers suggest a higher steady slope for 8 and 32. The learner update's first JIT compile grew from 10.66 s at 4 to 21.39–47.53 s at the larger factors. The requested factor 32 was clamped to the 31-step maximum sequence length. Based on the estimated steady slope, unroll 8 is now the selected default; treat the choice as provisional pending finer-grained, longer-run timing.

![Wall time, first update compilation time, total throughput, and estimated post-compilation throughput by scan-unroll setting](figures/exp_67_26-12-29_11-46-00_scan_unroll_sweep.png)

## Results

| Scan unroll | Effective factor | Wall time, s | `jit_update` compile, s | Episodes/s | Wall-time change vs. 4 |
|---:|---:|---:|---:|---:|---:|
| 4 (reference) | 4 | 107.53 | 10.66 | 32.44 | — |
| 8 | 8 | 114.65 | 21.39 | 30.42 | 6.6% slower |
| 16 | 16 | 144.39 | 47.53 | 24.16 | 34.3% slower |
| 32 | 31 (clamped) | 135.08 | 40.16 | 25.82 | 25.6% slower |

Every setting completed the same 3,488 episodes and 100,519 environment steps. The total cold-run result includes compilation and is not the same as the warmed training slope.

## Post-compilation slope signal

The learner logs a target-network update after at least `target_update_interval * episode_limit = 200 * 30 = 6,000` additional environment steps. Each run had 15 such markers; the first-to-last window covers 14 nominal intervals. Converting those 84,000 nominal steps to episodes using the run-wide average of 28.82 environment steps per episode gives a rough rate estimate:

| Scan unroll | First-to-last marker span, s | Estimated episodes/s | Change vs. 4 |
|---:|---:|---:|---:|
| 4 | 63 | 46.27 | — |
| 8 | 58 | 50.26 | +8.6% |
| 16 | 60 | 48.58 | +5.0% |
| 32 (clamped to 31) | 58 | 50.26 | +8.6% |

This is a coarse indication that unroll 8 and 32 may have a faster post-compilation slope, despite losing on total wall time. It is not a precise episodes/time measurement: the logs timestamp markers only to whole seconds, each marker can overshoot its 6,000-step threshold by a collection batch, and episode length varies. Unroll 8 is selected as the current default, but these estimates do not establish that it is universally faster.

## Method and caveats

- Each run used a separate empty JAX compilation-cache directory and ran sequentially, avoiding GPU contention.
- Environment, curriculum, replay settings, optimizer settings, seed, and collection/learner batch sizes matched the Exp65 workload. Only the scan-unroll setting changed.
- The factor-4 comparison is the same-seed Exp66 run, rather than a new repeat in this sweep; its log and timing are linked below.
- One seed and a 100K-step target are insufficient to estimate variability or make claims about learning quality. This only tests short-run systems throughput.
- `max_episode_steps=30` gives a maximum learner sequence length of 31. The learner clamps the requested unroll to this length, so factor 32 executes as 31.

## Data and artifacts

- [Per-run settings and timings](data/exp_67_26-12-29_11-46-00/runs.csv)
- Raw logs and exact argument lists: [unroll 8 log](data/exp_67_26-12-29_11-46-00/scan8_seed580081.log), [unroll 8 command](data/exp_67_26-12-29_11-46-00/scan8_seed580081_command.json), [unroll 16 log](data/exp_67_26-12-29_11-46-00/scan16_seed580081.log), [unroll 16 command](data/exp_67_26-12-29_11-46-00/scan16_seed580081_command.json), [unroll 32 log](data/exp_67_26-12-29_11-46-00/scan32_seed580081.log), [unroll 32 command](data/exp_67_26-12-29_11-46-00/scan32_seed580081_command.json)
- Unroll-4 reference: [Exp66 run data](data/exp_66_26-12-29_11-27-00/runs.csv), [raw log](data/exp_66_26-12-29_11-27-00/scan4_seed_580081.log)
- [Comparison plot](figures/exp_67_26-12-29_11-46-00_scan_unroll_sweep.png)
