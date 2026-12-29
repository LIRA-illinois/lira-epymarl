# Exp65: JAX collection batch-size pilot

**Scope and evaluation coverage:** Measured complete single-policy MAIC-JAX training runs on one NVIDIA GeForce RTX 2060, sweeping `batch_size_run` over 8, 16, 32, 64, 128, 250, 500, 1000, and 2000. Each setting ran with seeds 580081, 580082, and 580083 and a 100,000-timestep target. The measured wall time includes process startup, cold JAX compilation, collection, replay, and learner updates. Evaluation, model saving, W&B, high-level synthesis, and learning-quality comparisons were disabled.

**Broad takeaways:** The useful region on this machine is a broad `batch_size_run` plateau around 32–64, not 250–2000. `64` had the highest measured episode throughput (30.59 episodes/s), but only 0.3% above `32` (30.49 episodes/s); the difference is too small to identify a unique winner. `32` had the lowest mean wall time to the short target. Throughput fell progressively at 128 and above: 250 was about 4.6% below 32, while 2000 was about 17% below it. Host RSS rose from about 2.0 GiB at the low settings to 2.4 GiB at 2000; sampled GPU use stayed around 0.36–0.38 GiB.

![End-to-end time, episode throughput, and sampled peak memory by collection batch size](figures/exp_65_26-12-29_09-47-42_batch_size_sweep.png)

## Results

| `batch_size_run` | Wall time, s (mean ± SD) | Episodes/s (mean ± SD) | Mean actual `t_env` | Peak process RSS, MiB | Peak GPU memory, MiB |
|---:|---:|---:|---:|---:|---:|
| 8 | 115.60 ± 0.03 | 29.966 ± 0.131 | 100,082 | 2,018 | 372 |
| 16 | 114.79 ± 0.63 | 30.246 ± 0.086 | 100,110 | 2,045 | 372 |
| 32 | 114.04 ± 0.61 | 30.491 ± 0.010 | 100,430 | 2,033 | 376 |
| 64 | 115.09 ± 0.59 | 30.586 ± 0.158 | 101,587 | 2,034 | 376 |
| 128 | 118.54 ± 1.85 | 29.512 ± 0.160 | 101,180 | 2,072 | 376 |
| 250 | 120.27 ± 0.61 | 29.101 ± 0.150 | 101,211 | 2,082 | 384 |
| 500 | 122.74 ± 0.01 | 28.516 ± 0.002 | 100,879 | 2,153 | 372 |
| 1000 | 142.48 ± 0.04 | 28.073 ± 0.008 | 114,973 | 2,269 | 378 |
| 2000 | 158.72 ± 0.61 | 25.202 ± 0.098 | 114,944 | 2,445 | 374 |

Episode throughput is useful here because the training loop performs one learner update per collected episode after the replay buffer becomes sampleable. It normalizes some of the work difference caused by stopping only after a full collection batch. In particular, the 1000 and 2000 settings overshot the 100,000-timestep target to about 115,000 steps and completed 4,000 episodes, versus roughly 3,500 episodes for most smaller settings. Even after normalizing to episodes/s, the 2000 setting was slower.

For a next Exp64 run on this RTX 2060, `batch_size_run=32` or `64` is a better starting point than 250. The sweep does not justify choosing between 32 and 64 on performance alone: their episode throughput differs by only 0.3%, while 32 has slightly lower short-run wall time. I would use 32 as the conservative choice until a longer confirmation; 64 is also reasonable if reducing collection-call count is preferred.

## Workload and method

- Backend and runner: `maic_jax` with `jax_vmap`, QMix, fixed message budget 2, minibatch size 32, and replay capacity 5,000 episodes.
- Environment: `team-nav-v0`, wide 3-agent two-hallway merge/project-goal map, delay probability 0.1, 30-step episode cap, and the Exp64 near-goal curriculum (probability 0.20 to 0.05). Correlated exploration was enabled at 0.5.
- Training: `t_max=100000`, seed set `{580081, 580082, 580083}`, `lr=0.00005`, and `epsilon_anneal_time=3000000`. Every run used a separate empty JAX compilation-cache directory so all settings included cold compilation rather than inheriting another run's cached executable.
- Resource monitoring sampled the training process RSS and total GPU memory/utilization about once per second. The GPU was otherwise idle between runs. JAX preallocation was disabled.
- Runs were sequential. W&B, evaluation, checkpoint saving, and replay saving were disabled.

## Interpretation and caveats

This is a low-level training-loop throughput pilot using the Exp64 map, curriculum, and fixed maximum communication budget. It is not the complete Exp64 hierarchical workflow: it omits per-subtask conditional training, calibration, high-level synthesis, and held-out evaluation. It measures systems throughput only, not policy quality or learning parity.

The 100,000-step target is short relative to Exp64's 8,000,000-step run. Whole-batch stopping caused substantial overshoot for batch sizes 1000 and 2000, and those settings completed only four and two collection calls, respectively. Their three-seed results consistently show lower throughput, but this short run does not capture long-run learning dynamics or prove an exact production optimum. The 1-second resource sampling can miss brief peaks; process RSS is not total host RAM, and GPU memory is device-level `nvidia-smi` usage.

The decision supported by this pilot is to test 32 and 64 first in a longer Exp64-like run, rather than launching at 250 or higher. A final choice should be based on the full long-horizon job and its actual high-level workload.

## Data and artifacts

- [Per-run results](data/exp_65_26-12-29_09-47-42/runs.csv)
- [Grouped means and standard deviations](data/exp_65_26-12-29_09-47-42/summary.csv)
- [One-second resource samples](data/exp_65_26-12-29_09-47-42/resource_samples.csv)
- [Per-run command arguments and logs](data/exp_65_26-12-29_09-47-42/)
- [Batch-size sweep plot](figures/exp_65_26-12-29_09-47-42_batch_size_sweep.png)
