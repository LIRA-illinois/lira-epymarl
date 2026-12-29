# JAX Environment and RL Prototype

## Goal

Measure whether a JAX implementation of the team-navigation environment can
meaningfully reduce end-to-end training time. Environment transition sampling
is currently the suspected bottleneck. Keep the existing PyTorch policy and
learner for the first prototype so the experiment isolates environment speed.
Do not add a JAX dependency to the main training path until a benchmark justifies
it.

## API and Library References

| Project | Useful pattern | Fit for this project |
|---|---|---|
| [Gymnax](https://roberttlange.com/gymnax/) | Pure JAX `reset`/`step` functions with explicit keys and parameters; `jit`, `vmap`, and `scan` support. | Closest reference for a functional, batched environment. Its environments are not a drop-in for our custom multi-agent maps and task semantics. |
| [Jumanji](https://github.com/instadeepai/jumanji) | JAX-native environment API and wrappers for Gymnasium and other RL interfaces. | Good reference for environment structure, specs, and compatibility wrappers. Evaluate its API before deciding whether to reuse any pieces. |
| [PGX](https://github.com/sotetsuk/pgx) | JIT-able, vectorized simulators with SVG visualization. | Useful performance and rendering reference; its board-game focus makes it less directly applicable. |
| [Gymnasium `Env` API](https://gymnasium.farama.org/api/env/) | Standard `reset`, `step`, `render`, and `close` contract; compatible with wrappers such as `RecordVideo`. | Keep a thin adapter for compatibility and testing, but do not use repeated Python calls through it as the high-throughput path. |

These are references to evaluate, not dependencies selected in advance.

## Initial Environment-Only Findings (no-op baseline; 2026-12-28)

**Scope:** Compared the existing Gymnasium backend on
`SharedMemoryParallelRunner` with the opt-in `jax_vmap` runner on the Exp55
team-navigation map. Each backend completed 120,000 measured environment steps
of fixed 30-step, no-op episodes; startup, first-call compilation, and warmup
were timed separately. This was a CPU environment/runner microbenchmark, not
learned-policy training.

**Takeaway:** No material end-to-end speedup is established. Warmed `jax_vmap`
throughput was only 3% higher at batch size 8, while its full timed run was
slower because of startup and compilation. The comparison also gave JAX less
CPU parallelism, so it is inconclusive rather than evidence that JAX cannot
help.

| Batch | Shared-memory warmed steps/s | `jax_vmap` warmed steps/s | Full timed seconds (shared / JAX) |
|---:|---:|---:|---:|
| 4 | 3,063 | 3,318 (+8%) | 39.7 / 39.3 |
| 8 | 5,147 | 5,301 (+3%) | 24.0 / 26.3 |

The measurements constrained XLA CPU Eigen threading and set intra-op
parallelism to one for the single-process JAX runner, while the shared-memory
baseline used one worker process per environment.
The benchmark used a fixed no-op policy, so it did not include PyTorch model
inference or learner updates. The JAX runner still bridges JAX arrays to the
existing PyTorch/NumPy policy path each timestep; it does not use `lax.scan`
over a complete rollout. Earlier large `vmap` speedups were environment-only
comparisons against sequential Python stepping and are not comparable to these
parallel-runner results.

## Initial Fair CPU and Real MAC Rollout Benchmark (before optimization)

**Scope:** Compared `parallel_shared_memory` and `jax_vmap` at batch sizes 8
and 16, with each runner limited to the same 8- or 16-CPU affinity. XLA CPU
parallelism matched that budget; PyTorch intra-op and inter-op threads were
limited to one. The MAC was a `BasicMAC`/`RNNAgent` with a 64-unit GRU, three
agents, action-history one-hot inputs, and greedy epsilon-greedy selection.
Its weights were randomly initialized, and this measured rollout inference,
not learner updates or a trained policy.

Each runner sampled task contexts independently across episodes from tasks
`(0, 1)` and `(0, 3)`, with matched reset options and deterministic starts.
Both backends loaded the same navigation task configuration. The first
rollout's observations and actions matched exactly across backends. Episodes
reached the 30-step limit. Each runner had one first rollout, four warmup
rollouts, and three measured chunks of at least 6,000 steps each.

| CPU budget / batch | Shared-memory warmed steps/s | `jax_vmap` warmed steps/s | `jax_vmap` gain | MAC call share (shared / JAX) | First rollout (shared / JAX) |
|---:|---:|---:|---:|---:|---:|
| 8 | 3,021 | 4,011 | +32.8% | 21.8% / 21.0% | 0.148 s / 2.425 s |
| 16 | 4,410 | 6,002 | +36.1% | 20.3% / 18.3% | 0.154 s / 2.455 s |

The measured chunks totaled 18,000 steps per backend at batch 8 and 18,720 at
batch 16. Including runner initialization, the first rollout, warmup, and
those measured chunks, elapsed time was 6.72 s shared-memory versus 7.38 s
JAX at batch 8, and 5.27 s versus 6.09 s at batch 16. Based on these steady
rates and startup costs, the pre-optimization crossover was projected at
roughly 26k rollout steps at batch 8 or 32k at batch 16. These were
projections, not measured crossover points; the profile-guided results below
supersede the batch-16 estimate.

**Caveats:** The JAX first rollout includes roughly 2.4 s of compilation. The
three steady chunks were consecutive in one process per backend, not
independent process-level repetitions, and the shared-memory runner ran first.
The machine has an NVIDIA GPU, but the installed `jaxlib` is CPU-only, so this
was intentionally a CPU comparison and did not use the GPU. The benchmark
does not include exploration or optimizer/learner time.

In these pre-optimization runs, the warmed rollout gain was promising, but
short runs remained slower end-to-end once compilation was included. The JAX
runner still bridges JAX arrays to the existing PyTorch/NumPy policy path each
timestep; it does not use `lax.scan` over a complete rollout.

## Profile-Guided JAX Runner Optimizations

**Profile:** A warmed 16-environment run (9,600 transitions) initially spent
about 37% of cProfile time constructing per-episode specs. The profile counted
128 `_spec_with_distribution` calls across eight rollouts and 512 JAX scatter
updates, even though reset options used only two unique task/distribution
contexts. A bounded 128-entry LRU cache now reuses those customized specs.

The same stage profiler then showed that JAX step execution was only about
6.7% of rollout time. After caching and coalescing action/reward/termination
writes, the final warmed profile attributed 29.1% to `EpisodeBatch.update`,
25.4% to MAC inference/selection, 30.2% to remaining runner control/stats,
and 15.4% to JAX steps, reset, view generation, host preparation, and action
bridging. No specs were rebuilt during the 20 profiled rollouts. This makes
batch storage and Python control the next optimization targets; DLPack is not
the current bottleneck.

**Post-optimization benchmark:** Paired runs used matched MACs, navigation
tasks, reset contexts, and CPU affinity. First-rollout observations and
actions matched at both batch sizes.

| CPU budget / batch | Shared-memory warmed steps/s | `jax_vmap` warmed steps/s | Gain | First rollout (shared / JAX) | Total time, shared / JAX |
|---:|---:|---:|---:|---:|---:|
| 8 | 3,105 | 5,148 | +66% | 0.13 s / 2.48 s | 6.59 s / 6.36 s |
| 16 | 5,033 | 9,346 | +86% | 0.20 s / 2.40 s | 4.78 s / 4.83 s |

Total time includes runner initialization, first rollout, four warmups, and
three measured chunks (18,000 steps at batch 8; 18,720 at batch 16). JAX's
first rollout includes compilation. The updated rates project crossover
around 16k steps at batch 8 and 19k at batch 16. These are single paired runs,
so rerun with independent, order-balanced processes before treating the
results as stable.

At those warmed rates, 5-10M rollout steps project to about 11-21 minutes
saved at batch 8 or 8-15 minutes at batch 16. This applies only to the
collector-plus-policy portion; learner updates and exploration were not
measured.

**Short training-side timing smoke:** A single QMIX run collected 200 training
timesteps with `jax_vmap`, batch size 4, three agents, and a 50-step episode
limit, then performed eight QLearner updates. PyTorch used CUDA, while JAX fell
back to CPU because the installed `jaxlib` has no CUDA support. Evaluation and
W&B logging were disabled. The two runner calls took 2.376 s (cold, including
JAX compilation) and 0.121 s (warm). The eight learner calls took 0.452 s total:
0.170 s for the first update and about 0.040 s per subsequent update. For the
warm batch, four updates therefore took about 0.16 s versus 0.121 s for
collection, making learner time a meaningful target in this small workload.
This is one short mixed-device run, not a paired comparison; startup and small
batch effects prevent extrapolation to full experiments.

**CUDA JAX follow-up:** Installed the CUDA 12 JAX 0.12.2 extra and confirmed
`jax.devices()` selected the RTX 2060. Torch CUDA matrix operations, a Torch
GRU, and the same short QMIX training smoke all ran. On that run, the two JAX
GPU runner calls took 2.476 s (cold) and 0.199 s (warm), versus 2.376 s and
0.121 s in the CPU-JAX smoke. Learner time was 0.432 s versus 0.452 s, and
total wall time was 4.425 s versus 4.428 s. This is only one short run per
backend, but the current GPU path showed no end-to-end gain; the warm collector
was slower, consistent with the per-step NumPy host transfers in the runner.
The CUDA extra also installed cuDNN 9.29, conflicting with Torch 2.6.0's exact
cuDNN 9.1.0.70 package pin. The smoke training and a Torch GRU passed, but pip
reports the environment dependency conflict, so this combination is not yet a
validated production setup.

**`EpisodeBatch.update` fast path:** Kept the existing PyTorch batch and added a
shape-aware path for slice and unique integer-list indices. It avoids materializing
destination gathers just to validate/reshape values, and applies the existing
`OneHot` transform directly to the converted input when indices are unique;
other index/transform cases retain the generic path. A synthetic batch-16
microbenchmark with 3 agents and active counts varying from 1 to 16 measured
1.44x speedup on CPU and 1.74x on CUDA across 800 transition/pre-transition
write pairs per repeat (median of three repeats). The 200-timestep CUDA-JAX
QMIX smoke still completed with eight learner updates, but one pre/post run
each did not show a reliable end-to-end gain.

**Longer interleaved buffer benchmark:** Ran QMIX with `t_max=8000`,
`batch_size_run=8`, CUDA JAX plus Torch CUDA, and 176 learner updates. After one
compilation/warmup rollout, the old and optimized `EpisodeBatch.update` paths
were interleaved in an ABBA order within the same process. The old path
collected 4,192 transitions in 2.224 s (1,885 steps/s); the optimized path
collected 3,752 in 1.732 s (2,167 steps/s), a 14.9% throughput increase.
Median rollout times were 0.201 s versus 0.169 s. This is a promising
runner-level signal, but still one seed/process; continue with independent,
order-balanced repetitions before extrapolating.

**MAIC CUDA stage profile:** Ran `maic` with the JAX-vectorized collector and
Torch CUDA learner on the RTX 2060 (`batch_size_run=8`, replay batch size 4,
3 agents, 50-step limit, `t_max=800`, seed 42). The run completed three
collector rollouts and 24 MAIC learner updates. The cold rollout took 3.13 s
including compilation; the two warm rollouts averaged 0.293 s. Per warm rollout,
MAIC action selection took 0.103 s, `EpisodeBatch.update` 0.051 s, JAX views to
NumPy 0.035 s, and JAX environment steps 0.026 s; about 0.077 s remained in
runner setup/control and other work. Replay insertion, sampling, and batch
transfer were small in this run (0.8 ms, 9.8 ms, and 5.0 ms total,
respectively).

The learner-stage timers averaged 0.910 s per warm update; measured sub-stages
were online MAIC forward plus auxiliary losses (0.163 s), target forward plus
Q-loss (0.051 s), and backward (0.198 s). The CUDA profiler on update 9
attributed 541 ms CPU time versus 41 ms CUDA time, with many small matrix,
reduction, copy, and elementwise operations rather than one dominant GPU
kernel. MAIC computes pairwise sender/receiver messages at every timestep;
with the configured nonzero mutual-information and entropy losses, the online
pass also computes both auxiliary objectives, including a second attention
calculation for entropy. The target pass repeats MAIC inference under
`no_grad`. This makes learner execution, not collection, the largest measured
cost for this workload.

These are short, single-seed measurements with synchronization and profiler
instrumentation, so treat absolute stage times as indicative, not as clean
throughput estimates. The profile used `runner=jax_vmap`; it does not measure
the default MAIC `episode` runner or establish scaling for larger teams.

**Options:**

1. **Verify amortized full-run behavior.** Repeat the post-optimization
   comparison in independent, order-balanced processes and measure beyond the
   updated projected crossover with all startup costs included.
2. **Measure end-to-end training cost.** Repeat timed runs with independent
   seeds and compare JAX and shared-memory runners under the same learner,
   device, batch, and exploration settings; separate rollout, replay sampling,
   and learner-update time.
3. **Validate the buffer fast path across repetitions.** Repeat the interleaved
   comparison with independent seeds and reversed order; then profile the
   remaining Python control/stat collection, which is still a large grouped
   cost.
4. **Consider a JAX policy and `lax.scan` only if justified.** Moving policy
   inference into JAX could compile a whole rollout and remove per-step
   PyTorch/JAX exchange, but it is a larger model-porting effort.
5. **Don't treat CUDA JAX as an optimization yet.** The GPU backend works on
   this RTX 2060, but the current host-bridged runner was slower in the warm
   smoke test and the installed CUDA extra conflicts with Torch's cuDNN pin.
   Remove per-step host transfers and resolve the dependency combination before
   treating this as a production path.

## Proposed Architecture

```text
Python experiment orchestration / existing PyTorch training
  ├─ BasicMAC + QLearner/QMIX (initial policy and learner)
  ├─ JAX vector runner
  │    ├─ batched JAX environment state and PRNG keys
  │    ├─ jitted/vmapped reset and transition functions
  │    └─ batched PyTorch ↔ JAX observation/action bridge
  ├─ existing EpisodeBatch and logging/evaluation interfaces
  └─ selected-episode state recorder → host renderer → video/replay
```

### Candidate modules

| Module | Responsibility |
|---|---|
| `src/envs/jax_team_navigation/state.py` | Fixed-shape JAX PyTrees for environment state and static parameters: agent positions, task/context, delay and hazard state, time, map geometry, and task graph. |
| `src/envs/jax_team_navigation/dynamics.py` | Pure `reset(key, params)` and `step(key, state, actions, params)` functions. Make randomness explicit; keep Python I/O, rendering, and mutable Gymnasium objects out of the compiled core. |
| `src/envs/jax_team_navigation/vector.py` | `jit` + `vmap` over a fixed batch of environments, batched key management, and optional auto-reset. Use `lax.scan` for full rollouts only if the policy is also callable inside JAX. |
| `src/envs/jax_gymnasium_adapter.py` | Optional single-environment facade implementing Gymnasium `reset(seed, options)`, `step`, `render`, and `close`; maintain the JAX state and PRNG key internally and convert returned values at the boundary. |
| `src/runners/jax_vector_runner.py` | High-throughput batched collector. For the initial hybrid, call the PyTorch policy once per batched timestep, bridge observations/actions in batches, and emit the existing episode-transition schema. |
| `src/envs/jax_team_navigation/render.py` | Host-side conversion from selected JAX states to `rgb_array` frames, reusing the existing team-navigation drawing logic where practical. |
| `examples/jax_env_torch_qmix/` | Small, runnable training example/config that exercises the JAX environment with the existing PyTorch MAC, QLearner/QMIX, buffer, and logger. |

Start with the smallest set of modules that proves the end-to-end path; these
names are a proposal, not a requirement to create every file.

### Existing project modules to reuse

- `src/controllers/basic_controller.py` and the existing PyTorch agent modules
  for batched action selection.
- `src/learners/q_learner.py` and the QMIX mixer for the first learner; avoid
  porting model or optimizer code until environment-only gains are measured.
- `src/components/episode_buffer.py` for training transitions.
- Existing runner/evaluation/logging code as an integration target. Decide
  whether it can consume a batched JAX runner cleanly before adding a separate
  training stack.

## Rendering, Recording, and Gymnasium Compatibility

- Keep rendering outside the jitted transition. JAX state is data: select a
  small number of episode states, call `jax.device_get` at the recording
  boundary, and render on the host. Do not copy every training state to the CPU.
- For a Gymnasium adapter, expose `render_mode="rgb_array"` and return a NumPy
  `uint8` frame. `RecordVideo` can wrap that adapter. A `human` mode can reuse
  the current visualizer or display the generated RGB frame.
- For the vectorized runner, record only evaluation episodes. Store the seed,
  actions, relevant parameters, and/or compact state snapshots, then render the
  replay after the rollout. This keeps frame generation out of training and
  avoids transferring all vectorized states.
- The Gymnasium facade is for interoperability, debugging, and API checks; it
  should not be the hot loop. Calling its Python `step()` once per environment
  discards much of the advantage of `jit`/`vmap`.
- On a same-device PyTorch/JAX path, benchmark DLPack-based exchange against
  ordinary copies. Keep the first implementation batched and simple; account
  for synchronization and transfer time rather than assuming zero-copy means
  zero overhead.

## Roadmap

1. **Profile the current path.** Measure environment stepping, action selection,
   learner updates, recording, and Python/Ray overhead separately. Record
   steady-state throughput and full training wall time.
2. **Build a functional transition prototype.** Port one small team-navigation
   task with fixed shapes, explicit PRNG keys, and `jit`/`vmap`. Preserve
   observations, rewards, task transitions, delay semantics, hazards,
   termination, and truncation.
3. **Prove behavioral parity.** For fixed seeds and action sequences, compare
   the existing Gymnasium environment with JAX state/observations/rewards and
   terminal flags. Cover reset, each transition, delay sampling, and hazard
   cases.
4. **Benchmark the hybrid.** Compare current and JAX environment-only
   throughput at several batch sizes; separately report first-call compilation,
   warm steady-state throughput, PyTorch↔JAX transfer/synchronization, and full
   rollout/training time.
5. **Add a basic training example.** Use the JAX vector runner with the
   existing PyTorch `BasicMAC`, `QLearner`/QMIX, `EpisodeBatch`, and logger.
   Verify updates occur and metrics/checkpoints are produced. Keep the initial
   example small and easy to run locally.
6. **Add recording and Gymnasium checks.** Exercise the adapter with
   `gymnasium.utils.env_checker`, record a selected evaluation episode through
   `RecordVideo`, and verify replay frames match the saved state/action trace.
7. **Validate the full pipeline before broadening.** Run a tiny delayed-agent
   environment whose subtasks take one or two steps, including real training,
   logging, evaluation, replay saving, and high-level calibration. Only then
   decide whether to extend the JAX backend to the full task graph or move any
   model inference into JAX.

## Initial Acceptance Criteria

- The JAX transition matches the existing environment on deterministic
  fixtures and seeded action traces.
- The benchmark includes compilation, transfer, rollout, and training costs;
  it does not report simulator-only speed as an end-to-end speedup.
- The basic example is reproducible and exercises real optimizer updates,
  logging, evaluation, and replay output.
- Rendering and recording are opt-in and do not slow the ordinary training
  hot path.
- The measured end-to-end gain is large enough to justify the maintenance and
  framework-interoperability costs.

## Opt-In JAX MAIC Backend

The user chose to proceed with a full MAIC JAX implementation while keeping
Torch as the default and reference backend. Select it with `--config=maic_jax`;
the ordinary `maic` configuration and optional dependency boundary remain
unchanged.

The JAX path now includes the recurrent MAIC agent, BatchNorm state, Gaussian
teammate latents, message attention and dropout, hard and soft top-k filtering,
MI/entropy losses, QMIX and VDN mixing, a jitted sequence learner, RMSprop via
Optax, target updates, checkpoint conversion, and the existing action,
evaluation, replay, and high-level calibration interfaces. Replay remains in
the existing `EpisodeBatch`/buffer path. Torch-side batches are kept on CPU for
this backend and copied to JAX's selected device. A direct DLPack bridge from
Torch CUDA tensors failed with an XLA buffer-alignment error in the parallel
worker test, so it is not used.

Parity tests cover agent outputs, hidden state, BatchNorm updates, MI/entropy
losses, both message filters, QMIX values, and finite learner gradients. The
tiny delayed-agent pipeline passed for both Torch and JAX, including training,
logging, evaluation, replay saving, and high-level calibration.

**Initial learner-stage timing only:** On one synthetic batch (4 episodes,
16 sequence positions, 3 agents) on the RTX 2060, warm JAX updates had a
10.69 ms median versus 85.75 ms for Torch. The first two JAX calls took 6.08 s
and 2.98 s. Torch's input batch was already on CUDA, while JAX performed the
CPU-batch conversion during each update; no rollout or end-to-end speed claim
is established. See
[`exp_59_26-12-28_16-06-22_summary.md`](docs/experiment_reports/exp_59_26-12-28_16-06-22_summary.md)
and the linked timings/plot.

**Remaining performance work:** Profile complete training runs with paired
seeds, including rollout, replay, device transfer, and learner time; separately
measure startup/compilation amortization. Validate more context/filter/dropout
combinations and larger teams before treating the microbenchmark as
representative.

The one-seed 5K-step backend ablation is recorded in
[`exp_60_26-12-28_16-18-30_summary.md`](docs/experiment_reports/exp_60_26-12-28_16-18-30_summary.md).
The full-JAX run used less wall time on that task, but all variants had zero
task completions in the last evaluation; it does not establish learning
parity. The comparison also required adding JAX-runner RNG snapshot/restore
support for matched evaluation contexts and converting active worker indices
to JAX arrays in the JAX controller.

**Fused JAX rollout (exp61):** JAX MAIC inference and JAX environment steps now
run inside a single `lax.scan`, with a trajectory handed to `EpisodeBatch` at
episode end. The runner matches the stepwise path's training and evaluation
transitions in a two-context parity test. A warmed GPU runner-only comparison
measured 12.4 ms fused versus 221.3 ms stepwise for four 3-agent, 30-step
episodes; this is a small, single-seed benchmark, not an end-to-end speedup
claim. A 240-step full-training smoke completed after optimizing
`_batch_to_jax` to cast replay fields on the host and submit the JAX array tree
with one `device_put`. The profile found the learner update (about 21 ms warm)
was the largest stage; after the handoff change, warmed updates measured about
19.7 ms versus replay insertion and sampling at about 0.1 and 0.5 ms. Keep the
existing replay structure rather than adding a second buffer for now. Details
and raw timing samples are in
[`exp_61_26-12-28_16-48-00_summary.md`](docs/experiment_reports/exp_61_26-12-28_16-48-00_summary.md).

**Matched 5K fused-vs-stepwise training profile (exp62):** On the RTX 2060,
the fused JAX runner completed the 5K training loop in 19.61 s versus 24.46 s
for stepwise (1.25x; one seed, evaluation disabled). The fused runner's
post-startup median was 6.14 ms per rollout, while the learner took 15.38 ms
per update; once replay was sampleable, four updates followed each rollout,
making learner work the dominant steady-state cost. Replay sampling and
insertion remained below 0.5 ms.
Compilation is a major cold-start cost: the fused run compiled three rollout
variants and two learner variants, and the persistent compilation cache was
not active. The GPU trace showed frequent small GEMM, fused elementwise, and
reduction kernels, but did not isolate target/online passes or auxiliary
losses. Do not add another replay buffer based on these results.
See
[`exp_62_26-12-28_17-00-57_summary.md`](docs/experiment_reports/exp_62_26-12-28_17-00-57_summary.md).

**NumPy/Torch vs full-JAX 5K comparison (exp63):** Against the original
NumPy/Gymnasium environment and Torch MAIC path, the fused full-JAX path
completed the no-evaluation 5K training loop in 19.61 s versus 34.31 s
(1.75x; same seed and nearly identical `t_env`). Warm runner and learner
medians were 6.14 ms and 15.38 ms for full JAX, versus 104.57 ms and
167.27 ms for NumPy/Torch. The Torch baseline ran its model/learner on the
RTX 2060; it selected no JAX environment, controller, or learner, although
the installed JAX module is imported by the runner registry. Rollout/update
counts differed slightly (44/172 versus 42/164), and no evaluation was run.
See
[`exp_63_26-12-28_18-34-20_summary.md`](docs/experiment_reports/exp_63_26-12-28_18-34-20_summary.md).

**Fixed-shape learner and compilation cache follow-up:** JAX batches are now
padded to the configured episode length while a valid-length guard skips the
trailing recurrent suffix and clips TD-loss masking to the original truncated
boundary. A focused test matches one padded update against its original
truncated shape, including parameters, BatchNorm/target state, optimizer
state, and logged losses. The JAX cache directory is configurable in
`maic_jax.yaml` and can be disabled with `null`. A 400-step CUDA integration
run completed; after committing learner state to the selected device, it used
one `jit_update` signature, and a fresh process loaded that executable from
the persistent cache. The existing runner still compiles multiple rollout
signatures. A profile trace contains the new target/online, MI/entropy,
gradient, and optimizer scope labels in XPlane metadata, but per-scope
durations have not yet been extracted.

**Initial learning-equivalence check:** A focused one-update test transfers
identical PyTorch weights, BatchNorm state, QMIX state, and batch to both
learners, and uses deterministic latent means so both backends see the same
sample path. Updated online/target weights, mixer weights, and shared training
metrics match within `rtol=1e-3`, `atol=1e-5`. This is a controlled single-step
check, not stochastic or multi-seed learning-curve equivalence; those remain
the next validation.
