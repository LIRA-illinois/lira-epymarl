# Extended Python MARL framework - EPyMARL
Additions on this repository
- Wandb sweeps for hyperparameter tuning
- Additional algorithms (LICA, Dr. Reinforce-R)
- Support for gym_multigrid environments:
```sh
python3 src/main.py --config=mappo --env-config=gym_multigrid with env_args.key="multigrid-collect-respawn-v0" seed=9405
```
Tested environment keys:

  - multigrid-collect-v0
  - multigrid-collect-quadrants-v0
  - multigrid-collect-rooms-v0
  - multigrid-collect-rooms-fixed-horizon-v0
  - multigrid-collect-rooms-respawn-v0
  - multigrid-collect-respawn-v0


## Project setup
This project assumes the use of Ubuntu 22.04 as the operating system. Some commands below may not work on other operating systems or may require significant modification.

1. Install the following software on your computer
    - VS Code (the IDE for this project)
        - [Installation instructions](https://code.visualstudio.com/docs/setup/setup-overview)
    - Git (for project code version control)
        - [Installation instructions](https://git-scm.com/downloads)


1. Clone this repo and any submodules

    ```bash
    git clone --recurse-submodules https://github.com/LIRA-illinois/lira-epymarl.git
    ```

1. Install the project's dependencies
    - Lab computer instructions
      ```bash
      # cd to the project root
      cd lira-epymarl

      # Install pyenv using instructions from github.com/pyenv/pyenv
      # This project uses pyenv because it allows each user to easily control which versions of Python are used for each of their projects

      # Install Python using pyenv
      pyenv install 3.12.15 # (higher versions may have compatibility issues with Sacred)
      pyenv local 3.12.15 # set the version of Python to be used for this project

      # Install poetry inside this project's venv so it does not affect the global python installation
      # NOTE: Use `python`, not `python3` here so pyenv uses this project's local version of Python set above
      python -m venv .venv

      # Activate the venv
      source .venv/bin/activate

      # Install poetry inside the venv
      # NOTE: this ensures that the pyenv version of python is used to set up the project
      pip install poetry

      # Create lock file and install Python packages
      poetry lock
      poetry install

      ```

    - Campus cluster instructions
      ```bash
      # cd to the project root
      cd lira-epymarl

      # Python is already installed on the cluster, so just use that

      # Install poetry inside this project's venv so it does not affect the global python installation
      # NOTE: the command here is python3 and not python (compared to the lab computer setup)
      python3 -m venv .venv

      # and the rest of the steps are the same as the lab computer
      # Activate the venv
      source .venv/bin/activate

      # Install poetry inside the venv
      # NOTE: this ensures that the pyenv version of python is used to set up the project
      pip install poetry

      # Create lock file and install Python packages
      poetry lock
      poetry install

      ```


### Makefile

- There a ton of helper commands in `Makefile`, check them out.

### Ray-distributed environment workers

The optional `parallel_ray` runner creates node-pool actors and asks Ray to
spread them across available nodes. Each actor owns a local
`SharedMemoryParallelRunner` with `ray_envs_per_node` environment processes and
a separate `EpisodeBatch`.
The actor receives a CPU policy snapshot, runs its local batch to completion,
and sends one batch back to the head. The head merges node batches and returns
one batch through the existing `runner.run(...)` interface. The learner, replay
buffer, and W&B logger stay in the process that runs `src/main.py`; remote
actors never initialize W&B. Install Ray with
`pip install -r marl/setup/ray_requirements.txt`, then select the runner and
provide a memory reservation based on a measured environment-worker peak:

```sh
python src/main.py --config=mappo --env-config=gym_multigrid with \
  env_args.key="multigrid-collect-v0" runner=parallel_ray \
  ray_address=auto ray_envs_per_node=4 ray_memory_per_env_gb=2.0
```

Omit `ray_address` to start a local Ray runtime. `batch_size_run` is the total
number of parallel environments across the cluster; `ray_envs_per_node`
controls how many local processes each node actor creates. `ray_cpus_per_env`
defaults to `1.0`. Ray reserves all node pools together and spreads them across
available nodes (multiple pools may share a node if necessary); if the complete
pool cannot fit, startup waits up to `ray_worker_start_timeout_s` before
failing. Memory reservations are scheduler resources, not operating-system
limits. Include environment-process overhead in `ray_memory_per_env_gb`, set
`ray_node_overhead_memory_gb` conservatively, and account separately for each
head-process learner and replay buffer when running multiple experiments.

Each node uses local shared memory between its runner and environment
processes, so observations and actions do not cross the network per timestep.
Only the completed node batch crosses back to the head. Benchmark throughput
and memory use with the target environment and cluster before scaling up.
Environment packages and their dependencies must be available on every Ray
worker node.

Run the opt-in two-pool local training demo with:

```sh
RUN_RAY_INTEGRATION=1 python -m pytest -q -s \
  tests/test_ray_parallel_runner.py \
  -k local_ray_runs_and_merges_multiple_environment_pools
```

This starts a tiny hallway task with two Ray pools (one environment each), runs
real training updates, and checks merged batch size and environment-step
accounting. One run produced:

```text
Recent Stats | t_env: 25 | Episode: 8
return_mean: 0.7083  task_completed_mean: 0.5000
```

These are recent training-rollout statistics, not held-out evaluation results;
the short run is for exercising the execution path, not measuring policy
quality. The run may overshoot `t_max` because it finishes a whole batch of
episodes. This local smoke does not validate multi-node placement or networking.
On Python 3.12, the smoke has also emitted `resource_tracker` warnings when
worker processes exit after the owning actor unlinks shared-memory blocks; the
run completes, but this cleanup warning remains under investigation.

#### How rollout parallelization works

`batch_size_run` is the total number of environments. Ray reserves one
placement-group bundle for each pool, with `ray_envs_per_node` environments
per pool. Each actor owns a `SharedMemoryParallelRunner`, so its environment
processes exchange observations and actions through node-local shared memory.
For each batch, the head sends a CPU policy snapshot to each actor; actors run
complete episodes locally and return their `EpisodeBatch` plus statistics.
The head merges those batches, adds them to the normal replay buffer, and
performs learner updates. Thus network traffic is batch-oriented rather than
per-timestep. Learning, replay, and W&B remain on the head; this distributes
environment sampling, not learner updates or independent experiment trials.


### Resuming per-communication-level policy training

For hierarchical runs using `low_level_policy_strategy: per_comms_level`, set
`save_model: true` to persist each budget worker's model, optimizer, target
network, and training timestep under its seed-specific artifact directory. To
continue a run, set `hierarchical.resume` to `latest` or
`specific_timestep` (with `hierarchical.resume_timestep`) and set the
top-level `resume_artifact_root` to the prior scenario artifact root, for
example `results/hierarchical_artifacts/<prior-run-id>/01`. Grid search adds
the current seed directory automatically. `t_max` is the new total training
target, so it must be greater than the selected checkpoint timestep.
Use a project-relative source path when launching with `c=ray`.

Resume validates the seed, communication budget, task contexts, and policy
configuration before loading. The replay buffer and random-number-generator
state start fresh; the learner and optimizer state are restored. With the
multi-host `c=ray` backend, the controller caches completed checkpoint bundles
under `results/ray_resume_cache` and stages them through Ray to the worker nodes,
so those nodes do not need shared filesystems. Keep that controller-side cache
available when launching a continuation.


### Updating submodues

- To add an environment submodule (in this example, REPO_NAME) to the project, run the following in the project root:

```bash
git submodule add https://github.com/LIRA-Illinois/REPO_NAME.git submodules/REPO_NAME
```


Using an environment as a submodule means taking a few extra steps when commiting and pushing changes to code in the submodule. This section uses lb-foraging as an example.

1. Make changes to the submodule code (e.g., add a new feature to lb-foraging)

1. Add, commit, and push to the submodule's remote repository

    ```[bash]
    cd src/lira-epymarl/src/envs/lb-foraging
    git add .
    git commit -m "commit message"
    git push
    ```

1. Update the "host" repository (lira-epymarl) to track the updated submodule's code

    ```[bash]
    # from the project root
    git add src/lira-epymarl/src/envs/lb-foraging
    git commit -m "updated lb-foraging"
    git push
    ```





## Original EPyMARL Readme
EPyMARL is  an extension of [PyMARL](https://github.com/oxwhirl/pymarl), and includes
- **New!** Support for training in environments with individual rewards for all agents (for all algorithms that support such settings)
- **New!** Updated EPyMARL to use maintained [Gymnasium](https://gymnasium.farama.org/index.html) library instead of deprecated OpenAI Gym version 0.21.
- **New!** Support for new environments: native integration of [PettingZoo](https://pettingzoo.farama.org/), [VMAS](https://github.com/proroklab/VectorizedMultiAgentSimulator), [matrix games](https://github.com/uoe-agents/matrix-games), [SMACv2](https://github.com/oxwhirl/smacv2), and [SMAClite](https://github.com/uoe-agents/smaclite)
- **New!** Support for logging to [weights and biases (W&B)](https://wandb.ai/)
- **New!** We added a simple plotting script to visualise run data
- Additional algorithms (IA2C, IPPO, MADDPG, MAA2C and MAPPO)
- Option for no-parameter sharing between agents (original PyMARL only allowed for parameter sharing)
- Flexibility with extra implementation details (e.g. hard/soft updates, reward standarization, and more)
- Consistency of implementations between different algorithms (fair comparisons)

See our blog post here: https://agents.inf.ed.ac.uk/blog/epymarl/

## Update as of *July 2024*!

### Update to Gymnasium
It became increasingly difficult to install and rely on the deprecated OpenAI Gym version 0.21 EPyMARL previously depended on, so we moved EPyMARL to use the maintained [Gymnasium](https://gymnasium.farama.org/index.html) library and API. This move required updating of several environments that were built to work with EPyMARL's `gymma` wrapper, including [level-based foraging](https://github.com/uoe-agents/lb-foraging) and [multi-robot warehouse](https://github.com/uoe-agents/robotic-warehouse). Alongside this update to EPyMARL, we therefore also updated these environments as well as [SMAClite](https://github.com/uoe-agents/smaclite), [matrix games](https://github.com/uoe-agents/matrix-games), and wrote wrappers to maintain compatibility with [SMAC](https://github.com/oxwhirl/smac) and added integration for [SMACv2](https://github.com/oxwhirl/smacv2). We hope these changes will simplify integration of new environments and ensure that EPyMARL remains usable for a longer time.

To use the legacy version of EPyMARL with OpenAI Gym version 0.21, please use the previous version `v1.0.0` of EPyMARL.

For more information on how to install and run experiments in these environments, see [the documentation here](#installation--run-instructions).


### Support for training in environments with individual rewards for all agents
Previously EPyMARL only supported training of MARL algorithms in common-reward environments. To support environments which naturally provide individual rewards for agents (e.g. LBF and RWARE), we previously scalarised the rewards of all agents using a sum operation to obtain a single common reward that was then given to all agents. We are glad to announce that EPyMARL now supports training in general-sum reward environments (for all algorithms that are sound to train in general-sum reward settings)!

- **Algorithms that support general-sum reward envs**: IA2C, IPPO, MAA2C, MAPPO, IQL, PAC
- Algorithms that only support common-reward envs: COMA, VDN, QMIX, QTRAN

By default, EPyMARL runs experiments with common rewards (as done previously). To run an experiment with individual rewards for all agents, set `common_reward=False`. For example to run MAPPO in a LBF task with individual rewards:
```sh
python src/main.py --config=mappo --env-config=gymma with env_args.time_limit=50 env_args.key="lbforaging:Foraging-8x8-2p-3f-v3" common_reward=False
```
When using the `common_reward=True` setup in environments which naturally provide individual rewards, by default we scalarise the rewards into a common reward by summing up all rewards. This is now configurable and we support the mean operation as an alternative scalarisation. To use the mean scalarisation, set `reward_scalarisation="mean"`.

### Weights and Biases (W&B) Logging
We now support logging to W&B! To log data to W&B, you need to install the library with `pip install wandb` and setup W&B (see their [documentation](https://docs.wandb.ai/quickstart)). After, follow [our instructions](#weights-and-biases).

### Plotting script
We have added a simple plotting script under `plot_results.py` to load data from sacred logs and visualise them for executed experiments. For more details, see [the documentation here](#plotting).


## Update as of *15th July 2023*!
We have released our _Pareto Actor-Critic_ algorithm, accepted in TMLR, as part of the E-PyMARL source code.

Find the paper here: https://arxiv.org/abs/2209.14344

Pareto-AC (Pareto-AC), is an actor-critic algorithm that utilises a simple principle of no-conflict games (and, in turn, cooperative games with identical rewards): each agent can assume the others will choose actions that will lead to a Pareto-optimal equilibrium.
Pareto-AC works especially well in environments with multiple suboptimal equilibria (a problem is also known as relative over-generalisation). We have seen impressive results in a diverse set of multi-agent games with suboptimal equilibria, including the matrix games of the MARL benchmark, but also LBF variations with high penalties.

PAC introduces additional dependencies specified in `pac_requirements.txt`. To install its dependencies, run
```sh
pip install -r pac_requirements.txt
```

To run Pareto-AC in an environment, for example the Penalty game, you can run:
```sh
python src/main.py --config=pac_ns --env-config=gymma with env_args.time_limit=1 env_args.key=matrixgames:penalty-100-nostate-v0
```

# Table of Contents
- [Extended Python MARL framework - EPyMARL](#extended-python-marl-framework---epymarl)
- [Table of Contents](#table-of-contents)
- [Installation & Run instructions](#installation--run-instructions)
  - [Installing Dependencies](#installing-dependencies)
  - [Benchmark Paper Experiments](#benchmark-paper-experiments)
  - [Experiments in SMACv2 and SMAClite](#experiments-in-smacv2-and-smaclite)
  - [Experiments in PettingZoo and VMAS](#experiments-in-pettingzoo-and-vmas)
  - [Registering and Running Experiments in Custom Environments](#registering-and-running-experiments-in-custom-environments)
- [Experiment Configurations](#experiment-configurations)
- [Run a hyperparameter search](#run-a-hyperparameter-search)
- [Logging](#logging)
  - [Weights and Biases](#weights-and-biases)
- [Saving and loading learnt models](#saving-and-loading-learnt-models)
  - [Saving models](#saving-models)
  - [Loading models](#loading-models)
- [Plotting](#plotting)
- [Citing PyMARL and EPyMARL](#citing-pymarl-and-epymarl)
- [License](#license)

# Installation & Run instructions

## Installing Dependencies

To install the dependencies for the codebase, clone this repo and run:
```sh
pip install -r requirements.txt
```

To install a set of supported environments, you can use the provided `env_requirements.txt`:
```sh
pip install -r env_requirements.txt
```
which will install the following environments:
- [Level Based Foraging](https://github.com/uoe-agents/lb-foraging)
- [Multi-Robot Warehouse](https://github.com/uoe-agents/robotic-warehouse)
- [PettingZoo](https://github.com/Farama-Foundation/PettingZoo) (used for the multi-agent particle environment)
- [VMAS](https://github.com/proroklab/VectorizedMultiAgentSimulator)
- [Matrix games](https://github.com/uoe-agents/matrix-games)
- [SMAC](https://github.com/oxwhirl/smac)
- [SMACv2](https://github.com/oxwhirl/smacv2)
- [SMAClite](https://github.com/uoe-agents/smaclite)

To install these environments individually, please see instructions in the respective repositories. We note that in particular SMAC and SMACv2 require a StarCraft II installation with specific map files. See their documentation for more details.

Note that the [PAC algorithm](#update-as-of-15th-july-2023) introduces separate dependencies. To install these dependencies, use the provided requirements file:
```sh
pip install -r pac_requirements.txt
```
## Installation issues
After the basic installation steps, you may need to install libspatialite. You will also need to remove and reinstall rtree
```sh
conda install -c conda-forge libspatialindex
```
```sh
pip uninstall rtree -y && pip install rtree==1.0.0  # smaclite 0.0.1 requires Rtree==1.0.0
```

## Benchmark Paper Experiments

In ["Benchmarking Multi-Agent Deep Reinforcement Learning Algorithms in Cooperative Tasks"](https://arxiv.org/abs/2006.07869) we introduce the Level-Based Foraging (LBF) and Multi-Robot Warehouse (RWARE) environments, and additionally evaluate in SMAC, Multi-agent Particle environments, and a set of matrix games. After installing these environments (see instructions above), we can run experiments in these environments as follows:

Matrix games:
```sh
python src/main.py --config=qmix --env-config=gymma with env_args.time_limit=25 env_args.key="matrixgames:penalty-100-nostate-v0"
```

LBF:
```sh
python src/main.py --config=qmix --env-config=gymma with env_args.time_limit=50 env_args.key="lbforaging:Foraging-8x8-2p-3f-v3"
```

RWARE:
```sh
python src/main.py --config=qmix --env-config=gymma with env_args.time_limit=500 env_args.key="rware:rware-tiny-2ag-v2"
```

MPE:
```sh
python src/main.py --config=qmix --env-config=gymma with env_args.time_limit=25 env_args.key="pz-mpe-simple-spread-v3"
```
Note that for the MPE environments tag (predator-prey) and adversary, we provide pre-trained prey and adversary policies. These can be used to control the respective agents to make these tasks fully cooperative (used in the paper) by setting `env_args.pretrained_wrapper="PretrainedTag"` or `env_args.pretrained_wrapper="PretrainedAdversary"`.

SMAC:
```sh
python src/main.py --config=qmix --env-config=sc2 with env_args.map_name="3s5z"
```

Below, we provide the base environment and key / map name for all the environments evaluated in the "Benchmarking Multi-Agent Deep Reinforcement Learning Algorithms in Cooperative Tasks":

- Matrix games: all with `--env-config=gymma with env_args.time_limit=25 env_args.key="..."`
  - Climbing: `matrixgames:climbing-nostate-v0`
  - Penalty $k=0$: `matrixgames:penalty-0-nostate-v0`
  - Penalty $k=-25$: `matrixgames:penalty-25-nostate-v0`
  - Penalty $k=-50$: `matrixgames:penalty-50-nostate-v0`
  - Penalty $k=-75$: `matrixgames:penalty-75-nostate-v0`
  - Penalty $k=-100$: `matrixgames:penalty-100-nostate-v0`
- LBF: all with `--env-config=gymma with env_args.time_limit=50 env_args.key="..."`
  - 8x8-2p-2f-coop: `lbforaging:Foraging-8x8-2p-2f-coop-v3`
  - 8x8-2p-2f-2s-coop: `lbforaging:Foraging-2s-8x8-2p-2f-coop-v3`
  - 10x10-3p-3f: `lbforaging:Foraging-10x10-3p-3f-v3`
  - 10x10-3p-3f-2s: `lbforaging:Foraging-2s-10x10-3p-3f-v3`
  - 15x15-3p-5f: `lbforaging:Foraging-15x15-3p-5f-v3`
  - 15x15-4p-3f: `lbforaging:Foraging-15x15-4p-3f-v3`
  - 15x15-4p-5f: `lbforaging:Foraging-15x15-4p-5f-v3`
- RWARE: all with `--env-config=gymma with env_args.time_limit=500 env_args.key="..."`
  - tiny 2p: `rware:rware-tiny-2ag-v2`
  - tiny 4p: `rware:rware-tiny-4ag-v2`
  - small 4p: `rware:rware-small-4ag-v2`
- MPE: all with `--env-config=gymma with env_args.time_limit=25 env_args.key="..."`
  - simple speaker listener: `pz-mpe-simple-speaker-listener-v4`
  - simple spread: `pz-mpe-simple-spread-v3`
  - simple adversary: `pz-mpe-simple-adversary-v3` with additional `env_args.pretrained_wrapper="PretrainedAdversary"`
  - simple tag: `pz-mpe-simple-tag-v3` with additional `env_args.pretrained_wrapper="PretrainedTag"`
- SMAC: all with `--env-config=sc2 with env_args.map_name="..."`
  - 2s_vs_1sc: `2s_vs_1sc`
  - 3s5z: `3s5z`
  - corridor: `corridor`
  - MMM2: `MMM2`
  - 3s_vs_5z: `3s_vs_5z`

## Experiments in SMACv2 and SMAClite

EPyMARL now supports the new SMACv2 and SMAClite environments. We provide wrappers to integrate these environments into the Gymnasium interface of EPyMARL. To run experiments in these environments, you can use the following exemplary commands:

SMACv2:
```sh
python src/main.py --config=qmix --env-config=sc2v2 with env_args.map_name="protoss_5_vs_5"
```
We provide prepared configs for a range of SMACv2 scenarios, as described in the [SMACv2 repository](https://github.com/oxwhirl/smacv2), under `src/config/envs/smacv2_configs`. These can be run by providing the name of the config file as the `env_args.map_name` argument. To define a new scenario, you can create a new config file in the same format as the provided ones and provide its name as the `env_args.map_name` argument.

SMAClite:
```sh
python src/main.py --config=qmix --env-config=smaclite with env_args.time_limit=150 env_args.map_name="MMM"
```
By default, SMAClite uses a numpy implementation of the RVO2 library for collision avoidance. To instead use a faster optimised C++ RVO2 library, follow the instructions of [this repo](https://github.com/micadam/SMAClite-Python-RVO2) and provide the additional argument `env_args.use_cpp_rvo2=True`.

## Experiments in PettingZoo and VMAS

EPyMARL supports the PettingZoo and VMAS libraries for multi-agent environments using wrappers. To run experiments in these environments, you can use the following exemplary commands:

PettingZoo:
```sh
python src/main.py --config=qmix --env-config=gymma with env_args.time_limit=25 env_args.key="pz-mpe-simple-spread-v3"
```

VMAS:
```sh
python src/main.py --config=qmix --env-config=gymma with env_args.time_limit=150 env_args.key="vmas-balance"
```

## Registering and Running Experiments in Custom Environments

EPyMARL supports environments that have been registered with Gymnasium. If you would like to use any other Gymnasium environment, you can do so by using the `gymma` environment with the `env_args.key` argument being provided with the registration ID of the environment. Environments can either provide a single scalar reward to run common reward experiments (`common_reward=True`), or should provide one environment per agent to run experiments with individual rewards (`common_reward=False`) or with common rewards using some reward scalarisation (see [documentation](#support-for-training-in-environments-with-individual-rewards-for-all-agents) for more details).

To register a custom environment with Gymnasium, use the template below:
```python
from gymnasium import register

register(
    id="my-environment-v1",  # Environment ID.
    entry_point="myenv.environment:MyEnvironment",  # The entry point for the environment class
    kwargs={
        ...  # Arguments that go to MyEnvironment's __init__ function.
    },
)
```

After, you can run an experiment in this environment using the following command:
```sh
python src/main.py --config=qmix --env-config=gymma with env_args.time_limit=50 env_args.key="myenv:my-environment-v1"
```
assuming that the environment is registered with the ID `my-environment-v1` in the installed library `myenv`.

# Experiment Configurations

EPyMARL defines yaml configuration files for algorithms and environments under `src/config`. `src/config/default.yaml` defines default values for a range of configuration options, including experiment information (`t_max` for number of timesteps of training etc.) and algorithm hyperparameters.

Further environment configs (provided to the main script via `--env-config=...`) can be found in `src/config/envs`. Algorithm configs specifying algorithms and their hyperparameters (provided to the main script via `--config=...`) can be found in `src/config/algs`. To change hyperparameters or define a new algorithm, you can modify these yaml config files or create new ones.

## Aggregate-run high-level policy analysis

For hierarchical experiments with `hl_task` evaluations, running a post-processing configuration with `post_processing: aggregate_runs` also solves the high-level communication policy across task-completion specifications. By default, it sweeps `p_c` from `0.00` to `0.95` in increments of `0.05`; set `postprocess_success_rate_specs` in the post-processing configuration to use a different list.

The analysis compares the optimized per-task communication policy with a fixed-communication baseline. It saves one CSV per formulation, a `success_vs_cost` PNG/PDF, and the solved task and communication-budget policies under `results/high_level_policy_analysis/<time_id>_postprocess/<map_name>/`. The cost curves are also logged to the aggregate W&B post-processing run.

# Run a hyperparameter search

We include a script named `search.py` which reads a search configuration file (e.g. the included `search.config.example.yaml`) and runs a hyperparameter search in one or more tasks. The script can be run using
```shell
python search.py run --config=search.config.example.yaml --seeds 5 locally
```
In a cluster environment where one run should go to a single process, it can also be called in a batch script like:
```shell
python search.py run --config=search.config.example.yaml --seeds 5 single 1
```
where the 1 is an index to the particular hyperparameter configuration and can take values from 1 to the number of different combinations.

## Running grid searches on a Ray cluster

The `ray` workflow uses Ray to coordinate independent grid-search runs across computers. Commit and distribute `poetry.lock` so each computer resolves the same dependency versions, then run `poetry install --with ray` on the driver and each cluster node. Configure the computers in `experiments/lab_hosts.yaml` for experiment scheduling, and copy [the Ray cluster example](experiments/ray_cluster.example.yaml) to the gitignored `experiments/ray_cluster.yaml`. In that file, set `provider.head_ip` to the head computer's address, list the other computers under `provider.worker_ips`, and update the SSH user, private-key path, token destination, and Ray executable paths to match the machines.

```sh
mkdir -p ~/.ray && chmod 700 ~/.ray
.venv/bin/ray get-auth-token --generate >/dev/null
chmod 600 ~/.ray/auth_token
make ray-check-hosts
make ray-up
```

Ray's local cluster provider uses SSH and the configured IP list to start the head and workers; `file_mounts` distributes the same token to each node. `make ray-up` uses autoscaler v1 with Ray 2.59 because v2 treated the head as satisfying the local provider's worker minimum in this setup. Use `make ray-status` and `make ray-nodes` to inspect the cluster, and `make ray-down` to stop it. Run cluster commands from the configured head so the checkout and token are also available to grid-search commands there. Ray token authentication does not encrypt cluster traffic, so keep Ray ports restricted to a trusted network or firewall. The dashboard remains bound to localhost by default; use `ray dashboard experiments/ray_cluster.yaml` for an SSH tunnel. Run the grid search on the head node with `--ray-address=auto`, or provide a reachable Ray address with `--ray-address=host:port`.

Configure each computer's Ray node IP, absolute checkout path, default runner count, and GPU IDs in the shared `experiments/lab_hosts.yaml`. Set `max_runners` to the highest concurrency permitted on that host; it defaults to `n_runners`, must be at least the runner target, and cannot exceed the node's advertised CPU capacity. This is the cluster-wide capacity config: every concurrent experiment must use the same `--lab-hosts-config`. Each runner task reserves one `max_runners` share of that node's Ray memory resource, so Ray accounts for runner tasks across all connected experiment drivers and will not schedule more than the shared cap. This is a scheduling reservation, not a hard process memory limit. The local inventory is gitignored. Each configured host must already be a live node in the Ray cluster and have a `.venv` checkout. Tracked local edits stop the update rather than being overwritten. Before any run starts, Ray tasks fast-forward each root repository and check out the recursive submodule commits pinned by it; changes to run remotely must be committed and pushed first. The preflight checks matching Python major versions and identical `poetry.lock` files; it ignores unrelated installed tooling. Ray 2.59's cluster check is stricter: by default it requires matching Python patch versions, while `RAY_DEFAULT_PYTHON_VERSION_MATCH_LEVEL=minor` permits patch differences but still requires the same major and minor versions. Set that variable on the head and workers before starting Ray if the hosts use different patch versions. Python minor-version differences such as 3.12 versus 3.13 are still rejected by Ray.

Each experiment uses `experiments/<experiment>/cluster_config.yaml` for cluster-specific settings. Existing Slurm settings remain in that file; for Ray, add a `ray_cluster.hosts` section containing each host name and that experiment's `n_runners`. Keep host paths, GPU IDs, and shared `max_runners` caps in `experiments/lab_hosts.yaml`. Set `n_runners: 0` to leave a host idle for that experiment. For example, exp_47's configuration can include:

```yaml
ray_cluster:
  hosts:
    - name: jaye-pc
      n_runners: 2
    - name: ganymede
      n_runners: 3
```

The launcher reads `cluster_config.yaml` from the experiment directory automatically, so no additional flag is needed. If `ray_cluster` is present, it must list every host in the shared inventory exactly once, and each target must not exceed that host's `max_runners`. If the section is absent, the shared inventory's `n_runners` values remain the default.

Run a search with:
```sh
python src/experiments/grid_search_experiment.py -e exp_46 --computer ray
make run_experiment e=64 c=ray
```

To fast-forward the checkouts on currently live configured cluster nodes without starting an experiment, run `python src/experiments/ray_nodes_git_update.py`. It uses the same host inventory and Ray cluster, skips offline hosts, refuses tracked local edits, and does not reset or clean repositories; untracked and ignored result files are left alone.

To manually upload offline W&B runs from configured computers currently connected
to Ray, run `python -m src.experiments.ray_wandb_sync`. It executes `wandb sync`
on each selected computer, so each must have W&B installed and authenticated.
Run `python -m src.experiments.ray_wandb_sync --dry-run` to list matching
`offline-run-*` folders first, or add `--host titan` (repeatable) to target
specific computers. Uploads run in parallel, with a cluster-wide limit of five
at a time by default; use `--parallelism 2` to reduce it. This uploads directly
from the computers to W&B; it does not copy run files between computers. Finish
the runs before syncing them.

Generated commands remain in one queue on each driver/head and are dispatched round-robin to any configured host with an open per-experiment runner slot. Each experiment's `n_runners` controls how much work that experiment submits. The shared `max_runners` memory reservations are enforced by Ray's node resource accounting across concurrent experiments; submitted tasks that exceed currently available resources wait in Ray rather than running above the cap. While a grid search is running, change `n_runners` under `ray_cluster.hosts` in that experiment's `cluster_config.yaml`; the scheduler checks it every five seconds. Lowering the target does not cancel submitted tasks; it stops replenishing that experiment's host slots until its in-flight task count is below the new target. Raising it allows that experiment to submit more work, up to the shared cap. The driver logs in-flight counts per host and the number of commands still queued. Host identity, project paths, GPU settings, and `max_runners` are fixed for a run. Do not change shared capacity settings while experiments are active, and do not use different `lab_hosts.yaml` capacity values for concurrent experiments, or their per-task reservations will no longer represent one shared cap. Invalid live target updates are reported and the last valid limits remain in effect. Memory reservations are scheduling hints, not hard process limits, so a command can still trigger the node's OOM killer. A failed or OOM-killed task is reported as a failed command; the remaining commands continue, and W&B syncing is still attempted. GPU IDs are assigned round-robin per host by each experiment; set `gpus: []` for a CPU-only host. With W&B enabled, Ray sync tasks run on each host after all its command tasks finish and upload only new offline run folders. Authenticate W&B on every host beforehand with `wandb login`; use `--no-wandb-sync` to disable automatic syncing. Pass `--ray-dashboard` to open the connected cluster's dashboard once run tasks have been submitted.

# Logging

By default, EPyMARL will use sacred to log results and models to the `results` directory. These logs include configuration files, a json of all metrics, a txt file of all outputs and more. Additionally, EPyMARL can log data to tensorboard files by setting `use_tensorboard: True` in the yaml config. We also added support to log data to [weights and biases (W&B)](https://wandb.ai/) with instructions below.

## Weights and Biases

First, make sure to install W&B and follow their instructions to authenticate and setup your W&B library (see the [quickstart guide](https://docs.wandb.ai/quickstart) for more details).

To tell EPyMARL to log data to W&B, you then need to specify the following parameters in [your configuration](#experiment-configurations):
```yaml
use_wandb: True # Log results to W&B
wandb_team: null # W&B team name
wandb_project: null # W&B project name
```
to specify the team and project you wish to log to within your account, and set `use_wandb=True`. By default, we log all W&B runs in "offline" mode, i.e. the data will only be stored locally and can be uploaded to your W&B account via `wandb sync ...`. To directly log runs online, please specify `wandb_mode="online"` within the config.

We also support logging all stored models directly to W&B so you can download and inspect these from the W&B online dashboard. To do so, use the following config parameters:
```yaml
wandb_save_model: True # Upload model artifacts to W&B (requires use_wandb=True)
save_model: True # Save periodic learner checkpoints locally
save_model_interval: 50000
```
`save_model=True` enables periodic learner checkpoints. Uploading those checkpoints requires `use_wandb=True` and `wandb_save_model=True`. Unified hierarchical runs also upload their final policy weights and calibration bundle when W&B model saving is enabled.

# Saving and loading learnt models

## Saving models

You can save the learnt models to disk by setting `save_model = True`, which is set to `False` by default. The frequency of saving models can be adjusted using `save_model_interval` configuration. Models will be saved in the result directory, under the folder called *models*. The directory corresponding each run will contain models saved throughout the experiment, each within a folder corresponding to the number of timesteps passed since starting the learning process.

## Loading models

Learnt models can be loaded using the `checkpoint_path` and `load_step` parameters. `checkpoint_path` should point to a directory stored for a run by epymarl as stated above. The pointed-to directory should contain sub-directories for various timesteps at which checkpoints were stored. If `load_step` is not provided (by default `load_step=0`) then the last checkpoint of the pointed-to run is loaded. Otherwise the checkpoint of the closest timestep to `load_step` will be loaded. After loading, the learning will proceed from the corresponding timestep.

To only evaluate loaded models without any training, set the `checkpoint_path` and `load_step` parameters accordingly for the loading, and additionally set `evaluate=True`. Then, the loaded checkpoint will be evaluated for `test_nepisode` episodes before terminating the run.

## Choosing between gpus in your machine

To control which GPU your experiment is running on, run your command with CUDA_VISIBLE_DEVICES="gpu id" in the beginning:
```shell
CUDA_VISIBLE_DEVICES=0 python src/main.py --config=dissc_II_v0_041_vmas --env-config=gymma with env_args.key=vmas-balance env_args.time_limit=150 env_args.n_agents=50 seed=101
```
Similarly for running wandb sweeps:

```shell
CUDA_VISIBLE_DEVICES=0 wandb sweep src/search.config.wandb.mappo.yaml
CUDA_VISIBLE_DEVICES=0 wandb agent ...
```

# Plotting

The plotting script provided as `plot_results.py` supports plotting of any logged metric, can apply simple window-smoothing, aggregates results across multiple runs of the same algorithm, and can filter which results to plot based on algorithm and environment names.

If multiple configs of the same algorithm exist within the loaded data and you only want to plot the best config per algorithm, then add the `--best_per_alg` argument! If this argument is not set, the script will visualise all configs of each (filtered) algorithm and show the values of the hyperparameter config that differ across all present configs in the legend.

# Citing EPyMARL and PyMARL

The Extended PyMARL (EPyMARL) codebase was used in [Benchmarking Multi-Agent Deep Reinforcement Learning Algorithms in Cooperative Tasks](https://arxiv.org/abs/2006.07869).

*Georgios Papoudakis, Filippos Christianos, Lukas Schäfer, & Stefano V. Albrecht. Benchmarking Multi-Agent Deep Reinforcement Learning Algorithms in Cooperative Tasks, Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks (NeurIPS), 2021*

In BibTeX format:

```tex
@inproceedings{papoudakis2021benchmarking,
   title={Benchmarking Multi-Agent Deep Reinforcement Learning Algorithms in Cooperative Tasks},
   author={Georgios Papoudakis and Filippos Christianos and Lukas Schäfer and Stefano V. Albrecht},
   booktitle = {Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks (NeurIPS)},
   year={2021},
   url = {http://arxiv.org/abs/2006.07869},
   openreview = {https://openreview.net/forum?id=cIrPX-Sn5n},
   code = {https://github.com/uoe-agents/epymarl},
}
```

If you use the original PyMARL in your research, please cite the [SMAC paper](https://arxiv.org/abs/1902.04043).

*M. Samvelyan, T. Rashid, C. Schroeder de Witt, G. Farquhar, N. Nardelli, T.G.J. Rudner, C.-M. Hung, P.H.S. Torr, J. Foerster, S. Whiteson. The StarCraft Multi-Agent Challenge, CoRR abs/1902.04043, 2019.*

In BibTeX format:

```tex
@article{samvelyan19smac,
  title = {{The} {StarCraft} {Multi}-{Agent} {Challenge}},
  author = {Mikayel Samvelyan and Tabish Rashid and Christian Schroeder de Witt and Gregory Farquhar and Nantas Nardelli and Tim G. J. Rudner and Chia-Man Hung and Philiph H. S. Torr and Jakob Foerster and Shimon Whiteson},
  journal = {CoRR},
  volume = {abs/1902.04043},
  year = {2019},
}
```

# License
All the source code that has been taken from the PyMARL repository was licensed (and remains so) under the Apache License v2.0 (included in `LICENSE` file).
Any new code is also licensed under the Apache License v2.0
