"""
Run a grid search experiment, only uses wandb for logging and does not initialize
a wandb sweep or wandb agents.

Compared to a wandb sweep, assigns a unique index to each scenario and automatically
runs all scenarios in parallel across all available GPUs. Runs each command using the "screen" tool
to allow greater control over running jobs compared to wandb which only allows runs to
be stopped 1 at a time.
"""

import argparse
import ast
import datetime
import json
import shlex
import subprocess
from argparse import Namespace
from itertools import product
from math import ceil
from os import environ, getcwd, makedirs, walk
from os.path import isfile, join
from random import SystemRandom
from typing import Any, Literal

import numpy as np
import pandas as pd
import yaml
from pandas.core.frame import DataFrame

from src.experiments.ram_estimation import estimate_runner_ram_gb
from src.experiments.ray_cluster import RayCluster
from src.experiments.slurm_config import (
    Computers,
    get_slurm_args,
    get_slurm_config_lines,
)
from src.main import main
from src.simulation.hierarchical_config import (
    LowLevelMode,
    LowLevelPolicyStrategy,
    UnifiedRunIdentity,
    extract_unified_hierarchical_config,
    is_unified_hierarchical_scenario,
)
from src.simulation.hierarchical_evaluation import write_seed_postprocessing
from src.utils.utils import is_debugger_active, string_inputs_to_list


class GridSearch(object):
    venv_activate_path = join(".venv", "bin", "activate")
    basic_config_params: list[str] = ["config", "env-config"]

    tmux_prefix = [
        "tmux",
        "new",
        "-d",
        "-s",
    ]

    script_path = join("src", "main.py")
    default_table_params: set[str] = {"env_args.map_name"}

    def __init__(self) -> None:
        self.args = self._parse_args()
        self.args.debug = is_debugger_active() or getattr(self.args, "debug")

        self.exp_dir = join("experiments", self.args.experiment)
        # self.exp_dir = join(self.project_dir, "experiments", self.args.experiment)
        self.job_dir = join(self.exp_dir, "jobs")
        makedirs(self.job_dir, exist_ok=True)

        # setup
        config_path = join(self.exp_dir, "exp_config.yaml")
        with open(config_path, "r", encoding="utf8") as f:
            full_config: dict = yaml.safe_load(f)

        config = full_config["parameters"]
        conditional_config = full_config.get("conditional_parameters", None)
        if self.args.post_processing is not None:
            if self.args.time_id is None:
                raise ValueError("--post-processing requires an explicit --time-id")
            config["post_processing"] = {"values": [self.args.post_processing]}
            config["time_id"] = {"values": [self.args.time_id]}
        elif self.args.time_id is not None:
            if not config.get("post_processing", {}).get("values"):
                raise ValueError(
                    "--time-id can only override a configured post-processing run"
                )
            config["time_id"] = {"values": [self.args.time_id]}

        if self.args.debug:
            debug_values = {
                "t_max": 100000,
                "test_nepisode": 1,
                "n_test_replays_save": 1,
            }
            for parameter, value in debug_values.items():
                config[parameter] = {"values": [value]}

        # generate a unique time id for this experiment
        if config.get("time_id", False):
            time_id = config.get("time_id")["values"][0]
            # do not create a new wandb run if time_id provided, likely doing post-processing
            # with its own specialized logging
            config["use_wandb"] = {"values": [False]}

        else:
            time_id = f"{self.args.experiment}_{datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')[2:]}"

        post_processing = config.get("post_processing")
        if post_processing is not None and post_processing.get("values"):
            self._run_post_processing(
                config=config,
                conditional_config=conditional_config,
                time_id=time_id,
                run_priority=full_config.get("run_priority"),
            )
            return

        # get seeds
        if config.get("seed"):
            seeds = config.pop("seed")["values"]
        else:
            n_seeds = config.pop("n_seeds")["values"][0] if config.get("n_seeds") else 5
            rng = SystemRandom()
            seeds = [rng.randint(0, 1000000) for _ in range(n_seeds)]

        """
        # check if running bisimulation test
        if base_config.get("env_bisimulation_test", False):
            env_bisimulation_test = base_config.pop(
                "env_bisimulation_test"
            )["values"][0]
            # add save_replay_buffer to the config so you can run the post-processing
            base_config["save_replay_buffer"] = {"values": ["True"]}

        else:
            env_bisimulation_test = False
        """

        scenarios, scenario_names, varied_params = self._get_scenarios(
            config,
            conditional_config,
            run_priority=full_config.get("run_priority"),
        )

        run_setups = self._get_run_setups(
            scenarios=scenarios,
            seeds=seeds,
            scenario_names=scenario_names,
            time_id=time_id,
        )

        self.ray_cluster = None
        if not self.args.debug and self.args.computer == "ray":
            self.ray_cluster = RayCluster(
                config_path=self.args.lab_hosts_config,
                ray_address=self.args.ray_address,
                sync_wandb=self.args.sync_wandb,
                open_ray_dashboard=self.args.open_ray_dashboard,
                cluster_config_path=(
                    join(self.exp_dir, "cluster_config.yaml")
                    if isfile(join(self.exp_dir, "cluster_config.yaml"))
                    else None
                ),
            )

        if self.args.debug:
            self._run_debug(run_setups)
            return

        else:
            if self.args.computer in Computers.lab:
                self._print_hardware_info()
            self._print_exp_info(scenarios, run_setups, varied_params)

            if self.args.computer in Computers.cluster:
                cluster_config_path = join(self.exp_dir, "cluster_config.yaml")
                with open(cluster_config_path, "r", encoding="utf8") as f:
                    cluster_config: dict = yaml.safe_load(f)

                cluster_log_dir: str = join(
                    "results",
                    "cluster_logs",
                    self.args.experiment,
                    time_id,
                )

                slurm_config = {
                    key: value
                    for key, value in cluster_config.items()
                    if key != "ray_cluster"
                }
                slurm_config["experiment"] = self.args.experiment
                slurm_config["cluster"] = self.args.computer
                slurm_config["log_dir"] = cluster_log_dir

                job_paths = self._build_sbatch_files(
                    slurm_config,
                    run_setups,
                    cluster=self.args.computer,
                    time_id=time_id,
                )

            # check if user wants to run the experiment
            user_input = input("Run experiment now? (y/n) ").lower()
            if user_input == "y":
                print("Running experiment")
                # if env_bisimulation_test:
                #     self._run_bisimulation_test(run_setups)
                #     return

                match self.args.computer:
                    case "lab":
                        self._run_experiment_lab(run_setups.cmd)
                    case "ray":
                        if self.ray_cluster is None:
                            raise RuntimeError("Ray cluster was not initialized")
                        self.ray_cluster.run(run_setups.cmd)
                    case "campus" | "delta":
                        makedirs(cluster_log_dir, exist_ok=True)
                        self._run_experiment_cluster(job_paths)
                return

            print("Exiting without running experiment")
            return

    def _run_post_processing(
        self,
        config: dict,
        conditional_config: dict | None,
        time_id: str,
        run_priority: dict[str, list[Any]] | None = None,
    ) -> None:
        if not config.get("time_id", {}).get("values"):
            raise ValueError(
                "post_processing requires a time_id in the experiment config"
            )

        post_processing_config = config.copy()
        seed_values = post_processing_config.pop("seed", {}).get("values", [0])
        post_processing_config.pop("n_seeds", None)
        post_processing_config["use_wandb"] = {"values": [False]}
        # Keep the full budget list in the post-processing environment. Splitting
        # budgets is useful for training runs, but post-processing runs only once.
        post_processing_config["unique_policy_per_msg_budget"] = {"values": [False]}

        scenarios, scenario_names, _ = self._get_scenarios(
            post_processing_config,
            conditional_config,
            run_priority=run_priority,
        )
        if not scenarios:
            raise ValueError("No configuration was generated for post-processing")

        unified_scenarios = []
        for scenario_index, scenario in enumerate(scenarios):
            unified_config = extract_unified_hierarchical_config(scenario)
            if unified_config is not None:
                unified_scenarios.append((
                    scenario_names[scenario_index],
                    unified_config,
                ))
        if unified_scenarios:
            aggregated_paths = {}
            for scenario_name, _ in unified_scenarios:
                scenario_root = join(
                    "results",
                    "hierarchical_artifacts",
                    time_id,
                    scenario_name,
                )
                output_dir = join(scenario_root, "postprocessing")
                paths = write_seed_postprocessing(
                    scenario_root,
                    output_dir,
                )
                aggregated_paths[scenario_name] = paths
            print(
                "Unified seed post-processing:",
                json.dumps(aggregated_paths, indent=2),
            )
            return

        seed = seed_values[0] if seed_values else 0
        run_setup = self._get_run_setups(
            scenarios=[scenarios[0]],
            seeds=[seed],
            scenario_names=["00"],
            time_id=time_id,
        ).iloc[0]

        main(shlex.split(run_setup.cmd)[1:])

    def _run_debug(self, run_setups: DataFrame) -> None:
        # just run the first command in run_setups
        for cmd in run_setups.cmd:
            # strip out any "python" prefix stuff and just have the args from src/main.py onwards
            # use shlex to avoid splitting on spaces within args substrings
            debug_cmd = shlex.split(cmd[1:])
            main(debug_cmd)

            # proc = subprocess.Popen(
            #     cmd,
            # )
            # proc.wait()
            # print("done with debugging")
            return

    def _get_scenarios(
        self,
        base_config: dict,
        conditional_config: dict | None = None,
        run_priority: dict[str, list[Any]] | None = None,
    ) -> tuple[list[dict], list[str], list[str]]:
        scenarios, varied_param_names = self._gen_dict_combinations(base_config)
        varied_param_names = [
            parameter_name
            for parameter_name in varied_param_names
            if parameter_name not in self.default_table_params
        ]

        # handle comms budgets when a unique policy per comms value is requested
        # expand scenarios so each comms value becomes its own scenario
        updated_scenarios = []
        for scenario in scenarios:
            if is_unified_hierarchical_scenario(scenario) and scenario.get(
                "msg_budget_per_agent"
            ):
                scenario = string_inputs_to_list(
                    scenario,
                    "msg_budget_per_agent",
                    output_type=int,
                )
            if (
                scenario.get("msg_budget_per_agent")
                and scenario.get("unique_policy_per_msg_budget")
                and not scenario.get("hl_task_sequence")
                and not is_unified_hierarchical_scenario(scenario)
            ):
                if "msg_budget_per_agent" not in varied_param_names:
                    varied_param_names.append("msg_budget_per_agent")

                scenario = string_inputs_to_list(
                    scenario, "msg_budget_per_agent", output_type=int
                )
                for val in scenario.pop("msg_budget_per_agent"):
                    new_s = scenario.copy()
                    # format as a string in a list to work with parsing in main.py
                    new_s["msg_budget_per_agent"] = [f"{val}"]
                    updated_scenarios.append(new_s)
            else:
                updated_scenarios.append(scenario)

        scenarios = updated_scenarios

        # get scenario configs based on conditional params
        if conditional_config is not None:
            # loop over outer vars (EX: config, env-config)
            for outer_var, conditional_vars in conditional_config.items():
                # loop over config (EX: maic, qmix) and env-config (EX: join1-v0 and join1_original)
                for inner_var, varied_params in conditional_vars.items():
                    conditional_combos, conditional_varied_param_names = (
                        self._gen_dict_combinations(varied_params)
                    )

                    for parameter_name in conditional_varied_param_names:
                        if (
                            parameter_name not in self.default_table_params
                            and parameter_name not in varied_param_names
                        ):
                            varied_param_names.append(parameter_name)

                    updated_scenarios = []
                    indices_remove = []
                    for i, scenario in enumerate(scenarios):
                        scenario_value = scenario[outer_var]
                        if scenario_value == inner_var or (
                            isinstance(scenario_value, list)
                            and len(scenario_value) == 1
                            and scenario_value[0] == inner_var
                        ):
                            for combo in conditional_combos:
                                unique_policy_per_msg_budget = combo.get(
                                    "unique_policy_per_msg_budget",
                                    scenario.get("unique_policy_per_msg_budget", False),
                                )
                                unified_combo = scenario | combo
                                if is_unified_hierarchical_scenario(
                                    unified_combo
                                ) and unified_combo.get("msg_budget_per_agent"):
                                    unified_combo = string_inputs_to_list(
                                        unified_combo,
                                        "msg_budget_per_agent",
                                        output_type=int,
                                    )
                                if (
                                    combo.get("msg_budget_per_agent")
                                    and unique_policy_per_msg_budget
                                    and not is_unified_hierarchical_scenario(
                                        unified_combo
                                    )
                                ):
                                    if "msg_budget_per_agent" not in varied_param_names:
                                        varied_param_names.append(
                                            "msg_budget_per_agent"
                                        )

                                    combo_with_budget = string_inputs_to_list(
                                        combo.copy(),
                                        "msg_budget_per_agent",
                                        output_type=int,
                                    )
                                    for val in combo_with_budget.pop(
                                        "msg_budget_per_agent"
                                    ):
                                        new_c = combo_with_budget.copy()
                                        # format as a string in a list to work with parsing in main.py
                                        new_c["msg_budget_per_agent"] = [f"{val}"]
                                        updated_scenarios.append(scenario | new_c)
                                else:
                                    updated_scenarios.append(unified_combo)

                                indices_remove.append(i)

                    # remove scenarios that were updated and bring in their updated versions
                    scenarios = [
                        s for i, s in enumerate(scenarios) if i not in indices_remove
                    ]
                    scenarios += updated_scenarios

        for scenario in scenarios:
            if is_unified_hierarchical_scenario(scenario):
                extract_unified_hierarchical_config(scenario)

        scenarios = self._prioritize_scenarios(scenarios, run_priority)

        scenario_names: list[str] = [
            f"{scenario_idx + 1}".zfill(2) for scenario_idx, _ in enumerate(scenarios)
        ]

        return scenarios, scenario_names, varied_param_names

    @staticmethod
    def _prioritize_scenarios(
        scenarios: list[dict],
        run_priority: dict[str, list[Any]] | None,
    ) -> list[dict]:
        if run_priority is None:
            return scenarios
        if not isinstance(run_priority, dict) or any(
            not isinstance(parameter, str) or not isinstance(values, list)
            for parameter, values in run_priority.items()
        ):
            raise ValueError("run_priority must map parameter names to ordered lists")

        return sorted(
            scenarios,
            key=lambda scenario: tuple(
                next(
                    (
                        priority_idx
                        for priority_idx, value in enumerate(values)
                        if scenario.get(parameter) == value
                    ),
                    len(values),
                )
                for parameter, values in run_priority.items()
            ),
        )

    def _get_run_setups(
        self,
        scenarios: list[str],
        seeds: list[int],
        scenario_names: list[str],
        time_id: str,
    ) -> pd.DataFrame:

        run_setups: list[dict] = []

        scenario_params = {
            "experiment": self.args.experiment,
            "time_id": time_id,
        }

        for scenario_idx, params in enumerate(scenarios):
            _params: dict = params.copy()
            scenario_params["scenario"] = scenario_names[scenario_idx]

            # get cartesian product of any grid_search_params (seed, ...)
            grid_search_params = {"seed": seeds}
            grid_keys = list(grid_search_params.keys())
            grid_values = list(grid_search_params.values())

            # unique wandb group name for each experimental scenario + runtime,
            # used to group runs on the wandb for post-processing
            # for param in self.save_params:
            #     if param in _params:
            #         scenario_params[param] = _params[param]

            # options is rl alg and env
            # update is the "with" params (except params grid-searched above here)
            options = []
            updates = []
            for k, v in _params.items():
                if k == "resume_artifact_root":
                    continue
                # used for the Sacred arg parser
                if k in self.basic_config_params:
                    options.append(shlex.quote(f"--{k}={v}"))
                else:
                    updates.append(shlex.quote(f"{k}={v}"))

            # define the command to be run for each combination of grid params
            # seeds have the same scenario number, but unique_policy_per_msg_budget should generate different scenarios
            for combo in product(*grid_values):
                combo_dict = dict(zip(grid_keys, combo))

                # for each (seed, message_budget) combo, build a run
                run_params = scenario_params.copy()
                run_params.update(combo_dict)
                run_updates = [shlex.quote(f"--{k}={v}") for k, v in run_params.items()]
                unified_config = extract_unified_hierarchical_config(params)
                if unified_config is None and _params.get("resume_artifact_root"):
                    raise ValueError(
                        "resume_artifact_root is supported only for unified "
                        "hierarchical experiments."
                    )
                if unified_config is not None:
                    identity = UnifiedRunIdentity(
                        experiment=str(self.args.experiment),
                        time_id=time_id,
                        scenario=scenario_names[scenario_idx],
                        seed=int(combo_dict["seed"]),
                    )
                    run_params["unified_hierarchical"] = True
                    run_params["artifact_root"] = join(
                        "results",
                        "hierarchical_artifacts",
                        identity.artifact_key,
                    )
                    run_params["pg_values"] = list(unified_config.pg_values)
                    run_updates.append(
                        shlex.quote(f"--artifact_root={run_params['artifact_root']}")
                    )
                    source_artifact_root = _params.get("resume_artifact_root")
                    is_per_comms_training = (
                        unified_config.low_level_mode == LowLevelMode.TRAIN
                        and unified_config.low_level_policy_strategy
                        == LowLevelPolicyStrategy.PER_COMMS_LEVEL
                    )
                    if not is_per_comms_training:
                        if source_artifact_root:
                            raise ValueError(
                                "resume_artifact_root is supported only when "
                                "training per-communication-level policies."
                            )
                    elif unified_config.resume.value == "none":
                        if source_artifact_root:
                            raise ValueError(
                                "resume_artifact_root requires hierarchical.resume "
                                "to be latest or specific_timestep."
                            )
                    else:
                        if not source_artifact_root:
                            raise ValueError(
                                "Resuming hierarchical training requires "
                                "resume_artifact_root."
                            )
                        source_artifact_root = str(source_artifact_root)
                        seed_token = f"seed_{combo_dict['seed']}"
                        if "{seed}" in source_artifact_root:
                            source_artifact_root = source_artifact_root.format(
                                seed=combo_dict["seed"]
                            )
                        elif (
                            source_artifact_root.rstrip("/").split("/")[-1]
                            != seed_token
                        ):
                            if (
                                source_artifact_root.rstrip("/")
                                .split("/")[-1]
                                .startswith("seed_")
                            ):
                                raise ValueError(
                                    "resume_artifact_root points at a different seed; "
                                    "use a scenario root or a {seed} placeholder."
                                )
                            source_artifact_root = join(
                                source_artifact_root,
                                seed_token,
                            )
                        run_params["resume_artifact_root"] = source_artifact_root
                        run_updates.append(
                            shlex.quote(f"--resume_artifact_root={source_artifact_root}")
                        )

                # needed for debugging while using Sacred
                # --force makes Sacred ignore this error since it sucks at checking whether params are actually used in your code or not
                # sacred.utils.ConfigAddedError: Added new config entry that is not used anywhere
                sacred_debug_suffix = ""
                # sacred_debug_suffix = "-d --force"

                python_cmd = f"python {self.script_path} {' '.join(options)} with {' '.join(updates)} {' '.join(run_updates)} {sacred_debug_suffix}"
                run_params["cmd"] = python_cmd
                run_setups.append(run_params)

        run_setups_out = pd.DataFrame.from_records(run_setups)
        return run_setups_out

    def _run_experiment_lab(self, python_cmds: pd.Series) -> None:
        # assign each runner its commands
        n_runners = self.args.n_runners
        runners = {i: "source .venv/bin/activate;" for i in range(n_runners)}
        for i, cmd in enumerate(python_cmds):
            runners[i % n_runners] += cmd + "; "

        # assign each runner its GPU
        runner_gpus = []
        for runner_idx in runners:
            runner_gpus.append(self.args.gpus[runner_idx % len(self.args.gpus)])

        # run all runners in parallel
        processes = []
        env = dict(environ.items())

        for i, runner_cmds in runners.items():
            tmux_process_name = f"{self.args.experiment}_runner_{i + 1}"
            runner_cmds = f"export CUDA_VISIBLE_DEVICES={runner_gpus[i]};" + runner_cmds

            run_cmd = [
                *self.tmux_prefix,
                tmux_process_name,
                runner_cmds,
            ]

            proc = subprocess.Popen(
                run_cmd,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
            )

            processes.append(proc)

            for p in processes:
                p.wait()

    def _build_sbatch_files(
        self,
        slurm_config: dict,
        run_setups: pd.DataFrame,
        cluster: Literal["campus", "delta"],
        time_id: str,
    ) -> list[str]:
        # assign commands to each job and run them all in parallel within that job
        max_runs_per_job = self.args.max_runs_per_job
        python_cmds = run_setups.cmd
        n_runs = len(python_cmds)
        n_jobs = ceil(n_runs / max_runs_per_job)
        jobs = {i: [] for i in range(n_jobs)}

        # assign commands to jobs
        for i, python_cmd in enumerate(python_cmds):
            # run each python commmand in its own tmux session so you can check its progress if needed
            tmux_process_name = f"{self.args.experiment}_runner_{i + 1}"
            tmux_str = " ".join(self.tmux_prefix)

            cd_dir_cmd = f"cd {getcwd()}"
            venv_activate_cmd = "source .venv/bin/activate"
            module_load_cmd = (
                f"{'module load cuda/12.4; ' if self.args.computer == 'campus' else ''}"
                + "module load python"
            )

            cmd = f"{cd_dir_cmd}; {venv_activate_cmd}; {module_load_cmd}; {python_cmd}"
            run_cmd = f'{tmux_str} {tmux_process_name} "{cmd}"'
            jobs[i % n_jobs].append(run_cmd + " &")

        job_paths: list[str] = []
        print("Writing job files")

        # loop thru all jobs, get the slurm config args needed to generate the slurm file and generate the slurm file
        for job_idx, cmds in jobs.items():
            cmds.insert(0, "# job commands")

            # slurm config
            slurm_config["job_idx"] = job_idx + 1
            slurm_config_lines = get_slurm_config_lines(get_slurm_args(**slurm_config))

            # commands to run this project on the cluster
            project_setup_lines: list[str] = [
                "# project setup",
                f"cd {getcwd()}",
                f"source {self.venv_activate_path}",
            ]

            module_load_lines: list[str] = (
                ["module load cuda/12.4"] if self.args.computer == "campus" else []
            )
            module_load_lines += [
                "echo 'Running on node with hostname:'",
                "hostname -s",
                "nvidia-smi",
                "python src/experiments/node_test.py",
            ]

            # save the slurm files to disk
            setups: list[list[str]] = [
                slurm_config_lines,
                project_setup_lines,
                module_load_lines,
                cmds,
            ]
            job_dir = join(self.job_dir, time_id)
            makedirs(job_dir, exist_ok=True)
            job_path = join(job_dir, f"job_{cluster}_{job_idx + 1}.slurm")
            job_paths.append(job_path)
            print(f"{len(cmds) - 1} runs to {job_path}")
            self._write_sbatch(output_path=job_path, setups=setups)

        return job_paths

    def _run_experiment_cluster(self, job_paths: list[str]) -> None:
        # submit jobs to cluster
        for job_path in job_paths:
            print(f"Submitting job {job_path}")
            subprocess.run(["sbatch", job_path], check=False)

    def _parse_args(self) -> Namespace:
        parser = argparse.ArgumentParser()
        parser.add_argument(
            "-e",
            "--experiment",
            type=str,
            required=True,
            help="Experiment name",
        )
        parser.add_argument(
            "--post-processing",
            choices=["optimize_high_level_policy", "aggregate_runs"],
            help="Run post-processing without editing the experiment config.",
        )
        parser.add_argument(
            "--time-id",
            type=str,
            help="Source experiment time ID for post-processing.",
        )
        parser.add_argument(
            "-g",
            "--gpus",
            type=int,
            nargs="+",
            required=False,
            default=[0],
            help="Available GPUs to run this experimet on (lab runs only).",
        )
        parser.add_argument(
            "-r",
            "--n_runners",
            type=int,
            required=False,
            default=2,
            help="Number of parallel runners to have going at the same time (lab runs only).",
        )
        parser.add_argument(
            "-m",
            "--max_runs_per_job",
            type=int,
            default=40,
            help="Max parallel runs per slurm job (cluster runs only).",
        )
        parser.add_argument(
            "-c",
            "--computer",
            type=str,
            required=False,
            choices=["lab", "ray", "campus", "delta"],
            default="lab",
            help="Computer workflow to use (ray runs across Ray nodes).",
        )
        parser.add_argument(
            "--lab-hosts-config",
            "--lab_hosts_config",
            type=str,
            default="experiments/lab_hosts.yaml",
            help="Shared YAML host inventory and runner-capacity config for Ray.",
        )
        parser.add_argument(
            "--ray-address",
            type=str,
            default="auto",
            help="Ray cluster address; use auto when running on the Ray head node.",
        )
        parser.add_argument(
            "--ray-dashboard",
            action="store_true",
            dest="open_ray_dashboard",
            help="Open the dashboard for the connected Ray cluster when available.",
        )
        parser.add_argument(
            "--no-wandb-sync",
            action="store_false",
            dest="sync_wandb",
            default=True,
            help="Do not sync newly created offline W&B runs after Ray cluster jobs finish.",
        )
        parser.add_argument(
            "--print-scenarios",
            action="store_true",
            help="Print the full scenario table in the terminal.",
        )
        parser.add_argument(
            "-d",
            "--debug",
            action="store_true",
        )

        return parser.parse_args()

    def _print_exp_info(
        self,
        scenarios: list[dict],
        run_setups: pd.DataFrame,
        parameters_to_print: list[str],
    ) -> None:
        """Print a compact summary and save a markdown note."""
        scenario_ids = run_setups["scenario"].drop_duplicates().tolist()
        seeds = [int(seed) for seed in run_setups["seed"].drop_duplicates()]
        time_id = str(run_setups["time_id"].iloc[0])
        date_token = next(
            (
                part
                for part in time_id.split("_")
                if len(part) == 8 and part[2] == "-" and part[5] == "-"
            ),
            None,
        )
        run_date = (
            datetime.datetime.strptime(date_token, "%y-%m-%d").strftime("%Y-%m-%d")
            if date_token
            else time_id
        )
        n_scenarios = len(scenarios)
        n_seeds = len(seeds)
        n_runs = len(run_setups)

        summary_path = join(self.job_dir, f"summary_{time_id}.md")

        sweep_summary = []
        for parameter in parameters_to_print:
            values = []
            seen_values = set()
            for params in scenarios:
                rendered = json.dumps(params.get(parameter, "-"), default=str)
                if rendered not in seen_values:
                    seen_values.add(rendered)
                    values.append(rendered)
            display_values = ", ".join(values[:8])
            if len(values) > 8:
                display_values += f", ... ({len(values)} values)"
            sweep_summary.append((parameter, display_values))

        note_lines = [
            f"## {run_date} - {self.args.experiment}",
            "",
            "### Experiment outline",
            "",
            "- Experiment purpose: [fill in]",
            "",
            "- Copy the param table + seeds printed by grid_search_experiment.py",
            f"  - **time_id:** `{time_id}`",
            f"  - **Computer:** {self.args.computer}",
            f"  - **Scenarios:** {n_scenarios}",
            f"  - **Seeds:** {', '.join(map(str, seeds))}",
            f"  - **Total runs:** {n_runs}",
            "",
            "| Parameter | Values |",
            "|---|---|",
        ]
        if sweep_summary:
            note_lines.extend(
                f"| `{parameter}` | {values} |" for parameter, values in sweep_summary
            )
        else:
            note_lines.append("| No scenario parameters varied. | |")
        note_lines.extend([
            "",
            "#### Experiment running checklist",
            "",
            "- Give this experiment a unique name",
            "- Fill out LIRA lab computer schedule for used resources",
            "",
            "- [LIRA lab computer schedule](https://docs.google.com/spreadsheets/d/1MwynWJxu7eEhMX8H99Uam99t2Vd3qkCR0O3_40rfrR8/edit?gid=0#gid=0)",
            "- Code cleanup + computer setup",
            "",
            "- Make sure all trace() functions are deleted or commented out in your code",
            "- Try manually running a single command from the experiment text file to make sure everything is working",
            "- Push the code to git w/ exp name in the message",
            "",
            "- so you can find the exact code used to run this experiment later if needed",
            "- Kick off experiment",
            "",
            "### Results",
            "",
            "- Wandb report link (if analyzed online)",
            "- Basic summary of results including observations, data supporting those observations, questions those observations bring up, and any notes on follow-up experiments",
            "",
            "- Common things to include are training curves, gifs of agent performance, and other plots you may make with your experiment analysis code",
            "",
            "### TODOs for future experiments",
        ])
        with open(summary_path, "w", encoding="utf8") as summary_file:
            summary_file.write("\n".join(note_lines) + "\n")

        print(f"Experiment {self.args.experiment} ({self.args.computer})")
        print(f"- Run ID: {time_id}")
        print(f"- {n_runs} runs: {n_scenarios} scenarios x {n_seeds} seeds")
        print(f"- Seeds: {', '.join(map(str, seeds))}")
        if sweep_summary:
            print("- Sweep:")
            for parameter, values in sweep_summary:
                print(f"    {parameter}: {values}")
        print(f"- Markdown summary: {summary_path}")
        self._print_ram_estimate(scenarios, n_runs)

        if getattr(self.args, "print_scenarios", False):
            self._print_scenario_table(scenarios, scenario_ids, parameters_to_print)

        if self.args.computer in ["lab", "ray"]:
            if self.args.computer == "lab":
                print(
                    f"- Using {self.args.n_runners} parallel runners with a max of {ceil(n_runs / self.args.n_runners)} sequential runs per runner"
                )

            save_path = join(self.job_dir, f"job_lab_{time_id}.txt")
            print(f"Saving python commands to {save_path}")
            with open(save_path, "w", encoding="utf8") as f:
                for cmd in run_setups.cmd:
                    f.write(f"{cmd}\n")

    def _print_scenario_table(
        self,
        scenarios: list[dict],
        scenario_ids: list[str],
        parameters_to_print: list[str],
    ) -> None:
        columns = ["Scenario", "Algorithm", "Environment", "Map", *parameters_to_print]
        print("\n" + " | ".join(columns))
        print(" | ".join("---" for _ in columns))
        for scenario_id, params in zip(scenario_ids, scenarios, strict=True):
            values = [
                scenario_id,
                str(params.get("config", "-")),
                str(params.get("env-config", "-")),
                str(params.get("env_args.map_name", "-")),
                *(str(params.get(parameter, "-")) for parameter in parameters_to_print),
            ]
            print(" | ".join(values))

    def _print_ray_cluster_runners(
        self,
        estimates: dict[int | tuple[int, int], float],
        n_runs: int,
        host_memory: dict[str, dict[str, float]],
    ) -> None:
        if self.ray_cluster is None:
            raise RuntimeError("Ray cluster was not initialized")
        normalized_estimates = [
            (key, 1, estimate) if isinstance(key, int) else (*key, estimate)
            for key, estimate in estimates.items()
        ]
        print("Ray cluster runners:")
        print(
            "  RAM estimate from the worksheet (incremental per runner; "
            "includes per-comms-level workers):"
        )
        for batch_size, worker_count, estimated_ram_gb in normalized_estimates:
            worker_suffix = (
                f", per_comms_level_workers={worker_count}" if worker_count > 1 else ""
            )
            print(
                f"    batch_size_run={batch_size}{worker_suffix}: "
                f"~{estimated_ram_gb:.0f} GB"
            )
        (
            conservative_batch_size,
            conservative_worker_count,
            conservative_ram_gb,
        ) = max(normalized_estimates, key=lambda estimate: estimate[2])
        worker_suffix = (
            f", per_comms_level_workers={conservative_worker_count}"
            if conservative_worker_count > 1
            else ""
        )
        print(
            f"  Largest estimate used for projections: "
            f"batch_size_run={conservative_batch_size}{worker_suffix} "
            f"(~{conservative_ram_gb:.0f} GB per runner)."
        )
        print("  Per-host maxima may not occur simultaneously.")

        total_runners = 0
        for host in self.ray_cluster.hosts:
            total_runners += host["n_runners"]
            active_runners = min(n_runs, host["n_runners"])
            projected_gb = active_runners * conservative_ram_gb
            memory = host_memory[host["name"]]
            print(
                f"- {host['name']}: {host['n_runners']} runners, GPUs "
                f"{host['gpus']}; up to {active_runners} active, "
                f"~{projected_gb:.0f} GB projected "
                f"({memory['available_gb']:.0f} GB available / "
                f"{memory['total_gb']:.0f} GB total)."
            )
            if projected_gb > memory["available_gb"]:
                print(
                    f"  WARNING: {host['name']} projection exceeds "
                    "currently available RAM."
                )
        print(f"- Total available runners: {total_runners}")

    def _print_ram_estimate(self, scenarios: list[dict], n_runs: int) -> None:
        """Print empirical incremental RAM projections before experiment launch."""
        estimates: dict[tuple[int, int], float] = {}
        for scenario in scenarios:
            batch_size = scenario.get("batch_size_run", 1)
            if isinstance(batch_size, (list, tuple)):
                if len(batch_size) != 1:
                    raise ValueError(
                        "Each scenario must have exactly one batch_size_run value."
                    )
                batch_size = batch_size[0]
            if isinstance(batch_size, bool):
                raise TypeError("batch_size_run must be an integer, not bool.")
            try:
                numeric_batch_size = float(batch_size)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(
                    f"Invalid batch_size_run value: {batch_size!r}"
                ) from error
            if (
                not np.isfinite(numeric_batch_size)
                or numeric_batch_size <= 0
                or not numeric_batch_size.is_integer()
            ):
                raise ValueError(
                    f"batch_size_run must be a positive integer, got {batch_size!r}."
                )
            numeric_batch_size = int(numeric_batch_size)
            worker_count = self._per_comms_level_worker_count(scenario)
            estimate_key = (numeric_batch_size, worker_count)
            estimate = estimate_runner_ram_gb(numeric_batch_size) * worker_count
            estimates[estimate_key] = max(estimates.get(estimate_key, 0.0), estimate)

        if not estimates:
            estimates[(1, 1)] = estimate_runner_ram_gb(1)

        if self.args.computer == "ray":
            if self.ray_cluster is None:
                raise RuntimeError("Ray cluster was not initialized")
            host_memory = self.ray_cluster.get_host_memory_info()
            self._print_ray_cluster_runners(estimates, n_runs, host_memory)
            return

        print(
            "- RAM estimate from the parallelization worksheet "
            "(incremental per runner; piecewise linear):"
        )
        for (batch_size, worker_count), estimated_ram_gb in sorted(estimates.items()):
            worker_suffix = (
                f", per_comms_level_workers={worker_count}" if worker_count > 1 else ""
            )
            print(
                f"    batch_size_run={batch_size}{worker_suffix}: "
                f"{estimated_ram_gb:.0f} GB per runner"
            )

        (
            (
                conservative_batch_size,
                conservative_worker_count,
            ),
            conservative_ram_gb,
        ) = max(
            estimates.items(),
            key=lambda estimate: estimate[1],
        )
        worker_suffix = (
            f", per_comms_level_workers={conservative_worker_count}"
            if conservative_worker_count > 1
            else ""
        )
        print(
            f"- Capacity projections use the largest estimate: "
            f"batch_size_run={conservative_batch_size}{worker_suffix} "
            f"({conservative_ram_gb:.0f} GB per runner)."
        )

        if self.args.computer == "lab":
            import psutil

            active_runners = min(n_runs, self.args.n_runners)
            memory = psutil.virtual_memory()
            total_gb = memory.total / (1024**3)
            available_gb = memory.available / (1024**3)
            self._print_ram_projection(
                "Local machine",
                active_runners,
                conservative_ram_gb,
                available_gb,
                total_gb,
            )

    @staticmethod
    def _per_comms_level_worker_count(scenario: dict) -> int:
        """Return the concurrent fixed-budget workers represented by a scenario."""
        hierarchical_config = extract_unified_hierarchical_config(scenario)
        if (
            hierarchical_config is None
            or hierarchical_config.low_level_policy_strategy
            != LowLevelPolicyStrategy.PER_COMMS_LEVEL
            or hierarchical_config.low_level_mode != LowLevelMode.TRAIN
        ):
            return 1

        capacity_value = scenario.get("msg_budget_per_agent")
        if capacity_value is None:
            # The runner defaults to a single capacity when none is configured.
            n_comms_levels = 1
        else:
            if isinstance(capacity_value, str):
                try:
                    capacity_value = ast.literal_eval(capacity_value)
                except (ValueError, SyntaxError):
                    capacity_value = (
                        capacity_value.strip("[](){}").replace(",", " ").split()
                    )
            capacity_values = (
                capacity_value
                if isinstance(capacity_value, (list, tuple, set))
                else [capacity_value]
            )
            try:
                n_comms_levels = len({float(value) for value in capacity_values})
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(
                    "Invalid msg_budget_per_agent values in unified scenario: "
                    f"{capacity_value!r}"
                ) from error
            if n_comms_levels < 1:
                raise ValueError(
                    "Unified per_comms_level scenario must configure at least "
                    "one communication capacity."
                )

        return hierarchical_config.resolve_per_comms_level_workers(n_comms_levels)

    @staticmethod
    def _print_ram_projection(
        label: str,
        active_runners: int,
        ram_per_runner_gb: float,
        available_gb: float,
        total_gb: float,
    ) -> None:
        projected_gb = active_runners * ram_per_runner_gb
        print(
            f"- {label}: {active_runners} active runners x "
            f"{ram_per_runner_gb:.0f} GB = {projected_gb:.0f} GB projected; "
            f"{available_gb:.0f} GB available of {total_gb:.0f} GB RAM."
        )
        if projected_gb > available_gb:
            print("  WARNING: projected demand exceeds currently available RAM.")

    def _print_hardware_info(self) -> None:
        import psutil
        from torch.cuda import get_device_properties
        from torch.cuda.memory import mem_get_info

        # available computer resources
        print(
            f"Lab computer hardware summary\nUsing {len(self.args.gpus)} GPUs with indices {self.args.gpus}\nVRAM usage"
        )
        byte_to_gb = 1024**3
        for device in self.args.gpus:
            avail_vram, total_vram = mem_get_info(device)
            avail_vram = round(avail_vram / byte_to_gb, 1)
            total_vram = round(total_vram / byte_to_gb, 1)
            used_vram = round(total_vram - avail_vram, 1)

            props = get_device_properties(device)

            print(
                f"Device {device} -- {used_vram} GB / {total_vram} GB used ({avail_vram} GB available) -- {props.name}"
            )

        ram = psutil.virtual_memory()
        used_ram = round(ram.used / byte_to_gb, 1)
        total_ram = round(ram.total / byte_to_gb, 1)
        avail_ram = round(ram.available / byte_to_gb, 1)

        print(
            "\nRAM usage --",
            f"{used_ram} GB / {total_ram} GB used ({avail_ram} GB available)",
        )

    def _write_sbatch(self, output_path: str, setups: list[list[str]]) -> None:
        with open(output_path, "w", encoding="utf8") as f:
            for setup in setups:
                for line in setup:
                    f.write(line)
                    f.write("\n")
                f.write("\n")

            # need a "wait" at the end to run parallel commands with &,
            # otherwise the batch job immediately terminates
            # if on campus computer
            if self.args.computer in ["campus", "delta"]:
                # need a short sleep before starting the checking loop for the tmux runs to start up
                f.write("sleep 1;echo Runs started;")
                f.write("\n")
                f.write("while tmux ls &>/dev/null; do sleep 1; done;")
                f.write("\n")
                f.write("echo Runs finished")
            else:
                f.write("wait")

    def _gen_dict_combinations(self, d: dict):
        """Generate all combinations of nested dict values.
        See: https://stackoverflow.com/questions/50606454/cartesian-product-of-nested-dictionaries-of-lists
        """
        varied_vals = []
        varied_param_names: list[str] = []
        for k, v in d.items():
            param_vals = self._gen_combinations(v)
            if len(param_vals) > 1:
                varied_param_names.append(k)
            varied_vals.append(param_vals)

        combos = list(product(*varied_vals))
        combo_dicts = [dict(zip(d.keys(), combo)) for combo in combos]

        # stop these from being tuples, otherwise it works great
        return combo_dicts, varied_param_names

    def _gen_combinations(self, nested_dict: dict):
        # [0] converts from tuple to the value
        combos = [combo[0] for combo in product(*nested_dict.values())]
        return combos

    def _run_bisimulation_test(self, run_setups: pd.DataFrame) -> None:
        # get the commands for the two envs you want to compare
        # for the case of 1  seed, this is very easy, just the commands in the list of python_cmds
        processes = []
        for seed in run_setups.seed:
            df_tmp = run_setups.copy()
            df_tmp = df_tmp.loc[df_tmp.seed == seed]

            for i, cmd in enumerate(df_tmp.cmd):
                # TODO replace w/ tmux prefix if you ever come back to this
                run_cmd = [*self.bash_prefix, cmd]
                proc = subprocess.Popen(run_cmd)
                processes.append(proc)

        for p in processes:
            p.wait()

        summary = []
        for seed in run_setups.seed.unique():
            envs_match = self._check_envs(run_setups, seed)
            summary.append(envs_match)

        if np.sum(summary) == run_setups.seed.nunique():
            print("Envs match over all seeds, bisimulation test passed")
        else:
            print("Not all seeds match, bisimulation test failed")

    def _check_envs(self, run_setups: pd.DataFrame, seed: int) -> bool:
        buffer_dir = join("results", "replay_buffers")
        df_tmp = run_setups.loc[run_setups.seed == seed]

        run_dirs = [
            f"{row.time_id}_{row.seed}_{row.scenario}" for _, row in df_tmp.iterrows()
        ]

        print(f"Comparing env outputs for {run_dirs}")
        run_data = {}
        for run_dir in run_dirs:
            load_dir = join(buffer_dir, run_dir)
            for _, _, files in walk(load_dir):
                for fn in files:
                    if fn.endswith(".npy"):
                        key = fn.split(".")[0]
                        if key not in ["actions_onehot", "filled"]:
                            if key not in run_data:
                                run_data[key] = []
                            run_data[key].append(np.load(join(load_dir, fn)))

        summary = {}
        keys_pass = []
        for k, data in run_data.items():
            for arr in data[1:]:
                # check if shapes are the same
                if arr.shape == data[0].shape:
                    if np.allclose(arr, data[0]):
                        summary[k] = f"Pass - {k} match"
                        keys_pass.append(k)

                    else:
                        n_match = np.sum(np.isclose(arr, data[0]))
                        n_total = np.prod(arr.shape)
                        percentage_mismatch = (1 - (n_match / n_total)) * 100
                        summary[k] = (
                            f"Fail - {k} do not match, {n_total - n_match} / {n_total} ({round(percentage_mismatch, 5)} % of entries do not match)"
                        )
                else:
                    summary[k] = (
                        f"Fail - {k} have different sizes, {arr.shape}, {data[0].shape}"
                    )

        # Summary
        if len(keys_pass) != len(run_data):
            print(
                f"Envs do not match, issues with {len(run_data) - len(keys_pass)} / {len(run_data)} outputs"
            )
            print(f"{list(set(run_data.keys()) - set(keys_pass))}")
            for k, v in summary.items():
                print(k, v)
            return False
        else:
            print(f"Envs match for seed {seed}")
            return True


if __name__ == "__main__":
    GridSearch()
