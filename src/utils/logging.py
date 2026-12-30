import csv
import json
import logging
import os
from collections import defaultdict
from hashlib import sha256
from logging import Logger
from os.path import abspath, dirname, join
from pathlib import Path
from shutil import copy2, rmtree
from typing import Optional
from uuid import uuid4

import numpy as np
import pandas as pd

import wandb

# 10 minute timeout to try to prevent crashes due to wandb
# API upload limits
os.environ["WANDB_HTTP_TIMEOUT"] = "600"
PROJECT_ROOT = os.path.abspath(join(dirname(__file__), "..", ".."))
RESULTS_DIR = join(PROJECT_ROOT, "results")
WANDB_DIR = join(RESULTS_DIR, "wandb")
os.makedirs(WANDB_DIR, exist_ok=True)
os.environ["WANDB_DIR"] = WANDB_DIR


def log_setup(step_metric: str, t: int) -> dict:
    return {step_metric: t}


def _wandb_metric_key(key: str, suffix: str = "") -> str:
    return f"metrics/{key}{suffix}"


def _upload_directory_artifact(
    run,
    save_path: str,
    *,
    name: str,
    artifact_type: str,
    metadata: dict | None = None,
) -> None:
    root = Path(save_path)
    if not root.is_dir():
        raise FileNotFoundError(f"Model artifact directory does not exist: {root}")
    files = sorted(path for path in root.rglob("*") if path.is_file())
    if not files:
        raise ValueError(f"Model artifact directory is empty: {root}")

    artifact = wandb.Artifact(
        name=name,
        type=artifact_type,
        metadata=dict(metadata or {}),
    )
    for path in files:
        artifact.add_file(
            str(path),
            name=path.relative_to(root).as_posix(),
        )

    future = run.log_artifact(artifact)
    wait = getattr(future, "wait", None)
    settings = getattr(run, "settings", None)
    if callable(wait) and getattr(settings, "mode", None) != "offline":
        wait()


class MainLogger:
    def __init__(self, console_logger, config, args) -> None:
        self.console_logger = console_logger

        self.use_wandb = False
        self.wandb_save_model = bool(getattr(args, "wandb_save_model", False))

        # deprecated, use wandb
        # self.use_tb = False
        # self.use_sacred = False

        self.stats = defaultdict(list)
        # self.stats = defaultdict(lambda: [])
        self.dir: str

        self.header = "=" * 25
        self.data_tables: dict = {}
        self.step_metric = "t_env"
        self.log_suffix = ""
        self.metric_suffix = ""
        self._last_epsilon: dict[str, float] = {}
        self._last_epsilon_t_env: dict[str, int] = {}

        self._setup(config, args)

    def _setup(self, config, args) -> None:
        if args.use_wandb:
            if args.run_name != "":
                run_name = args.run_name
            else:
                if args.wandb_group != "":
                    run_name = args.wandb_group + f"_seed_{args.seed}"
                elif args.time_id != "" and args.scenario != "":
                    run_name = f"{args.time_id}_sc_{args.scenario}_seed_{args.seed}"
                else:
                    run_name = args.unique_token

            self._setup_wandb(
                config=config,
                team_name=args.wandb_team,
                project_name=args.wandb_project,
                group_name=args.run_name,
                run_name=run_name,
                mode=args.wandb_mode,
                eval_run_id=args.eval_run_id,
            )

        else:
            data_dir = os.path.join(RESULTS_DIR, "data")
            if getattr(args, "post_processing", None):
                postprocess_id = f"{args.time_id}_{args.post_processing}_{uuid4().hex}"
                self.dir = os.path.join(data_dir, postprocess_id)
            else:
                self.dir = data_dir
            os.makedirs(self.dir, exist_ok=True)

    def _setup_wandb(
        self,
        config,
        team_name,
        project_name,
        mode,
        group_name: str = "",
        run_name: str = "",
        eval_run_id: Optional[str] = None,
    ) -> None:
        self.use_wandb = True

        # load wandb run from server for evaluation
        if eval_run_id is not None:
            self.log_suffix = "_load"
            api = wandb.Api()
            load_path = join(project_name, eval_run_id)
            self.wandb_inactive = api.run(load_path)

        # define standardized group name
        if group_name == "":
            alg_name = config["name"]
            env_name = config["env"]
            map_name = config["env_args"].get("map_name")
            if map_name:
                env_name += "_" + str(map_name)
            elif "key" in config["env_args"] and config["env_args"]["key"] != env_name:
                env_name += "_" + config["env_args"]["key"]

            non_hash_keys = ["seed"]
            self.config_hash = sha256(
                json.dumps(
                    {k: v for k, v in config.items() if k not in non_hash_keys},
                    sort_keys=True,
                ).encode("utf8")
            ).hexdigest()[-10:]
            group_name = "_".join([alg_name, env_name, self.config_hash])

        # start a wandb run
        self.wandb = wandb.init(
            id=eval_run_id,
            name=run_name,
            entity=team_name,
            project=project_name,
            config=config,
            group=group_name,
            dir=RESULTS_DIR,
            settings=wandb.Settings(
                x_label="main_proc",
                mode=mode,
                x_primary=True,
            ),
        )

        # extra setup to support "shared" mode for parallel subprocesses that
        # log to the same wandb run id
        self.wandb.define_metric("*", step_metric=self.step_metric)

        # save run files here
        self.dir = self.wandb.dir
        self.info(f"WANDB RUN ID: {self.wandb.id}", log_header=True)

        # accumulate data at same timestep and only log in one batch once
        # all data has been gathered
        self.wandb_current_t = -1
        self.wandb_current_data = {}

    def info(self, log_str: str, log_header: bool = False) -> None:
        if log_header:
            self.console_logger.info(self.header)
            self.console_logger.info(log_str)
            self.console_logger.info(self.header)
        else:
            self.console_logger.info(log_str)

    def log_stat(self, key: str, value: float, t: int) -> None:
        """
        logging is delayed by period due to how finish() works
        used for printing stats periodically
        """
        if key == "epsilon":
            epsilon = float(value)
            t_env = int(t)
            epsilon_scope = f"{self.log_suffix}{self.metric_suffix}"
            last_epsilon_t_env = self._last_epsilon_t_env.get(epsilon_scope)
            last_epsilon = self._last_epsilon.get(epsilon_scope)
            if last_epsilon_t_env is not None:
                if t_env < last_epsilon_t_env:
                    return
                if (
                    last_epsilon is not None
                    and epsilon > last_epsilon + 1e-9
                    and t_env >= last_epsilon_t_env
                ):
                    return
            self._last_epsilon[epsilon_scope] = epsilon
            self._last_epsilon_t_env[epsilon_scope] = t_env
        # used for printing stats periodically
        self.stats[key].append((t, value))

        if self.use_wandb:
            if self.wandb_current_t != t:
                self.wandb_current_data[self.step_metric] = self.wandb_current_t
                self.wandb.log(self.wandb_current_data)
                self.wandb_current_data = {}

            self.wandb_current_t = t
            metric_suffix = f"{self.log_suffix}{self.metric_suffix}"
            self.wandb_current_data[_wandb_metric_key(key, metric_suffix)] = value

    def log_image(self, image_path: str, t: int, key: str = "") -> None:
        if self.use_wandb:
            data = log_setup(self.step_metric, t)
            data[f"{key}{self.log_suffix}"] = wandb.Image(image_path)

            self.wandb.log(data=data)

    def log_images(self, dir: str, t: int, key: str = "", group: str = "") -> None:
        """logs all images in a given directory to a wandb run, then removes the original directory to avoid replicated data on disk"""
        if self.use_wandb:
            # log each image separately
            for _, _, files in os.walk(dir):
                for file in files:
                    data = log_setup(self.step_metric, t)
                    path = join(dir, file)
                    fn = os.path.splitext(file)[0]
                    data[f"{group}{key}{fn}{self.log_suffix}"] = wandb.Image(path)
                    self.wandb.log(data=data)

            # remove image dir to avoid double-logging
            path = dir.split("/")

            if path[-1] == "images":
                path_delete = dir
            else:
                # cd up a dir since video_dir has the time in its name
                path_delete = join("/", *path[:-1])

            # needs an absolute path to work correctly
            rmtree(path_delete)

    def log_videos(
        self,
        dir: str,
        t: int,
        video_prefix: str = "replay",
    ) -> None:
        """logs all videos in a given directory to a wandb run, then removes the original directory to avoid replicated data on disk"""
        if not os.path.isdir(dir):
            return

        if self.use_wandb:
            # log all replays in a directory to a wandb run, concat videos
            # to a list then log the list for better visualization on the website
            data = log_setup(self.step_metric, t)
            video_list = []
            for _, _, videos in os.walk(dir):
                for video in videos:
                    video_path = join(dir, video)
                    extension = os.path.splitext(video)[1][1:]
                    video_list.append(wandb.Video(video_path, format=extension))

            data[f"{video_prefix}{self.log_suffix}"] = video_list
            self.wandb.log(data=data)

            # remove video_dir to avoid double-logging replays
            path = dir.split("/")
            if path[-1] == "replays":
                path_delete = dir
            else:
                # cd up a dir since video_dir has the time in its name
                path_delete = join("/", *path[:-1])

            # needs an absolute path to work correctly
            if os.path.isdir(path_delete):
                rmtree(path_delete)

    def log_table(self, key: str, value: pd.DataFrame, t: int) -> None:
        """Log accumulated evaluation statistics as a wandb table"""
        if not isinstance(value, pd.DataFrame):
            return

        table_value = value.copy(deep=True)
        if self.step_metric not in table_value.columns:
            table_value[self.step_metric] = int(t)

        columns = list(table_value.columns)
        data_rows = []
        for record in table_value.to_dict(orient="records"):
            data_rows.append([record[column] for column in columns])

        table = wandb.Table(columns=columns, data=data_rows)
        self.data_tables[key] = table

        if self.use_wandb:
            self.wandb.log({f"{key}{self.log_suffix}": table})

    def log_directory_artifact(
        self,
        save_path: str,
        *,
        name: str,
        artifact_type: str,
        metadata: dict | None = None,
    ) -> None:
        """Log a model directory to W&B while preserving its relative paths."""
        if not self.use_wandb or not self.wandb_save_model:
            return
        _upload_directory_artifact(
            self.wandb,
            save_path,
            name=name,
            artifact_type=artifact_type,
            metadata=metadata,
        )

    def log_agent(self, save_path: str, t: int) -> None:
        """Log a periodic agent checkpoint to W&B when model uploads are enabled."""
        self.log_directory_artifact(
            save_path,
            name="agent",
            artifact_type="agent",
            metadata={self.step_metric: int(t)},
        )

    def print_recent_stats(self) -> None:
        log_str = "Recent Stats | t_env: {:>10} | Episode: {:>8}\n".format(
            *self.stats["episode"][-1]
        )
        i = 0
        for k, v in sorted(self.stats.items()):
            if k == "episode":
                continue
            i += 1
            window = 5 if k != "epsilon" else 1
            try:
                item = "{:.4f}".format(np.mean([x[1] for x in self.stats[k][-window:]]))
            except ValueError:
                item = "{:.4f}".format(
                    np.mean([x[1].item() for x in self.stats[k][-window:]])
                )
            log_str += "{:<25}{:>8}".format(k + ":", item)
            log_str += "\n" if i % 4 == 0 else "\t"
        self.info(log_str)

    def finish(self) -> None:
        if self.use_wandb:
            if self.wandb_current_data:
                self.wandb_current_data[self.step_metric] = self.wandb_current_t
                self.wandb.log(self.wandb_current_data)
            self.wandb.finish()

    """
    deprecated, use wandb since we developed many more advance logging features using that
    def setup_tb(self, directory_name):
        # Import here so it doesn't have to be installed if you don't use it
        from tensorboard_logger import configure, log_value

        configure(directory_name)
        self.tb_logger = log_value
        self.use_tb = True
        self.info(f"Tensorboard logging dir: {directory_name}", log_header=True)

    def setup_sacred(self, sacred_run_dict):
        self._run_obj = sacred_run_dict
        self.sacred_info = sacred_run_dict.info
        self.use_sacred = True
    """


class LocalLogger:
    """Logger for isolated workers, optionally sharing a parent W&B run."""

    class BasicConsoleLogger:
        """basic logger that just prints to terminal"""

        def info(self, *a, **k) -> None:
            print(*a)

    def __init__(
        self,
        dir: str,
        wandb_config: dict | None,
        msg_budget_per_agent: float,
        *,
        metric_suffix: str = "",
        local_log_dir: str | None = None,
        wandb_save_model: bool = False,
    ) -> None:
        self.dir = dir
        os.makedirs(self.dir, exist_ok=True)
        self.console_logger = LocalLogger.BasicConsoleLogger()
        self.log_suffix = ""
        self.metric_suffix = metric_suffix
        self.data_tables: dict = {}
        self.wandb_save_model = bool(wandb_save_model)
        self._last_epsilon = None
        self._last_epsilon_t_env = None
        self.wandb = None
        self.use_wandb = wandb_config is not None
        self._metrics_file = None
        self._metrics_writer = None

        if local_log_dir is not None:
            local_path = Path(local_log_dir)
            local_path.mkdir(parents=True, exist_ok=True)
            metrics_path = local_path / "training_metrics.csv"
            is_new_file = not metrics_path.exists() or metrics_path.stat().st_size == 0
            self._metrics_file = metrics_path.open(
                "a",
                newline="",
                encoding="utf-8",
            )
            self._metrics_writer = csv.DictWriter(
                self._metrics_file,
                fieldnames=("t_env", "key", "value"),
            )
            if is_new_file:
                self._metrics_writer.writeheader()
                self._metrics_file.flush()

        self.step_metric = "t_env"
        if wandb_config is not None:
            os.environ.pop("WANDB_SERVICE", None)
            os.environ["WANDB_SILENT"] = "true"
            self.wandb = wandb.init(
                **wandb_config,
                dir=RESULTS_DIR,
                settings=wandb.Settings(
                    x_label=f"subproc_eval_{msg_budget_per_agent}",
                    x_primary=False,
                    mode="shared",
                ),
            )
            self.wandb.define_metric("*", step_metric=self.step_metric)

    def info(self, log_str: str) -> None:
        self.console_logger.info(log_str)

    def log_stat(self, key, value, t: int) -> None:
        if key == "epsilon":
            epsilon = float(value)
            t_env = int(t)
            if self._last_epsilon_t_env is not None:
                if t_env < self._last_epsilon_t_env:
                    return
                if (
                    epsilon > float(self._last_epsilon) + 1e-9
                    and t_env >= self._last_epsilon_t_env
                ):
                    return
            self._last_epsilon = epsilon
            self._last_epsilon_t_env = t_env
        logged_key = _wandb_metric_key(key, self.metric_suffix)
        if self._metrics_writer is not None:
            self._metrics_writer.writerow(
                {
                    "t_env": int(t),
                    "key": logged_key,
                    "value": float(value),
                }
            )
            self._metrics_file.flush()
        if self.wandb is None:
            return
        data = log_setup(self.step_metric, t)
        data[logged_key] = value
        self.wandb.log(data)

    def log_image(self, image_path: str, t: int, key: str = "") -> None:
        if self.wandb is not None:
            data = log_setup(self.step_metric, t)
            data[f"{key}{self.log_suffix}"] = wandb.Image(image_path)
            self.wandb.log(data=data)

    def log_table(self, key: str, value: pd.DataFrame, t: int) -> None:
        if not isinstance(value, pd.DataFrame):
            return
        table_value = value.copy(deep=True)
        if self.step_metric not in table_value.columns:
            table_value[self.step_metric] = int(t)
        columns = list(table_value.columns)
        rows = [
            [record[column] for column in columns]
            for record in table_value.to_dict(orient="records")
        ]
        table = wandb.Table(columns=columns, data=rows)
        self.data_tables[key] = table
        if self.wandb is not None:
            self.wandb.log({f"{key}{self.log_suffix}": table})

    def log_directory_artifact(
        self,
        save_path: str,
        *,
        name: str,
        artifact_type: str,
        metadata: dict | None = None,
    ) -> None:
        """Log a model directory to a shared W&B run when enabled."""
        if self.wandb is None or not self.wandb_save_model:
            return
        _upload_directory_artifact(
            self.wandb,
            save_path,
            name=name,
            artifact_type=artifact_type,
            metadata=metadata,
        )

    def log_agent(self, save_path: str, t: int) -> None:
        """Log a periodic agent checkpoint to a shared W&B run when enabled."""
        self.log_directory_artifact(
            save_path,
            name="agent",
            artifact_type="agent",
            metadata={self.step_metric: int(t)},
        )

    def log_videos(
        self,
        dir: str,
        t: int,
        video_prefix: str = "replay",
    ) -> None:
        if not os.path.isdir(dir):
            return

        video_paths = []
        for root, subdirs, files in os.walk(dir):
            subdirs.sort()
            for filename in sorted(files):
                video_paths.append(join(root, filename))

        if self._metrics_file is not None and video_paths:
            source_dir = Path(dir)
            try:
                relative_dir = source_dir.relative_to(Path(self.dir) / "replays")
            except ValueError:
                safe_prefix = "".join(
                    character if character.isalnum() or character in ("-", "_") else "_"
                    for character in video_prefix
                )
                relative_dir = Path(f"t_{t}") / safe_prefix
            replay_dir = (
                Path(self._metrics_file.name).parent / "replays_saved" / relative_dir
            )
            replay_dir.mkdir(parents=True, exist_ok=True)
            for video_path in video_paths:
                copy2(video_path, replay_dir / Path(video_path).name)

        if self.wandb is None or not video_paths:
            return
        video_list = [
            wandb.Video(
                video_path,
                format=os.path.splitext(video_path)[1][1:],
            )
            for video_path in video_paths
        ]
        data = log_setup(self.step_metric, t)
        data[f"{video_prefix}{self.log_suffix}"] = video_list
        self.wandb.log(data=data)

    def finish(self) -> None:
        if self._metrics_file is not None:
            self._metrics_file.close()
            self._metrics_file = None
        if self.wandb is not None:
            self.wandb.finish()


# set up a custom logger
def get_logger(name: Optional[str] = None) -> Logger:
    logger = logging.getLogger(name=name)
    logger.handlers = []

    # output to terminal
    ch = logging.StreamHandler()
    formatter = logging.Formatter(
        "[%(levelname)s %(asctime)s] %(name)s %(message)s", "%H:%M:%S"
    )
    ch.setFormatter(formatter)
    logger.addHandler(ch)
    logger.setLevel("DEBUG")

    return logger
