import io
import logging
import os
import re
import shlex
import shutil
import subprocess
import tarfile
import webbrowser
from collections import deque
from contextlib import contextmanager
from hashlib import sha256
from math import isfinite
from os.path import isabs, join
from pathlib import Path

import yaml

_RUNNER_CONFIG_POLL_INTERVAL_SECONDS = 5


def _make_prepare_node_task():
    def prepare_node(project_dir: str, gpus: list[int], sync_wandb: bool) -> dict:
        setup_lines = [
            "set -euo pipefail",
            "test -f .venv/bin/activate",
            "git rev-parse --show-toplevel >/dev/null",
            "git diff --ignore-submodules=none --quiet -- . ':(exclude)cms_paper' && git diff --cached --ignore-submodules=none --quiet -- . ':(exclude)cms_paper' || { echo 'Repository has uncommitted changes outside cms_paper; refusing to update' >&2; git status --short --ignore-submodules=none --untracked-files=no -- . ':(exclude)cms_paper' >&2; exit 1; }",
            "git pull --ff-only",
            "git submodule sync --recursive -- . ':(exclude)cms_paper'",
            "git submodule update --init --recursive -- . ':(exclude)cms_paper'",
            "source .venv/bin/activate",
            "python --version",
        ]
        if sync_wandb:
            setup_lines.append("command -v wandb >/dev/null")

        completed = subprocess.run(
            ["bash", "-c", "\n".join(setup_lines)],
            cwd=project_dir,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode:
            raise RuntimeError(
                f"Repository/setup preflight failed in {project_dir}:\n"
                f"{completed.stdout}{completed.stderr}"
            )

        available_gpus = []
        if gpus:
            gpu_result = subprocess.run(
                ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                cwd=project_dir,
                capture_output=True,
                text=True,
                check=True,
            )
            available_gpus = [
                int(gpu) for gpu in gpu_result.stdout.splitlines() if gpu.strip()
            ]
            missing_gpus = set(gpus) - set(available_gpus)
            if missing_gpus:
                raise RuntimeError(
                    f"{project_dir} does not have configured GPU IDs: "
                    f"{sorted(missing_gpus)} (available: {sorted(available_gpus)})"
                )

        lock_path = join(project_dir, "poetry.lock")
        if not os.path.isfile(lock_path):
            raise RuntimeError(f"Missing poetry.lock in {project_dir}")
        with open(lock_path, "rb") as lock_file:
            lockfile_sha256 = sha256(lock_file.read()).hexdigest()

        wandb_dir = join(project_dir, "results", "wandb")
        baseline_runs = []
        if os.path.isdir(wandb_dir):
            baseline_runs = sorted(
                name
                for name in os.listdir(wandb_dir)
                if "-run-" in name and os.path.isdir(join(wandb_dir, name))
            )

        environment_code = (
            "import platform, sys; "
            "print(sys.version_info.major); "
            "print(platform.python_version())"
        )
        environment_result = subprocess.run(
            [join(project_dir, ".venv", "bin", "python"), "-c", environment_code],
            cwd=project_dir,
            capture_output=True,
            text=True,
            check=True,
        )
        python_major, python_version = environment_result.stdout.splitlines()

        print(completed.stdout, end="")
        return {
            "available_gpus": available_gpus,
            "baseline_runs": baseline_runs,
            "venv": {
                "python_major": int(python_major),
                "python_version": python_version,
                "lockfile_sha256": lockfile_sha256,
            },
        }

    return prepare_node


def _prepare_node_remote(ray):
    return ray.remote(_make_prepare_node_task())


class RayCluster:
    @classmethod
    @contextmanager
    def _ray_session(cls, ray_address: str, *, quiet_connection_logs: bool = False):
        try:
            import ray
            from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
        except ImportError as error:
            raise RuntimeError(
                "Ray cluster operations require the optional 'ray' dependency. "
                "Install it with `poetry install --with ray`."
            ) from error

        owns_ray = not ray.is_initialized()
        ray_logger = logging.getLogger("ray")
        previous_log_level = ray_logger.level
        try:
            if quiet_connection_logs and owns_ray:
                ray_context = ray.init(
                    address=ray_address,
                    logging_level=logging.ERROR,
                )
            elif quiet_connection_logs:
                ray_context = ray.init(logging_level=logging.ERROR)
            elif owns_ray:
                ray_context = ray.init(address=ray_address)
            else:
                ray_context = ray.init()
        finally:
            if quiet_connection_logs:
                ray_logger.setLevel(previous_log_level)
        try:
            yield ray, ray_context, NodeAffinitySchedulingStrategy
        finally:
            if owns_ray:
                ray.shutdown()

    @staticmethod
    def load_lab_hosts(config_path: str) -> list[dict]:
        with open(config_path, "r", encoding="utf8") as f:
            config = yaml.safe_load(f)

        hosts = config.get("hosts") if isinstance(config, dict) else None
        if not isinstance(hosts, list) or not hosts:
            raise ValueError(f"{config_path} must contain a non-empty hosts list")

        host_names = set()
        node_ips = set()
        required_fields = {
            "name",
            "ray_node_ip",
            "project_dir",
            "n_runners",
            "gpus",
        }
        for host in hosts:
            if not isinstance(host, dict):
                raise TypeError("Each lab host must be a mapping")
            missing_fields = required_fields - host.keys()
            if missing_fields:
                raise ValueError(
                    f"Lab host is missing required fields: {sorted(missing_fields)}"
                )

            name = host["name"]
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
                raise ValueError("Lab host names may contain only letters, digits, _ and -")
            if name in host_names:
                raise ValueError(f"Duplicate lab host name: {name}")
            host_names.add(name)

            node_ip = host["ray_node_ip"]
            if (
                not isinstance(node_ip, str)
                or not node_ip
                or any(c.isspace() for c in node_ip)
            ):
                raise ValueError(f"Invalid ray_node_ip for lab host {name}")
            if node_ip in node_ips:
                raise ValueError(f"Duplicate Ray node IP: {node_ip}")
            node_ips.add(node_ip)

            project_dir = host["project_dir"]
            if not isinstance(project_dir, str) or not isabs(project_dir):
                raise ValueError(
                    f"project_dir for lab host {name} must be an absolute path"
                )

            n_runners = host["n_runners"]
            if (
                not isinstance(n_runners, int)
                or isinstance(n_runners, bool)
                or n_runners <= 0
            ):
                raise ValueError(f"n_runners for lab host {name} must be positive")

            max_runners = host.get("max_runners", n_runners)
            if (
                not isinstance(max_runners, int)
                or isinstance(max_runners, bool)
                or max_runners < n_runners
            ):
                raise ValueError(
                    f"max_runners for lab host {name} must be an integer "
                    "greater than or equal to n_runners"
                )

            gpus = host["gpus"]
            if (
                not isinstance(gpus, list)
                or any(
                    not isinstance(gpu, int) or isinstance(gpu, bool) or gpu < 0
                    for gpu in gpus
                )
                or len(gpus) != len(set(gpus))
            ):
                raise ValueError(
                    f"gpus for lab host {name} must be unique, non-negative integers"
                )

        return hosts

    @staticmethod
    def load_runner_targets(
        cluster_config_path: str, hosts: list[dict]
    ) -> dict[str, int] | None:
        with open(cluster_config_path, "r", encoding="utf8") as f:
            config = yaml.safe_load(f)

        if not isinstance(config, dict):
            raise TypeError(f"{cluster_config_path} must contain a YAML mapping")
        ray_config = config.get("ray_cluster")
        if ray_config is None:
            return None
        if not isinstance(ray_config, dict):
            raise TypeError("ray_cluster in cluster config must be a mapping")

        configured_hosts = ray_config.get("hosts")
        if not isinstance(configured_hosts, list) or not configured_hosts:
            raise ValueError(
                f"{cluster_config_path} ray_cluster section must contain a "
                "non-empty hosts list"
            )

        capacities = {host["name"]: host["max_runners"] for host in hosts}
        targets = {}
        for host in configured_hosts:
            if not isinstance(host, dict):
                raise TypeError("Each runner target must be a mapping")
            if set(host) != {"name", "n_runners"}:
                raise ValueError(
                    "Runner target entries may contain only name and n_runners"
                )

            name = host["name"]
            if not isinstance(name, str) or name not in capacities:
                raise ValueError(f"Unknown lab host in runner targets: {name}")
            if name in targets:
                raise ValueError(f"Duplicate lab host in runner targets: {name}")

            n_runners = host["n_runners"]
            if (
                not isinstance(n_runners, int)
                or isinstance(n_runners, bool)
                or n_runners < 0
            ):
                raise ValueError(f"n_runners for lab host {name} must be non-negative")
            if n_runners > capacities[name]:
                raise ValueError(
                    f"{name} requests {n_runners} runners, exceeding its "
                    f"shared max_runners of {capacities[name]}"
                )
            targets[name] = n_runners

        missing_hosts = set(capacities) - set(targets)
        if missing_hosts:
            raise ValueError(
                "Runner targets are missing configured lab hosts: "
                + ", ".join(sorted(missing_hosts))
            )
        return targets

    @staticmethod
    def _apply_runner_targets(hosts: list[dict], cluster_config_path: str) -> None:
        targets = RayCluster.load_runner_targets(cluster_config_path, hosts)
        if targets is None:
            return
        for host in hosts:
            host["n_runners"] = targets[host["name"]]

    @staticmethod
    def _set_default_max_runners(hosts: list[dict]) -> None:
        for host in hosts:
            host.setdefault("max_runners", host["n_runners"])

    @staticmethod
    def _prepare_node(project_dir: str, gpus: list[int], sync_wandb: bool) -> dict:
        return _make_prepare_node_task()(project_dir, gpus, sync_wandb)

    @staticmethod
    def _command_option(command: str, option: str) -> str | None:
        prefix = f"--{option}="
        for token in shlex.split(command):
            if token.startswith(prefix):
                return token[len(prefix) :]
        return None

    @staticmethod
    def _normalize_resume_root(root: str) -> str:
        path = Path(root)
        if path.is_absolute():
            raise ValueError("Ray resume_artifact_root must be project-relative.")
        normalized = Path(os.path.normpath(root))
        if (
            normalized == Path(".")
            or ".." in normalized.parts
            or normalized.is_absolute()
        ):
            raise ValueError("resume_artifact_root must stay inside the project.")
        return normalized.as_posix()

    @staticmethod
    def _resume_bundle_cache_path(project_dir: str, root: str) -> Path:
        normalized_root = RayCluster._normalize_resume_root(root)
        root_hash = sha256(normalized_root.encode("utf-8")).hexdigest()
        return (
            Path(project_dir)
            / "results"
            / "ray_resume_cache"
            / "bundles"
            / f"{root_hash}.tar.gz"
        )

    @staticmethod
    def _archive_resume_checkpoints(
        project_dir: str,
        artifact_root: str,
    ) -> bytes | None:
        project_path = Path(project_dir).resolve()
        root = Path(artifact_root)
        if not root.is_absolute():
            root = project_path / root
        root = root.resolve()
        if not root.is_relative_to(project_path):
            raise ValueError("artifact_root must stay inside the Ray project.")
        checkpoint_parent = root / "per_comms_level"
        if not checkpoint_parent.is_dir():
            return None

        checkpoint_files = sorted(
            path
            for path in checkpoint_parent.glob("budget_*/resume_checkpoints/**/*")
            if path.is_file() and not path.is_symlink()
        )
        if not checkpoint_files:
            return None

        archive_buffer = io.BytesIO()
        with tarfile.open(fileobj=archive_buffer, mode="w:gz") as archive:
            for path in checkpoint_files:
                archive.add(path, arcname=path.relative_to(root).as_posix())
        return archive_buffer.getvalue()

    @staticmethod
    def _stage_resume_bundle(
        project_dir: str,
        staged_root: str,
        archive_bytes: bytes,
        archive_sha256: str,
    ) -> dict:
        if sha256(archive_bytes).hexdigest() != archive_sha256:
            raise ValueError(
                "Staged resume checkpoint bundle failed SHA-256 validation."
            )
        project_path = Path(project_dir).resolve()
        normalized_root = RayCluster._normalize_resume_root(staged_root)
        target = (project_path / normalized_root).resolve()
        if not target.is_relative_to(project_path):
            raise ValueError("Staged resume checkpoint path escapes the project.")

        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as archive:
            for member in archive.getmembers():
                member_path = Path(member.name)
                if (
                    member_path.is_absolute()
                    or ".." in member_path.parts
                    or not member.isfile()
                ):
                    raise ValueError(
                        f"Invalid entry in staged resume checkpoint bundle: "
                        f"{member.name}"
                    )
                source = archive.extractfile(member)
                if source is None:
                    raise ValueError(
                        f"Could not read staged resume checkpoint entry: {member.name}"
                    )
                destination = target / member_path
                destination.parent.mkdir(parents=True, exist_ok=True)
                with source, destination.open("wb") as output:
                    shutil.copyfileobj(source, output)
        return {
            "staged_root": normalized_root,
            "archive_sha256": archive_sha256,
        }

    @staticmethod
    def _store_resume_bundle(
        project_dir: str,
        artifact_root: str,
        archive_bytes: bytes,
    ) -> Path:
        cache_path = RayCluster._resume_bundle_cache_path(project_dir, artifact_root)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = cache_path.with_suffix(".tmp")
        temporary_path.write_bytes(archive_bytes)
        temporary_path.replace(cache_path)
        return cache_path


    @staticmethod
    def _run_queue(
        project_dir: str,
        gpu: int | None,
        commands: list[str],
    ) -> list[dict]:
        environment = os.environ.copy()
        environment["CUDA_VISIBLE_DEVICES"] = str(gpu) if gpu is not None else ""
        outcomes = []
        for command in commands:
            print(f"Starting command on {project_dir}: {command}")
            result = subprocess.run(
                ["bash", "-c", f"source .venv/bin/activate && {command}"],
                cwd=project_dir,
                env=environment,
                check=False,
            )
            artifact_root = RayCluster._command_option(command, "artifact_root")
            resume_bundle = (
                RayCluster._archive_resume_checkpoints(project_dir, artifact_root)
                if artifact_root
                else None
            )
            outcomes.append(
                {
                    "command": command,
                    "returncode": result.returncode,
                    "resume_bundle": resume_bundle,
                }
            )
        return outcomes


    @staticmethod
    def _run_command_queues(
        ray,
        run_task,
        hosts: list[dict],
        commands: deque[str],
        host_nodes: dict[str, dict],
        node_strategy,
        config_path: str,
        poll_interval: float = _RUNNER_CONFIG_POLL_INTERVAL_SECONDS,
        cluster_config_path: str | None = None,
        resume_bundle_cache_dir: str | None = None,
    ) -> list[str]:
        if poll_interval <= 0:
            raise ValueError("Runner config poll interval must be positive")

        failures = []
        pending = {}
        active_counts = [0 for _ in hosts]
        gpu_indices = [0 for _ in hosts]
        next_host_idx = 0
        last_config_error = None

        def refresh_runner_targets() -> bool:
            nonlocal last_config_error
            try:
                configured_targets = (
                    RayCluster.load_runner_targets(cluster_config_path, hosts)
                    if cluster_config_path is not None
                    else None
                )
                if configured_targets is None:
                    configured_hosts = RayCluster.load_lab_hosts(config_path)
                    if len(configured_hosts) != len(hosts):
                        raise ValueError(
                            "The configured host list cannot change while a search is running"
                        )

                    configured_targets = {}
                    for host, configured_host in zip(hosts, configured_hosts):
                        current_settings = {
                            key: value
                            for key, value in host.items()
                            if key not in {"n_runners", "max_runners"}
                        }
                        configured_settings = {
                            key: value
                            for key, value in configured_host.items()
                            if key not in {"n_runners", "max_runners"}
                        }
                        if current_settings != configured_settings:
                            raise ValueError(
                                "Only n_runners may change while a search is running"
                            )
                        configured_max_runners = configured_host.get(
                            "max_runners", host["max_runners"]
                        )
                        if configured_max_runners != host["max_runners"]:
                            raise ValueError(
                                "max_runners cannot change while a search is running"
                            )
                        configured_targets[host["name"]] = configured_host["n_runners"]

                for host in hosts:
                    target = configured_targets[host["name"]]
                    if target > host["max_runners"]:
                        raise ValueError(
                            f"{host['name']} requests {target} "
                            f"runners, exceeding its max_runners of "
                            f"{host['max_runners']}"
                        )
                    cpu_capacity = host_nodes[host["name"]]["Resources"].get("CPU", 0)
                    if target > cpu_capacity:
                        raise ValueError(
                            f"{host['name']} requests {target} "
                            f"runners but its Ray node advertises "
                            f"{cpu_capacity:g} CPUs"
                        )
            except (OSError, TypeError, ValueError, yaml.YAMLError) as error:
                error_message = str(error)
                if error_message != last_config_error:
                    print(
                        "[ray-cluster] Could not apply live runner settings; "
                        f"retaining the last valid limits: {error_message}"
                    )
                last_config_error = error_message
                return False

            last_config_error = None
            changed = False
            for host in hosts:
                old_target = host["n_runners"]
                new_target = configured_targets[host["name"]]
                if old_target != new_target:
                    host["n_runners"] = new_target
                    changed = True
                    print(
                        f"[{host['name']}] runner target changed from "
                        f"{old_target} to {new_target}"
                    )
            return changed

        def submit_command(host_idx: int) -> None:
            host = hosts[host_idx]
            command = commands[0]
            gpu_ids = host["gpus"]
            gpu = gpu_ids[gpu_indices[host_idx] % len(gpu_ids)] if gpu_ids else None
            memory_request = (
                host_nodes[host["name"]]["Resources"]["memory"]
                / host["max_runners"]
            )
            run_ref = run_task.options(
                num_cpus=1,
                memory=memory_request,
                scheduling_strategy=node_strategy(host),
            ).remote(host["project_dir"], gpu, [command])
            commands.popleft()
            pending[run_ref] = (host_idx, command)
            active_counts[host_idx] += 1
            gpu_indices[host_idx] += 1

        def submit_available_commands() -> None:
            nonlocal next_host_idx
            while commands:
                available_host_idx = None
                for offset in range(len(hosts)):
                    host_idx = (next_host_idx + offset) % len(hosts)
                    if active_counts[host_idx] < hosts[host_idx]["n_runners"]:
                        available_host_idx = host_idx
                        break
                if available_host_idx is None:
                    break
                submit_command(available_host_idx)
                next_host_idx = (available_host_idx + 1) % len(hosts)

        def print_progress() -> None:
            host_counts = ", ".join(
                f"{host['name']}={active_counts[host_idx]}/{host['n_runners']}"
                for host_idx, host in enumerate(hosts)
            )
            print(
                f"[ray-cluster] in-flight tasks: {host_counts}; "
                f"queued commands: {len(commands)}"
            )

        refresh_runner_targets()
        submit_available_commands()
        print_progress()
        while pending:
            ready_refs, _ = ray.wait(
                list(pending),
                num_returns=1,
                timeout=poll_interval,
            )
            if ready_refs:
                run_ref = ready_refs[0]
                host_idx, command = pending.pop(run_ref)
                host = hosts[host_idx]
                active_counts[host_idx] -= 1
                try:
                    outcomes = ray.get(run_ref)
                except ray.exceptions.RayError as error:
                    failures.append(
                        f"{host['name']}: {command} Ray task failed: {error}"
                    )
                else:
                    if len(outcomes) != 1:
                        raise RuntimeError(
                            f"Expected one outcome for {host['name']} command {command}"
                        )
                    resume_bundle = outcomes[0].get("resume_bundle")
                    if resume_bundle is not None:
                        artifact_root = RayCluster._command_option(
                            command,
                            "artifact_root",
                        )
                        if artifact_root is None or resume_bundle_cache_dir is None:
                            failures.append(
                                f"{host['name']}: returned resume checkpoint bundle "
                                "without an artifact root or cache directory"
                            )
                        else:
                            try:
                                cached_path = RayCluster._store_resume_bundle(
                                    resume_bundle_cache_dir,
                                    artifact_root,
                                    resume_bundle,
                                )
                            except (OSError, ValueError) as error:
                                failures.append(
                                    f"{host['name']}: failed to cache resume "
                                    f"checkpoint bundle for {artifact_root}: {error}"
                                )
                            else:
                                print(
                                    f"[{host['name']}] staged resumable checkpoints "
                                    f"to head cache {cached_path}"
                                )
                    if outcomes[0]["returncode"]:
                        failures.append(
                            f"{host['name']}: {command} exited with "
                            f"{outcomes[0]['returncode']}"
                        )

            targets_changed = refresh_runner_targets()
            submit_available_commands()
            if ready_refs or targets_changed:
                print_progress()

        return failures


    @staticmethod
    def _sync_node(project_dir: str, baseline_runs: list[str]) -> list[dict]:
        wandb_dir = join(project_dir, "results", "wandb")
        if not os.path.isdir(wandb_dir):
            return []

        baseline = set(baseline_runs)
        new_runs = sorted(
            join(wandb_dir, name)
            for name in os.listdir(wandb_dir)
            if "-run-" in name
            and name not in baseline
            and os.path.isdir(join(wandb_dir, name))
        )
        outcomes = []
        for run_dir in new_runs:
            result = subprocess.run(
                [join(project_dir, ".venv", "bin", "wandb"), "sync", run_dir],
                cwd=project_dir,
                capture_output=True,
                text=True,
                check=False,
                env={
                    **os.environ,
                    "WANDB_DIR": join(project_dir, "results", "wandb"),
                },
            )
            outcomes.append({
                "run_dir": run_dir,
                "returncode": result.returncode,
                "output": result.stdout + result.stderr,
            })
        return outcomes

    @staticmethod
    def _offline_run_dirs(project_dir: str) -> list[str]:
        wandb_dir = join(project_dir, "results", "wandb")
        if not os.path.isdir(wandb_dir):
            return []

        return sorted(
            join(wandb_dir, name)
            for name in os.listdir(wandb_dir)
            if name.startswith("offline-run-")
            and os.path.isdir(join(wandb_dir, name))
        )

    @staticmethod
    def _sync_offline_run(project_dir: str, run_dir: str) -> dict:
        expected_wandb_dir = os.path.realpath(join(project_dir, "results", "wandb"))
        if (
            os.path.dirname(os.path.realpath(run_dir)) != expected_wandb_dir
            or not os.path.basename(run_dir).startswith("offline-run-")
        ):
            return {
                "run_dir": run_dir,
                "returncode": 1,
                "output": "Refusing to sync a path outside the offline W&B run folders",
            }
        try:
            result = subprocess.run(
                [join(project_dir, ".venv", "bin", "wandb"), "sync", run_dir],
                cwd=project_dir,
                capture_output=True,
                text=True,
                check=False,
                env={
                    **os.environ,
                    "WANDB_DIR": join(project_dir, "results", "wandb"),
                },
            )
        except OSError as error:
            return {"run_dir": run_dir, "returncode": 1, "output": str(error)}
        return {
            "run_dir": run_dir,
            "returncode": result.returncode,
            "output": result.stdout + result.stderr,
        }

    @staticmethod
    def _update_checkout(project_dir: str) -> dict:
        setup_lines = [
            "set -euo pipefail",
            "git rev-parse --show-toplevel >/dev/null",
            "git diff --ignore-submodules=none --quiet -- . ':(exclude)cms_paper' && git diff --cached --ignore-submodules=none --quiet -- . ':(exclude)cms_paper' || { echo 'Repository has uncommitted changes outside cms_paper; refusing to update' >&2; git status --short --ignore-submodules=none --untracked-files=no -- . ':(exclude)cms_paper' >&2; exit 1; }",
            "git pull --ff-only",
            "git submodule sync --recursive -- . ':(exclude)cms_paper'",
            "git submodule update --init --recursive -- . ':(exclude)cms_paper'",
        ]
        try:
            completed = subprocess.run(
                ["bash", "-c", "\n".join(setup_lines)],
                cwd=project_dir,
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError as error:
            return {"returncode": 1, "output": str(error)}

        return {
            "returncode": completed.returncode,
            "output": completed.stdout + completed.stderr,
        }

    @classmethod
    def update_running_hosts(cls, config_path: str, ray_address: str) -> None:
        hosts = cls.load_lab_hosts(config_path)
        with cls._ray_session(ray_address) as (
            ray,
            _,
            NodeAffinitySchedulingStrategy,
        ):
            nodes_by_ip = {}
            for node in ray.nodes():
                if node.get("Alive"):
                    nodes_by_ip.setdefault(node["NodeManagerAddress"], []).append(node)

            running_hosts = []
            for host in hosts:
                matching_nodes = nodes_by_ip.get(host["ray_node_ip"], [])
                if not matching_nodes:
                    print(
                        f"[{host['name']}] skipped: no live Ray node at "
                        f"{host['ray_node_ip']}"
                    )
                    continue
                if len(matching_nodes) != 1:
                    raise RuntimeError(
                        f"Expected one live Ray node at {host['ray_node_ip']} for "
                        f"{host['name']}, found {len(matching_nodes)}"
                    )
                running_hosts.append((host, matching_nodes[0]))

            if not running_hosts:
                raise RuntimeError(
                    "No configured lab computers are currently live in Ray"
                )

            from src.experiments.ray_nodes_git_update import _update_checkout

            update_task = ray.remote(_update_checkout)
            references = [
                update_task.options(
                    num_cpus=0,
                    scheduling_strategy=NodeAffinitySchedulingStrategy(
                        node_id=node["NodeID"],
                        soft=False,
                    ),
                ).remote(host["project_dir"])
                for host, node in running_hosts
            ]
            outcomes = ray.get(references)

            failures = []
            for (host, _), outcome in zip(running_hosts, outcomes):
                output = outcome["output"].strip()
                if outcome["returncode"]:
                    failures.append(host["name"])
                    print(f"[{host['name']}] update failed:\n{output}")
                else:
                    print(f"[{host['name']}] checkout updated with fast-forward pull")
                    if output:
                        print(output)

            if failures:
                raise RuntimeError("Update failed on: " + ", ".join(failures))

    @classmethod
    def sync_offline_wandb_runs(
        cls,
        config_path: str,
        ray_address: str,
        selected_hosts: list[str] | None = None,
        dry_run: bool = False,
        parallelism: int = 5,
    ) -> None:
        if parallelism <= 0:
            raise ValueError("W&B sync parallelism must be positive")
        hosts = cls.load_lab_hosts(config_path)
        if selected_hosts:
            configured_names = {host["name"] for host in hosts}
            unknown_hosts = set(selected_hosts) - configured_names
            if unknown_hosts:
                raise ValueError(
                    "Unknown lab computers: " + ", ".join(sorted(unknown_hosts))
                )
            hosts = [host for host in hosts if host["name"] in selected_hosts]

        with cls._ray_session(ray_address) as (
            ray,
            _,
            NodeAffinitySchedulingStrategy,
        ):
            nodes_by_ip = {}
            for node in ray.nodes():
                if node.get("Alive"):
                    nodes_by_ip.setdefault(node["NodeManagerAddress"], []).append(node)

            running_hosts = []
            for host in hosts:
                matching_nodes = nodes_by_ip.get(host["ray_node_ip"], [])
                if not matching_nodes:
                    print(
                        f"[{host['name']}] skipped: no live Ray node at "
                        f"{host['ray_node_ip']}"
                    )
                    continue
                if len(matching_nodes) != 1:
                    raise RuntimeError(
                        f"Expected one live Ray node at {host['ray_node_ip']} for "
                        f"{host['name']}, found {len(matching_nodes)}"
                    )
                running_hosts.append((host, matching_nodes[0]))

            if not running_hosts:
                raise RuntimeError(
                    "No selected lab computers are currently live in Ray"
                )

            list_task = ray.remote(_offline_run_dirs)
            run_directories = {}
            for host, node in running_hosts:
                reference = list_task.options(
                    num_cpus=0,
                    scheduling_strategy=NodeAffinitySchedulingStrategy(
                        node_id=node["NodeID"],
                        soft=False,
                    ),
                ).remote(host["project_dir"])
                try:
                    run_directories[host["name"]] = ray.get(reference)
                except ray.exceptions.RayError as error:
                    raise RuntimeError(
                        f"[{host['name']}] could not list offline W&B runs: {error}"
                    ) from error

            failures = []
            pending_runs = [
                (host, node, run_dir)
                for host, node in running_hosts
                for run_dir in run_directories[host["name"]]
            ]
            if dry_run:
                for host, _, run_dir in pending_runs:
                    print(f"[{host['name']}] would sync {run_dir}")
                if not pending_runs:
                    print("No offline W&B runs found")
                return

            if not pending_runs:
                print("No offline W&B runs found")
                return

            sync_task = ray.remote(_sync_offline_run)
            for start in range(0, len(pending_runs), parallelism):
                batch = pending_runs[start : start + parallelism]
                references = [
                    sync_task.options(
                        num_cpus=0,
                        scheduling_strategy=NodeAffinitySchedulingStrategy(
                            node_id=node["NodeID"],
                            soft=False,
                        ),
                    ).remote(host["project_dir"], run_dir)
                    for host, node, run_dir in batch
                ]
                outcomes = []
                for (host, _, run_dir), reference in zip(batch, references):
                    try:
                        outcomes.append((host, ray.get(reference)))
                    except ray.exceptions.RayError as error:
                        failures.append(host["name"])
                        print(
                            f"[{host['name']}] W&B sync task failed for "
                            f"{run_dir}: {error}"
                        )
                for host, outcome in outcomes:
                    output = outcome["output"].strip()
                    if outcome["returncode"]:
                        failures.append(host["name"])
                        print(
                            f"[{host['name']}] sync failed for "
                            f"{outcome['run_dir']}:\n{output}"
                        )
                    else:
                        print(f"[{host['name']}] synced {outcome['run_dir']}")
                        if output:
                            print(output)

            for host, _ in running_hosts:
                if not run_directories[host["name"]]:
                    print(f"[{host['name']}] no offline W&B runs found")

            if failures:
                raise RuntimeError(
                    "W&B sync failed on: " + ", ".join(sorted(set(failures)))
                )

    def __init__(
        self,
        config_path: str,
        ray_address: str,
        sync_wandb: bool = True,
        open_ray_dashboard: bool = False,
        cluster_config_path: str | None = None,
    ) -> None:
        self.config_path = config_path
        self.cluster_config_path = cluster_config_path
        self.hosts = self.load_lab_hosts(config_path)
        self._set_default_max_runners(self.hosts)
        if cluster_config_path is not None:
            self._apply_runner_targets(self.hosts, cluster_config_path)
        self.ray_address = ray_address
        self.sync_wandb = sync_wandb
        self.open_ray_dashboard = open_ray_dashboard

    def get_host_memory_info(self) -> dict[str, dict[str, float]]:
        """Read current system RAM on each configured Ray node."""
        def probe_node_memory_gb() -> dict[str, float]:
            import psutil

            memory = psutil.virtual_memory()
            bytes_per_gib = 1024**3
            return {
                "total_gb": memory.total / bytes_per_gib,
                "available_gb": memory.available / bytes_per_gib,
            }

        with self._ray_session(self.ray_address, quiet_connection_logs=True) as (
            ray,
            _,
            NodeAffinitySchedulingStrategy,
        ):
            nodes_by_ip = {}
            for node in ray.nodes():
                if node.get("Alive"):
                    nodes_by_ip.setdefault(node["NodeManagerAddress"], []).append(node)

            probe_task = ray.remote(probe_node_memory_gb)
            hosts_to_probe = []
            probe_refs = []
            for host in self.hosts:
                matching_nodes = nodes_by_ip.get(host["ray_node_ip"], [])
                if len(matching_nodes) != 1:
                    raise ValueError(
                        f"Expected one live Ray node at {host['ray_node_ip']} for "
                        f"{host['name']}, found {len(matching_nodes)}"
                    )
                node = matching_nodes[0]
                hosts_to_probe.append(host)
                probe_refs.append(
                    probe_task.options(
                        num_cpus=0,
                        scheduling_strategy=NodeAffinitySchedulingStrategy(
                            node_id=node["NodeID"],
                            soft=False,
                        ),
                    ).remote()
                )

            measured_memory = ray.get(probe_refs)
            host_memory = {}
            for host, memory in zip(
                hosts_to_probe,
                measured_memory,
                strict=True,
            ):
                total_gb = memory["total_gb"]
                available_gb = memory["available_gb"]
                if (
                    not isfinite(total_gb)
                    or total_gb <= 0
                    or not isfinite(available_gb)
                    or available_gb < 0
                ):
                    raise RuntimeError(
                        f"{host['name']} returned invalid system memory information."
                    )
                host_memory[host["name"]] = {
                    "total_gb": total_gb,
                    "available_gb": available_gb,
                }
            return host_memory

    def run(self, commands) -> None:
        self.hosts = self.load_lab_hosts(self.config_path)
        self._set_default_max_runners(self.hosts)
        if self.cluster_config_path is not None:
            self._apply_runner_targets(self.hosts, self.cluster_config_path)
        command_queue = deque(str(command) for command in commands)
        with self._ray_session(self.ray_address, quiet_connection_logs=True) as (
            ray,
            ray_context,
            NodeAffinitySchedulingStrategy,
        ):
            dashboard_url = ray_context.dashboard_url
            if self.open_ray_dashboard and not dashboard_url:
                raise RuntimeError(
                    "The Ray dashboard is unavailable. Start the Ray head with "
                    "dashboard support enabled, then retry."
                )

            node_by_ip = {}
            for node in ray.nodes():
                if node.get("Alive"):
                    node_by_ip.setdefault(node["NodeManagerAddress"], []).append(node)

            host_nodes = {}
            for host in self.hosts:
                matching_nodes = node_by_ip.get(host["ray_node_ip"], [])
                if len(matching_nodes) != 1:
                    raise ValueError(
                        f"Expected one live Ray node at {host['ray_node_ip']} for "
                        f"{host['name']}, found {len(matching_nodes)}"
                    )
                node = matching_nodes[0]
                cpu_capacity = node.get("Resources", {}).get("CPU", 0)
                if host["max_runners"] > cpu_capacity:
                    raise ValueError(
                        f"{host['name']} allows {host['max_runners']} runners but "
                        f"its Ray node advertises {cpu_capacity:g} CPUs"
                    )
                memory_capacity = node.get("Resources", {}).get("memory")
                if (
                    not isinstance(memory_capacity, (int, float))
                    or memory_capacity <= 0
                ):
                    raise ValueError(
                        f"{host['name']} does not advertise a positive Ray memory "
                        "resource; memory-aware command scheduling is unavailable"
                    )
                host_nodes[host["name"]] = node

            def node_strategy(host):
                node = host_nodes[host["name"]]
                return NodeAffinitySchedulingStrategy(
                    node_id=node["NodeID"],
                    soft=False,
                )

            prepare_task = _prepare_node_remote(ray)
            prepare_refs = [
                prepare_task.options(
                    num_cpus=1,
                    scheduling_strategy=node_strategy(host),
                ).remote(host["project_dir"], host["gpus"], self.sync_wandb)
                for host in self.hosts
            ]
            prepared = ray.get(prepare_refs)
            for host, setup in zip(self.hosts, prepared):
                print(
                    f"[{host['name']}] updated checkout; available GPUs "
                    f"{setup['available_gpus']}"
                )
            self._ensure_matching_environments(prepared)

            resume_bundle_project_dir = os.getcwd()
            staged_resume_roots = {}
            resume_roots = sorted(
                {
                    RayCluster._normalize_resume_root(root)
                    for command in command_queue
                    if (
                        root := RayCluster._command_option(
                            command,
                            "resume_artifact_root",
                        )
                    )
                }
            )
            for resume_root in resume_roots:
                cache_path = RayCluster._resume_bundle_cache_path(
                    resume_bundle_project_dir,
                    resume_root,
                )
                if not cache_path.is_file():
                    archive_bytes = RayCluster._archive_resume_checkpoints(
                        resume_bundle_project_dir,
                        resume_root,
                    )
                    if archive_bytes is None:
                        raise FileNotFoundError(
                            f"No resumable checkpoints found for "
                            f"resume_artifact_root={resume_root}; expected a prior "
                            "Ray run or local checkpoint directory."
                        )
                    RayCluster._store_resume_bundle(
                        resume_bundle_project_dir,
                        resume_root,
                        archive_bytes,
                    )
                archive_bytes = cache_path.read_bytes()
                archive_sha256 = sha256(archive_bytes).hexdigest()
                staged_root = (
                    Path("results")
                    / "ray_resume_cache"
                    / "staged"
                    / cache_path.name.removesuffix(".tar.gz")
                ).as_posix()
                staged_resume_roots[resume_root] = staged_root

                stage_task = ray.remote(max_retries=0)(_stage_resume_bundle)
                archive_ref = ray.put(archive_bytes)
                stage_refs = [
                    (
                        host,
                        stage_task.options(
                            num_cpus=1,
                            scheduling_strategy=node_strategy(host),
                        ).remote(
                            host["project_dir"],
                            staged_root,
                            archive_ref,
                            archive_sha256,
                        ),
                    )
                    for host in self.hosts
                ]
                for host, stage_ref in stage_refs:
                    try:
                        ray.get(stage_ref)
                    except ray.exceptions.RayError as error:
                        raise RuntimeError(
                            f"Failed to stage resume checkpoints on {host['name']} "
                            f"for {resume_root}: {error}"
                        ) from error
                print(
                    f"Staged resume checkpoints for {resume_root} on "
                    f"{len(stage_refs)} Ray hosts"
                )

            if staged_resume_roots:
                rewritten_commands = []
                for command in command_queue:
                    source_root = RayCluster._command_option(
                        command,
                        "resume_artifact_root",
                    )
                    if source_root is None:
                        rewritten_commands.append(command)
                        continue
                    staged_root = staged_resume_roots[
                        RayCluster._normalize_resume_root(source_root)
                    ]
                    old_option = shlex.quote(
                        f"--resume_artifact_root={source_root}"
                    )
                    new_option = shlex.quote(
                        f"--resume_artifact_root={staged_root}"
                    )
                    if old_option not in command:
                        raise ValueError(
                            "Could not rewrite resume_artifact_root in command: "
                            f"{command}"
                        )
                    rewritten_commands.append(command.replace(old_option, new_option, 1))
                command_queue = deque(rewritten_commands)

            run_task = ray.remote(max_retries=0)(_run_queue)

            has_commands = bool(command_queue)
            if self.open_ray_dashboard and has_commands and dashboard_url:
                self._open_dashboard(dashboard_url)

            failures = self._run_command_queues(
                ray,
                run_task,
                self.hosts,
                command_queue,
                host_nodes,
                node_strategy,
                self.config_path,
                cluster_config_path=self.cluster_config_path,
                resume_bundle_cache_dir=resume_bundle_project_dir,
            )

            if self.sync_wandb:
                sync_task = ray.remote(_sync_node)
                sync_refs = [
                    sync_task.options(
                        num_cpus=1,
                        scheduling_strategy=node_strategy(host),
                    ).remote(host["project_dir"], setup["baseline_runs"])
                    for host, setup in zip(self.hosts, prepared)
                ]
                for host, sync_ref in zip(self.hosts, sync_refs):
                    try:
                        outcomes = ray.get(sync_ref)
                    except ray.exceptions.RayError as error:
                        failures.append(
                            f"{host['name']}: W&B sync Ray task failed: {error}"
                        )
                        continue
                    for outcome in outcomes:
                        if outcome["returncode"]:
                            failures.append(
                                f"{host['name']}: W&B sync failed for "
                                f"{outcome['run_dir']}: {outcome['output']}"
                            )
                        else:
                            print(f"[{host['name']}] synced {outcome['run_dir']}")

            if failures:
                raise RuntimeError("Ray cluster failures:\n" + "\n".join(failures))

    def _ensure_matching_environments(self, preparations: list[dict]) -> None:
        reference_host = self.hosts[0]
        reference_environment = preparations[0]["venv"]
        mismatches = []

        for host, preparation in zip(self.hosts[1:], preparations[1:]):
            environment = preparation["venv"]
            if (
                environment["python_major"] == reference_environment["python_major"]
                and environment["lockfile_sha256"]
                == reference_environment["lockfile_sha256"]
            ):
                continue
            differences = []
            if environment["python_major"] != reference_environment["python_major"]:
                differences.append(f"Python major {environment['python_major']}")
            if (
                environment["lockfile_sha256"]
                != reference_environment["lockfile_sha256"]
            ):
                differences.append("poetry.lock differs")
            mismatches.append(f"{host['name']} ({'; '.join(differences)})")

        if mismatches:
            raise RuntimeError(
                "Lab computer Python major versions or Poetry lockfiles differ from "
                f"{reference_host['name']} (Python major "
                f"{reference_environment['python_major']}; Python "
                f"{reference_environment['python_version']}; poetry.lock SHA-256 "
                f"{reference_environment['lockfile_sha256']}). Ensure all hosts use "
                "the same lockfile, then retry. Differences: " + "; ".join(mismatches)
            )
        print(
            "All lab computers have compatible Python majors and the same poetry.lock"
        )

    def _open_dashboard(self, dashboard_url: str) -> None:
        print(f"Ray dashboard: {dashboard_url}")
        webbrowser.open(dashboard_url)


# Keep Ray's module-level import names stable so older workers can run preflight.
def _prepare_node(project_dir: str, gpus: list[int], sync_wandb: bool) -> dict:
    return RayCluster._prepare_node(project_dir, gpus, sync_wandb)


def _run_queue(project_dir: str, gpu: int | None, commands: list[str]) -> list[dict]:
    return RayCluster._run_queue(project_dir, gpu, commands)


def _stage_resume_bundle(
    project_dir: str,
    staged_root: str,
    archive_bytes: bytes,
    archive_sha256: str,
) -> dict:
    return RayCluster._stage_resume_bundle(
        project_dir,
        staged_root,
        archive_bytes,
        archive_sha256,
    )


def _sync_node(project_dir: str, baseline_runs: list[str]) -> list[dict]:
    return RayCluster._sync_node(project_dir, baseline_runs)


def _offline_run_dirs(project_dir: str) -> list[str]:
    return RayCluster._offline_run_dirs(project_dir)


def _sync_offline_run(project_dir: str, run_dir: str) -> dict:
    return RayCluster._sync_offline_run(project_dir, run_dir)
