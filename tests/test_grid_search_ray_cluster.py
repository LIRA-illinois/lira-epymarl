import io
import logging
import sys
import tarfile
from collections import deque
from hashlib import sha256
from types import ModuleType, SimpleNamespace

import pytest

from src.experiments import ray_cluster, ray_nodes_git_update
from src.experiments.grid_search_experiment import GridSearch
from src.experiments.ray_cluster import RayCluster


def test_grid_search_prints_total_configured_ray_runners(capsys):
    grid_search = object.__new__(GridSearch)
    grid_search.ray_cluster = SimpleNamespace(
        hosts=[
            {"name": "lab-a", "n_runners": 3, "gpus": [0]},
            {"name": "lab-b", "n_runners": 4, "gpus": [0, 1]},
        ]
    )
    host_memory = {
        "lab-a": {
            "total_gb": 64.0,
            "available_gb": 32.0,
        },
        "lab-b": {
            "total_gb": 128.0,
            "available_gb": 64.0,
        },
    }

    grid_search._print_ray_cluster_runners({1: 2.41}, n_runs=7, host_memory=host_memory)

    output = capsys.readouterr().out
    assert "Ray cluster runners:" in output
    assert "batch_size_run=1: ~2 GB" in output
    assert "- lab-a: 3 runners, GPUs [0]; up to 3 active, ~7 GB projected" in output
    assert "- lab-b: 4 runners, GPUs [0, 1]; up to 4 active, ~10 GB projected" in output
    assert "- Total available runners: 7" in output


def test_grid_search_cli_accepts_ray_computer_name(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["grid_search_experiment.py", "-e", "exp_64", "-c", "ray"],
    )

    args = object.__new__(GridSearch)._parse_args()

    assert args.experiment == "exp_64"
    assert args.computer == "ray"


def test_grid_search_projects_ram_per_ray_host_and_warns_when_over_capacity(capsys):
    grid_search = object.__new__(GridSearch)
    grid_search.args = SimpleNamespace(computer="ray")
    grid_search.ray_cluster = SimpleNamespace(
        hosts=[
            {"name": "lab-a", "n_runners": 2, "gpus": [0]},
            {"name": "lab-b", "n_runners": 2, "gpus": [0, 1]},
        ],
        get_host_memory_info=lambda: {
            "lab-a": {
                "total_gb": 32.0,
                "available_gb": 10.0,
            },
            "lab-b": {
                "total_gb": 64.0,
                "available_gb": 32.0,
            },
        },
    )

    grid_search._print_ram_estimate(
        [{"batch_size_run": [10]}],
        n_runs=3,
    )

    output = capsys.readouterr().out
    assert "Ray cluster runners:" in output
    assert output.index("Ray cluster runners:") < output.index("batch_size_run=10")
    assert "batch_size_run=10: ~10 GB" in output
    assert "lab-a: 2 runners, GPUs [0]; up to 2 active, ~20 GB projected" in output
    assert "WARNING: lab-a projection exceeds currently available RAM." in output
    assert "lab-b: 2 runners, GPUs [0, 1]; up to 2 active, ~20 GB projected" in output
    assert "WARNING: lab-b" not in output


def test_grid_search_projects_local_ram_using_active_runner_count(monkeypatch, capsys):
    import psutil

    grid_search = object.__new__(GridSearch)
    grid_search.args = SimpleNamespace(computer="lab", n_runners=4)
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: SimpleNamespace(
            total=32 * 1024**3,
            available=20 * 1024**3,
        ),
    )

    grid_search._print_ram_estimate(
        [{"batch_size_run": 10}],
        n_runs=3,
    )

    output = capsys.readouterr().out
    assert "Local machine: 3 active runners x 10 GB = 30 GB projected" in output
    assert (
        "WARNING: projected demand exceeds currently available RAM." in output
    )


def test_ram_estimate_scales_by_budget_workers_per_conditional_scenario(
    monkeypatch,
    capsys,
):
    grid_search = object.__new__(GridSearch)
    grid_search.args = SimpleNamespace(computer="local")
    hierarchical = {
        "task_sequence": [[0, 1]],
        "low_level_policy_strategy": "per_comms_level",
    }
    scenarios, _, _ = grid_search._get_scenarios(
        {
            "config": {"values": ["maic"]},
            "batch_size_run": {"values": [2]},
            "env_args.n_agents": {"values": [3, 5]},
            "hierarchical": {"values": [hierarchical]},
        },
        conditional_config={
            "env_args.n_agents": {
                3: {"msg_budget_per_agent": {"values": [[0, 1]]}},
                5: {"msg_budget_per_agent": {"values": [[0, 1, 2, 3, 4]]}},
            }
        },
    )
    monkeypatch.setattr(
        "src.experiments.grid_search_experiment.estimate_runner_ram_gb",
        lambda batch_size: float(batch_size * 2),
    )

    grid_search._print_ram_estimate(scenarios, n_runs=len(scenarios))

    output = capsys.readouterr().out
    assert "batch_size_run=2, per_comms_level_workers=2: 8 GB per runner" in output
    assert "batch_size_run=2, per_comms_level_workers=5: 20 GB per runner" in output
    assert "batch_size_run=2, per_comms_level_workers=5 (20 GB per runner)" in output


def test_ray_remote_entrypoints_keep_module_level_names():
    assert ray_cluster._prepare_node.__qualname__ == "_prepare_node"
    assert ray_cluster._run_queue.__qualname__ == "_run_queue"
    assert ray_cluster._sync_node.__qualname__ == "_sync_node"
    assert ray_nodes_git_update._update_checkout.__qualname__ == "_update_checkout"


def test_get_host_memory_info_uses_node_affine_probe(monkeypatch):
    cluster = RayCluster.__new__(RayCluster)
    cluster.hosts = [
        {
            "name": "lab-a",
            "ray_node_ip": "10.0.0.1",
        }
    ]
    cluster.ray_address = "ray-address"
    captured = {}
    fake_ray = ModuleType("ray")
    fake_ray.is_initialized = lambda: True

    def fake_init(logging_level=None):
        captured["logging_level"] = logging_level
        return SimpleNamespace(dashboard_url=None)

    fake_ray.init = fake_init
    fake_ray.nodes = lambda: [
        {
            "Alive": True,
            "NodeManagerAddress": "10.0.0.1",
            "NodeID": "node-a",
            "Resources": {"memory": 16 * 1024**3},
        }
    ]
    fake_ray.get = lambda refs: [{"total_gb": 32.0, "available_gb": 12.0} for _ in refs]

    class FakeNodeAffinitySchedulingStrategy:
        def __init__(self, node_id, soft):
            self.node_id = node_id
            self.soft = soft

    class FakeProbeTask:
        def options(self, **options):
            captured["options"] = options
            return self

        def remote(self):
            return object()

    def fake_remote(function):
        captured["remote_function"] = function
        return FakeProbeTask()

    fake_ray.remote = fake_remote
    fake_util = ModuleType("ray.util")
    fake_scheduling = ModuleType("ray.util.scheduling_strategies")
    fake_scheduling.NodeAffinitySchedulingStrategy = FakeNodeAffinitySchedulingStrategy
    fake_util.scheduling_strategies = fake_scheduling
    fake_ray.util = fake_util
    monkeypatch.setitem(sys.modules, "ray", fake_ray)
    monkeypatch.setitem(sys.modules, "ray.util", fake_util)
    monkeypatch.setitem(
        sys.modules,
        "ray.util.scheduling_strategies",
        fake_scheduling,
    )

    memory = cluster.get_host_memory_info()

    assert memory == {
        "lab-a": {
            "total_gb": 32.0,
            "available_gb": 12.0,
        }
    }
    assert captured["logging_level"] == logging.ERROR
    assert captured["options"]["num_cpus"] == 0
    strategy = captured["options"]["scheduling_strategy"]
    assert strategy.node_id == "node-a"
    assert strategy.soft is False
    assert "<locals>.probe_node_memory_gb" in captured["remote_function"].__qualname__


def test_load_lab_hosts_reads_runner_and_gpu_settings(tmp_path):
    config_path = tmp_path / "lab_hosts.yaml"
    config_path.write_text(
        "hosts: [{name: lab-a, ray_node_ip: 10.0.0.1, project_dir: /home/user/project, n_runners: 2, max_runners: 3, gpus: [0, 2]}]",
        encoding="utf8",
    )

    hosts = RayCluster.load_lab_hosts(str(config_path))

    assert hosts[0]["n_runners"] == 2
    assert hosts[0]["max_runners"] == 3
    assert hosts[0]["gpus"] == [0, 2]


def test_load_lab_hosts_requires_max_runners_at_least_n_runners(tmp_path):
    config_path = tmp_path / "lab_hosts.yaml"
    config_path.write_text(
        "hosts: [{name: lab-a, ray_node_ip: 10.0.0.1, project_dir: /home/user/project, n_runners: 2, max_runners: 1, gpus: [0]}]",
        encoding="utf8",
    )

    with pytest.raises(ValueError, match="max_runners"):
        RayCluster.load_lab_hosts(str(config_path))


def test_runner_targets_override_n_runners_but_keep_shared_cap(tmp_path):
    inventory_path = tmp_path / "lab_hosts.yaml"
    inventory_path.write_text(
        "hosts: [{name: lab-a, ray_node_ip: 10.0.0.1, "
        "project_dir: /home/user/project, n_runners: 2, max_runners: 5, "
        "gpus: [0]}]",
        encoding="utf8",
    )
    targets_path = tmp_path / "exp_47.yaml"
    targets_path.write_text(
        "ray_cluster: {hosts: [{name: lab-a, n_runners: 3}]}",
        encoding="utf8",
    )

    hosts = RayCluster.load_lab_hosts(str(inventory_path))
    RayCluster._set_default_max_runners(hosts)
    RayCluster._apply_runner_targets(hosts, str(targets_path))

    assert hosts[0]["n_runners"] == 3
    assert hosts[0]["max_runners"] == 5
    assert hosts[0]["project_dir"] == "/home/user/project"


def test_cluster_config_without_ray_section_uses_shared_runner_defaults(tmp_path):
    config_path = tmp_path / "cluster_config.yaml"
    config_path.write_text(
        "time: '0-48:00:00'\nmemory_gb: 128\ncpus_per_task: 1\n",
        encoding="utf8",
    )
    hosts = [{"name": "lab-a", "max_runners": 3, "n_runners": 2}]

    assert RayCluster.load_runner_targets(str(config_path), hosts) is None


def test_runner_target_can_disable_a_host_for_one_experiment(tmp_path):
    targets_path = tmp_path / "exp_47.yaml"
    targets_path.write_text(
        "ray_cluster: {hosts: [{name: lab-a, n_runners: 0}]}",
        encoding="utf8",
    )
    hosts = [
        {
            "name": "lab-a",
            "ray_node_ip": "10.0.0.1",
            "project_dir": "/home/user/project",
            "n_runners": 2,
            "max_runners": 3,
            "gpus": [0],
        }
    ]

    assert RayCluster.load_runner_targets(str(targets_path), hosts) == {"lab-a": 0}


def test_runner_targets_cannot_exceed_shared_cap_or_change_host_settings(tmp_path):
    targets_path = tmp_path / "exp_47.yaml"
    hosts = [
        {
            "name": "lab-a",
            "ray_node_ip": "10.0.0.1",
            "project_dir": "/home/user/project",
            "n_runners": 2,
            "max_runners": 3,
            "gpus": [0],
        }
    ]
    targets_path.write_text(
        "ray_cluster: {hosts: [{name: lab-a, n_runners: 4}]}",
        encoding="utf8",
    )

    with pytest.raises(ValueError, match="shared max_runners"):
        RayCluster.load_runner_targets(str(targets_path), hosts)

    targets_path.write_text(
        "ray_cluster: {hosts: [{name: lab-a, n_runners: 2, max_runners: 5}]}",
        encoding="utf8",
    )
    with pytest.raises(ValueError, match="only name and n_runners"):
        RayCluster.load_runner_targets(str(targets_path), hosts)


def test_load_lab_hosts_requires_absolute_project_path(tmp_path):
    config_path = tmp_path / "lab_hosts.yaml"
    config_path.write_text(
        "hosts: [{name: lab-a, ray_node_ip: 10.0.0.1, project_dir: project, n_runners: 1, gpus: [0]}]",
        encoding="utf8",
    )

    with pytest.raises(ValueError, match="absolute path"):
        RayCluster.load_lab_hosts(str(config_path))


@pytest.mark.parametrize("already_initialized", [False, True])
@pytest.mark.parametrize("quiet_connection_logs", [False, True])
def test_ray_session_only_shuts_down_ray_it_started(
    monkeypatch, already_initialized, quiet_connection_logs
):
    calls = []
    ray_logger = logging.getLogger("ray")
    previous_log_level = ray_logger.level
    fake_ray = ModuleType("ray")
    fake_ray.is_initialized = lambda: already_initialized

    def fake_init(address=None, logging_level=None):
        calls.append(("init", address, logging_level))
        if logging_level is not None:
            ray_logger.setLevel(logging_level)
        return SimpleNamespace(dashboard_url="http://localhost:8265")

    fake_ray.init = fake_init
    fake_ray.shutdown = lambda: calls.append(("shutdown", None))

    fake_util = ModuleType("ray.util")
    fake_scheduling = ModuleType("ray.util.scheduling_strategies")

    class FakeNodeAffinitySchedulingStrategy:
        pass

    fake_scheduling.NodeAffinitySchedulingStrategy = FakeNodeAffinitySchedulingStrategy
    fake_util.scheduling_strategies = fake_scheduling
    fake_ray.util = fake_util
    monkeypatch.setitem(sys.modules, "ray", fake_ray)
    monkeypatch.setitem(sys.modules, "ray.util", fake_util)
    monkeypatch.setitem(
        sys.modules,
        "ray.util.scheduling_strategies",
        fake_scheduling,
    )

    with RayCluster._ray_session(
        "ray-address",
        quiet_connection_logs=quiet_connection_logs,
    ) as (ray, context, strategy):
        assert ray is fake_ray
        assert context.dashboard_url == "http://localhost:8265"
        assert strategy is FakeNodeAffinitySchedulingStrategy

    assert ray_logger.level == previous_log_level
    expected_calls = [
        (
            "init",
            None if already_initialized else "ray-address",
            logging.ERROR if quiet_connection_logs else None,
        )
    ]
    if not already_initialized:
        expected_calls.append(("shutdown", None))
    assert calls == expected_calls


def test_runner_task_sets_requested_gpu_and_returns_command_status(
    monkeypatch,
    tmp_path,
):
    captured = {}

    def fake_run(command, cwd, env, check):
        captured["command"] = command
        captured["cwd"] = cwd
        captured["visible_gpu"] = env["CUDA_VISIBLE_DEVICES"]
        return type("Completed", (), {"returncode": 0})()

    monkeypatch.setattr("src.experiments.ray_cluster.subprocess.run", fake_run)
    checkpoint = (
        tmp_path
        / "results"
        / "hierarchical"
        / "per_comms_level"
        / "budget_0"
        / "resume_checkpoints"
        / "t_env_50"
        / "resume_metadata.json"
    )
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_text('{"t_env": 50}', encoding="utf-8")
    outcomes = RayCluster._run_queue(
        str(tmp_path),
        gpu=5,
        commands=[
            (
                "python src/main.py --debug "
                "--artifact_root=results/hierarchical"
            )
        ],
    )

    assert captured["cwd"] == str(tmp_path)
    assert captured["visible_gpu"] == "5"
    assert "source .venv/bin/activate" in captured["command"][-1]
    assert outcomes[0]["returncode"] == 0
    with tarfile.open(
        fileobj=io.BytesIO(outcomes[0]["resume_bundle"]),
        mode="r:gz",
    ) as archive:
        assert archive.getnames() == [
            (
                "per_comms_level/budget_0/resume_checkpoints/t_env_50/"
                "resume_metadata.json"
            )
        ]


def test_resume_bundle_stages_from_head_cache_to_another_host(tmp_path):
    head_project = tmp_path / "head"
    worker_project = tmp_path / "worker"
    source_root = "results/hierarchical_artifacts/old_run/01/seed_101"
    checkpoint = (
        head_project
        / source_root
        / "per_comms_level"
        / "budget_0"
        / "resume_checkpoints"
        / "t_env_50"
        / "resume_metadata.json"
    )
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_text('{"t_env": 50}', encoding="utf-8")

    archive = RayCluster._archive_resume_checkpoints(
        str(head_project),
        source_root,
    )
    assert archive is not None
    cache_path = RayCluster._store_resume_bundle(
        str(head_project),
        source_root,
        archive,
    )
    staged_root = "results/ray_resume_cache/staged/source"
    result = RayCluster._stage_resume_bundle(
        str(worker_project),
        staged_root,
        cache_path.read_bytes(),
        sha256(archive).hexdigest(),
    )

    assert result["staged_root"] == staged_root
    staged_checkpoint = (
        worker_project
        / staged_root
        / "per_comms_level"
        / "budget_0"
        / "resume_checkpoints"
        / "t_env_50"
        / "resume_metadata.json"
    )
    assert staged_checkpoint.read_text(encoding="utf-8") == '{"t_env": 50}'


def test_command_queue_caches_returned_resume_bundle_on_head(tmp_path):
    class FakeRef:
        pass

    class FakeRay:
        exceptions = SimpleNamespace(RayError=RuntimeError)

        def get(self, _ref):
            return [{"returncode": 0, "resume_bundle": b"checkpoint bundle"}]

        def wait(self, refs, num_returns, timeout):
            return refs[:num_returns], refs[num_returns:]

    class FakeRunTask:
        def options(self, **_options):
            return self

        def remote(self, _project_dir, _gpu, _commands):
            return FakeRef()

    config_path = tmp_path / "lab_hosts.yaml"
    config_path.write_text(
        "hosts:\n"
        "  - name: lab-a\n"
        "    ray_node_ip: 10.0.0.1\n"
        "    project_dir: /home/lab-a\n"
        "    n_runners: 1\n"
        "    gpus: []\n",
        encoding="utf-8",
    )
    artifact_root = "results/hierarchical_artifacts/run/01/seed_101"
    failures = RayCluster._run_command_queues(
        FakeRay(),
        FakeRunTask(),
        [
            {
                "name": "lab-a",
                "ray_node_ip": "10.0.0.1",
                "project_dir": "/home/lab-a",
                "n_runners": 1,
                "max_runners": 1,
                "gpus": [],
            }
        ],
        deque(
            [
                (
                    "python src/main.py "
                    f"--artifact_root={artifact_root}"
                )
            ]
        ),
        {"lab-a": {"Resources": {"CPU": 1, "memory": 1024}}},
        lambda _host: "node-a",
        str(config_path),
        resume_bundle_cache_dir=str(tmp_path / "head"),
    )

    cache_path = RayCluster._resume_bundle_cache_path(
        str(tmp_path / "head"),
        artifact_root,
    )
    assert failures == []
    assert cache_path.read_bytes() == b"checkpoint bundle"


def test_central_command_queue_dispatches_to_any_host_with_capacity(tmp_path):
    class FakeRef:
        def __init__(self, command):
            self.command = command

    class FakeRay:
        exceptions = SimpleNamespace(RayError=RuntimeError)

        def __init__(self):
            self.wait_count = 0

        def get(self, ref):
            return [{"returncode": 0}]

        def wait(self, refs, num_returns, timeout):
            self.wait_count += 1
            ready_idx = 1 if self.wait_count == 1 else 0
            return [refs[ready_idx]], [
                ref for idx, ref in enumerate(refs) if idx != ready_idx
            ]

    class FakeRunTask:
        def __init__(self):
            self.commands = []

        def options(self, **options):
            return self

        def remote(self, project_dir, gpu, commands):
            command = commands[0]
            self.commands.append((project_dir, gpu, command))
            return FakeRef(command)

    config_path = tmp_path / "lab_hosts.yaml"
    config_path.write_text(
        "hosts:\n"
        "  - name: lab-a\n"
        "    ray_node_ip: 10.0.0.1\n"
        "    project_dir: /home/lab-a\n"
        "    n_runners: 1\n"
        "    max_runners: 1\n"
        "    gpus: [0]\n"
        "  - name: lab-b\n"
        "    ray_node_ip: 10.0.0.2\n"
        "    project_dir: /home/lab-b\n"
        "    n_runners: 2\n"
        "    max_runners: 2\n"
        "    gpus: [1]\n",
        encoding="utf8",
    )
    hosts = [
        {
            "name": "lab-a",
            "ray_node_ip": "10.0.0.1",
            "project_dir": "/home/lab-a",
            "n_runners": 1,
            "max_runners": 1,
            "gpus": [0],
        },
        {
            "name": "lab-b",
            "ray_node_ip": "10.0.0.2",
            "project_dir": "/home/lab-b",
            "n_runners": 2,
            "max_runners": 2,
            "gpus": [1],
        },
    ]
    host_nodes = {
        "lab-a": {"Resources": {"CPU": 2, "memory": 1000}},
        "lab-b": {"Resources": {"CPU": 3, "memory": 1000}},
    }
    task = FakeRunTask()

    failures = RayCluster._run_command_queues(
        FakeRay(),
        task,
        hosts,
        deque(["run-1", "run-2", "run-3", "run-4"]),
        host_nodes,
        lambda host: f"node-for-{host['name']}",
        str(config_path),
    )

    assert task.commands == [
        ("/home/lab-a", 0, "run-1"),
        ("/home/lab-b", 1, "run-2"),
        ("/home/lab-b", 1, "run-3"),
        ("/home/lab-b", 1, "run-4"),
    ]
    assert failures == []


def test_command_queue_applies_live_runner_changes_and_preserves_failures(tmp_path):
    class RayTaskFailure(Exception):
        pass

    class FakeRef:
        def __init__(self, command):
            self.command = command

    class FakeRay:
        exceptions = SimpleNamespace(RayError=RayTaskFailure)

        def __init__(self):
            self.wait_calls = []

        def get(self, ref):
            if ref.command == "oom":
                write_config(1)
                raise RayTaskFailure("worker died")
            if ref.command == "success":
                write_config(3)
            return [{"returncode": 1 if ref.command == "nonzero" else 0}]

        def wait(self, refs, num_returns, timeout):
            self.wait_calls.append([ref.command for ref in refs])
            return refs[:num_returns], refs[num_returns:]

    class FakeRunTask:
        def __init__(self):
            self.options_seen = []
            self.commands = []

        def options(self, **options):
            self.options_seen.append(options)
            return self

        def remote(self, project_dir, gpu, commands):
            assert len(commands) == 1
            self.commands.append((project_dir, gpu, commands[0]))
            return FakeRef(commands[0])

    config_path = tmp_path / "lab_hosts.yaml"

    def write_config(n_runners):
        config_path.write_text(
            f"ray_cluster: {{hosts: [{{name: lab-a, n_runners: {n_runners}}}]}}",
            encoding="utf8",
        )

    hosts = [
        {
            "name": "lab-a",
            "ray_node_ip": "10.0.0.1",
            "project_dir": "/home/user/project",
            "n_runners": 2,
            "max_runners": 3,
            "gpus": [0, 2],
        }
    ]
    commands = deque(["oom", "nonzero", "success", "extra-1", "extra-2", "extra-3"])
    host_nodes = {"lab-a": {"Resources": {"CPU": 4, "memory": 1000}}}
    task = FakeRunTask()
    write_config(2)
    ray = FakeRay()

    failures = RayCluster._run_command_queues(
        ray,
        task,
        hosts,
        commands,
        host_nodes,
        lambda host: f"node-for-{host['name']}",
        str(config_path),
        cluster_config_path=str(config_path),
    )

    assert task.commands == [
        ("/home/user/project", 0, "oom"),
        ("/home/user/project", 2, "nonzero"),
        ("/home/user/project", 0, "success"),
        ("/home/user/project", 2, "extra-1"),
        ("/home/user/project", 0, "extra-2"),
        ("/home/user/project", 2, "extra-3"),
    ]
    assert [options["memory"] for options in task.options_seen] == [
        1000 / 3,
        1000 / 3,
        1000 / 3,
        1000 / 3,
        1000 / 3,
        1000 / 3,
    ]
    assert all(options["num_cpus"] == 1 for options in task.options_seen)
    assert ray.wait_calls[1] == ["nonzero"]
    assert failures == [
        "lab-a: oom Ray task failed: worker died",
        "lab-a: nonzero exited with 1",
    ]


def test_checkout_update_fast_forwards_without_resetting_or_cleaning(
    tmp_path, monkeypatch
):
    captured = {}

    def fake_run(command, cwd, capture_output, text, check):
        captured["command"] = command
        captured["cwd"] = cwd
        return type(
            "Completed",
            (),
            {"returncode": 0, "stdout": "Already up to date.\n", "stderr": ""},
        )()

    monkeypatch.setattr("src.experiments.ray_cluster.subprocess.run", fake_run)

    outcome = RayCluster._update_checkout(str(tmp_path))
    shell_script = captured["command"][-1]

    assert captured["cwd"] == str(tmp_path)
    assert "git pull --ff-only" in shell_script
    assert "git diff --ignore-submodules=none --quiet -- . ':(exclude)cms_paper'" in shell_script
    assert (
        "git status --short --ignore-submodules=none --untracked-files=no -- . "
        "':(exclude)cms_paper'"
    ) in shell_script
    assert "git submodule foreach" not in shell_script
    assert "git submodule sync --recursive -- . ':(exclude)cms_paper'" in shell_script
    assert (
        "git submodule update --init --recursive -- . ':(exclude)cms_paper'"
        in shell_script
    )
    assert "git reset" not in shell_script
    assert "git clean" not in shell_script
    assert outcome["returncode"] == 0


def test_prepare_node_remote_uses_nested_cms_aware_task(tmp_path, monkeypatch):
    captured_scripts = []
    remote_functions = []
    (tmp_path / "poetry.lock").write_text("lock", encoding="utf8")

    def fake_run(command, cwd, capture_output, text, check):
        if command[:2] == ["bash", "-c"]:
            captured_scripts.append(command[-1])
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(returncode=0, stdout="3\n3.12.15\n", stderr="")

    def fake_remote(function):
        remote_functions.append(function)
        return function

    monkeypatch.setattr("src.experiments.ray_cluster.subprocess.run", fake_run)

    prepare_task = ray_cluster._prepare_node_remote(
        SimpleNamespace(remote=fake_remote)
    )
    prepare_task(str(tmp_path), gpus=[], sync_wandb=False)

    assert len(remote_functions) == 1
    assert "<locals>.prepare_node" in remote_functions[0].__qualname__
    assert len(captured_scripts) == 1
    script = captured_scripts[0]
    assert "git diff --ignore-submodules=none --quiet -- . ':(exclude)cms_paper'" in script
    assert "git submodule foreach" not in script
    assert "git submodule update --init --recursive -- . ':(exclude)cms_paper'" in script
    assert (
        "git status --short --ignore-submodules=none --untracked-files=no -- . "
        "':(exclude)cms_paper'"
    ) in script


def test_preflight_accepts_python_minor_and_tooling_differences(capsys):
    cluster = RayCluster.__new__(RayCluster)
    cluster.hosts = [{"name": "lab-a"}, {"name": "lab-b"}]
    cluster._ensure_matching_environments([
        {
            "venv": {
                "python_major": 3,
                "python_version": "3.12.15",
                "lockfile_sha256": "shared-lock",
                "packages": ("poetry==2.5.1",),
            }
        },
        {
            "venv": {
                "python_major": 3,
                "python_version": "3.13.1",
                "lockfile_sha256": "shared-lock",
                "packages": ("poetry==2.5.2",),
            }
        },
    ])

    assert "compatible Python majors" in capsys.readouterr().out


def test_preflight_rejects_different_lockfiles():
    cluster = RayCluster.__new__(RayCluster)
    cluster.hosts = [{"name": "lab-a"}, {"name": "lab-b"}]

    with pytest.raises(
        RuntimeError, match="Python major versions or Poetry lockfiles differ"
    ):
        cluster._ensure_matching_environments([
            {
                "venv": {
                    "python_major": 3,
                    "python_version": "3.12.15",
                    "lockfile_sha256": "lock-a",
                }
            },
            {
                "venv": {
                    "python_major": 3,
                    "python_version": "3.12.15",
                    "lockfile_sha256": "lock-b",
                }
            },
        ])


def test_preflight_rejects_different_python_major_versions():
    cluster = RayCluster.__new__(RayCluster)
    cluster.hosts = [{"name": "lab-a"}, {"name": "lab-b"}]

    with pytest.raises(RuntimeError, match="Python major 4"):
        cluster._ensure_matching_environments([
            {
                "venv": {
                    "python_major": 3,
                    "python_version": "3.12.15",
                    "lockfile_sha256": "shared-lock",
                }
            },
            {
                "venv": {
                    "python_major": 4,
                    "python_version": "4.0.0",
                    "lockfile_sha256": "shared-lock",
                }
            },
        ])


def test_wandb_sync_only_selects_new_run_folders(tmp_path, monkeypatch):
    wandb_dir = tmp_path / "results" / "wandb"
    (wandb_dir / "offline-run-old").mkdir(parents=True)
    (wandb_dir / "offline-run-new").mkdir()
    sync_calls = []

    def fake_run(command, cwd, capture_output, text, check, env):
        sync_calls.append(command[-1])
        assert env["WANDB_DIR"] == str(wandb_dir)
        return type("Completed", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr("src.experiments.ray_cluster.subprocess.run", fake_run)

    outcomes = RayCluster._sync_node(str(tmp_path), ["offline-run-old"])

    assert sync_calls == [str(wandb_dir / "offline-run-new")]
    assert len(outcomes) == 1
    assert outcomes[0]["returncode"] == 0


def test_manual_wandb_sync_selects_only_offline_runs(tmp_path, monkeypatch):
    wandb_dir = tmp_path / "results" / "wandb"
    (wandb_dir / "offline-run-finished").mkdir(parents=True)
    (wandb_dir / "offline-run-another").mkdir()
    (wandb_dir / "run-online").mkdir()
    sync_calls = []

    def fake_run(command, cwd, capture_output, text, check, env):
        sync_calls.append(command[-1])
        assert env["WANDB_DIR"] == str(wandb_dir)
        return type("Completed", (), {"returncode": 0, "stdout": "ok", "stderr": ""})()

    monkeypatch.setattr("src.experiments.ray_cluster.subprocess.run", fake_run)

    offline_runs = RayCluster._offline_run_dirs(str(tmp_path))
    outcomes = [
        RayCluster._sync_offline_run(str(tmp_path), run_dir)
        for run_dir in offline_runs
    ]

    assert sync_calls == [
        str(wandb_dir / "offline-run-another"),
        str(wandb_dir / "offline-run-finished"),
    ]
    assert all(outcome["returncode"] == 0 for outcome in outcomes)


def test_manual_wandb_sync_dry_run_does_not_upload(tmp_path, monkeypatch):
    wandb_dir = tmp_path / "results" / "wandb"
    (wandb_dir / "offline-run-finished").mkdir(parents=True)

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("dry run must not invoke wandb sync")

    monkeypatch.setattr("src.experiments.ray_cluster.subprocess.run", fail_if_called)

    offline_runs = RayCluster._offline_run_dirs(str(tmp_path))

    assert offline_runs == [str(wandb_dir / "offline-run-finished")]


def test_manual_wandb_sync_rejects_non_offline_paths(tmp_path):
    outcome = RayCluster._sync_offline_run(
        str(tmp_path),
        str(tmp_path / "results" / "wandb" / "run-online"),
    )

    assert outcome["returncode"] == 1
    assert "Refusing to sync" in outcome["output"]


def test_dashboard_opens_when_requested(monkeypatch):
    opened_urls = []
    monkeypatch.setattr(
        "src.experiments.ray_cluster.webbrowser.open",
        lambda url: opened_urls.append(url),
    )
    cluster = RayCluster.__new__(RayCluster)

    cluster._open_dashboard("http://127.0.0.1:8265")

    assert opened_urls == ["http://127.0.0.1:8265"]
