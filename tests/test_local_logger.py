from types import SimpleNamespace

import pandas as pd

from src.utils import logging as logging_module


def test_local_logger_persists_worker_metrics_and_replays(tmp_path, monkeypatch):
    run = type(
        "FakeRun",
        (),
        {
            "define_metric": lambda self, *args, **kwargs: None,
            "log": lambda self, data: logged_data.append(data),
            "finish": lambda self: None,
        },
    )()
    logged_data = []
    monkeypatch.setattr(logging_module.wandb, "init", lambda **kwargs: run)
    monkeypatch.setattr(logging_module.wandb, "Settings", lambda **kwargs: kwargs)
    monkeypatch.setattr(
        logging_module.wandb,
        "Image",
        lambda path: ("image", path),
    )
    monkeypatch.setattr(
        logging_module.wandb,
        "Table",
        lambda columns, data: ("table", columns, data),
    )
    monkeypatch.setattr(
        logging_module.wandb,
        "Video",
        lambda path, format: ("video", path, format),
    )
    monkeypatch.delenv("WANDB_SERVICE", raising=False)

    logger = logging_module.LocalLogger(
        dir=str(tmp_path),
        wandb_config={
            "entity": "test-entity",
            "project": "test-project",
            "id": "test-run",
            "name": "worker-test",
        },
        msg_budget_per_agent=1,
        metric_suffix="/comms_level_1.0",
        local_log_dir=str(tmp_path),
    )

    logger.log_stat("loss", 0.25, 10)
    logger.log_stat("epsilon", 0.5, 10)
    logger.log_image("curve.png", 10, key="training/curve")
    logger.log_table(
        "training/evaluation",
        pd.DataFrame([{"test_task_completed_mean": 0.5}]),
        10,
    )

    replay_dir = tmp_path / "replays" / "t_10" / "test_replay"
    replay_dir.mkdir(parents=True)
    (replay_dir / "episode.mp4").write_bytes(b"video")
    logger.log_videos(dir=str(replay_dir), t=10, video_prefix="test/replay")
    logger.finish()

    metrics = pd.read_csv(tmp_path / "training_metrics.csv")
    assert set(metrics["key"]) == {
        "metrics/loss/comms_level_1.0",
        "metrics/epsilon/comms_level_1.0",
    }
    assert (
        tmp_path / "replays_saved" / "t_10" / "test_replay" / "episode.mp4"
    ).read_bytes() == b"video"
    assert any("training/evaluation" in record for record in logged_data)
    assert any("test/replay" in record for record in logged_data)
    assert any("metrics/loss/comms_level_1.0" in record for record in logged_data)
    assert any("metrics/epsilon/comms_level_1.0" in record for record in logged_data)


def test_local_logger_uploads_periodic_model_when_enabled(tmp_path, monkeypatch):
    uploaded = []

    class FakeArtifact:
        def __init__(self, *, name, type, metadata):
            self.name = name
            self.type = type
            self.metadata = metadata
            self.files = []

        def add_file(self, path, *, name):
            self.files.append((path, name))

    class FakeRun:
        def define_metric(self, *args, **kwargs):
            pass

        def log_artifact(self, artifact):
            uploaded.append(artifact)
            return SimpleNamespace(wait=lambda: None)

        def finish(self):
            pass

    monkeypatch.setattr(logging_module.wandb, "Artifact", FakeArtifact)
    monkeypatch.setattr(logging_module.wandb, "init", lambda **kwargs: FakeRun())
    monkeypatch.setattr(logging_module.wandb, "Settings", lambda **kwargs: kwargs)

    logger = logging_module.LocalLogger(
        dir=str(tmp_path / "logs"),
        wandb_config={"entity": "test", "project": "test", "id": "test"},
        msg_budget_per_agent=2,
        wandb_save_model=True,
    )
    checkpoint_dir = tmp_path / "checkpoint"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "agent.th").write_bytes(b"checkpoint")
    logger.log_agent(str(checkpoint_dir), 500_000)
    logger.finish()

    assert len(uploaded) == 1
    assert uploaded[0].name == "agent"
    assert uploaded[0].metadata == {"t_env": 500_000}
    assert uploaded[0].files[0][1] == "agent.th"


def test_main_logger_groups_scalar_metrics_under_metrics_namespace(
    tmp_path, monkeypatch
):
    logged_data = []

    class FakeRun:
        dir = str(tmp_path)
        id = "main-test-run"

        def define_metric(self, *args, **kwargs):
            pass

        def log(self, data):
            logged_data.append(data)

        def finish(self):
            pass

    monkeypatch.setattr(logging_module.wandb, "init", lambda **kwargs: FakeRun())
    monkeypatch.setattr(logging_module.wandb, "Settings", lambda **kwargs: kwargs)

    logger = logging_module.MainLogger(
        console_logger=SimpleNamespace(info=lambda *_args, **_kwargs: None),
        config={},
        args=SimpleNamespace(
            use_wandb=True,
            wandb_save_model=True,
            run_name="metrics-test",
            wandb_team="test-entity",
            wandb_project="test-project",
            wandb_mode="offline",
            eval_run_id=None,
        ),
    )
    assert logger.wandb_save_model is True
    logger.log_stat("loss", 0.25, 10)
    logger.metric_suffix = "/comms_level_1.0"
    logger.log_stat("epsilon", 0.9, 10)
    logger.log_stat("test_return_mean", 0.75, 10)
    logger.metric_suffix = "/comms_level_0.0"
    logger.log_stat("epsilon", 1.0, 0)
    logger.finish()

    assert any(record.get("metrics/loss") == 0.25 for record in logged_data)
    assert any(
        record.get("metrics/test_return_mean/comms_level_1.0") == 0.75
        for record in logged_data
    )
    assert any(
        record.get("metrics/epsilon/comms_level_1.0") == 0.9 for record in logged_data
    )
    assert any(
        record.get("metrics/epsilon/comms_level_0.0") == 1.0 for record in logged_data
    )
    assert not any("loss" in record for record in logged_data)


def test_model_artifacts_follow_wandb_save_model_flag(tmp_path, monkeypatch):
    uploaded = []
    waited = []

    class FakeArtifact:
        def __init__(self, *, name, type, metadata):
            self.name = name
            self.type = type
            self.metadata = metadata
            self.files = []

        def add_file(self, path, *, name):
            self.files.append((path, name))

    class FakeRun:
        def log_artifact(self, artifact):
            uploaded.append(artifact)
            return SimpleNamespace(wait=lambda: waited.append(artifact.name))

    monkeypatch.setattr(logging_module.wandb, "Artifact", FakeArtifact)
    logger = object.__new__(logging_module.MainLogger)
    logger.use_wandb = True
    logger.wandb_save_model = True
    logger.wandb = FakeRun()
    logger.step_metric = "t_env"

    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    (agent_dir / "agent.th").write_bytes(b"checkpoint")
    logger.log_agent(str(agent_dir), 500_000)

    bundle_dir = tmp_path / "hierarchical"
    (bundle_dir / "option_library" / "seed_5").mkdir(parents=True)
    (bundle_dir / "option_library" / "seed_5" / "manifest.json").write_text(
        "{}", encoding="utf-8"
    )
    logger.log_directory_artifact(
        str(bundle_dir),
        name="hierarchical-policy",
        artifact_type="model",
        metadata={"seed": 5},
    )

    assert [artifact.name for artifact in uploaded] == [
        "agent",
        "hierarchical-policy",
    ]
    assert uploaded[0].metadata == {"t_env": 500_000}
    assert uploaded[0].files[0][1] == "agent.th"
    assert uploaded[1].metadata == {"seed": 5}
    assert uploaded[1].files[0][1] == "option_library/seed_5/manifest.json"
    assert waited == ["agent", "hierarchical-policy"]

    logger.wandb_save_model = False
    logger.log_agent(str(agent_dir), 1_000_000)
    logger.log_directory_artifact(
        str(bundle_dir),
        name="disabled",
        artifact_type="model",
    )
    assert len(uploaded) == 2


def test_offline_model_artifact_upload_does_not_wait(tmp_path, monkeypatch):
    uploaded = []

    class FakeArtifact:
        def __init__(self, *, name, type, metadata):
            self.name = name
            self.files = []

        def add_file(self, path, *, name):
            self.files.append((path, name))

    class FakeRun:
        settings = SimpleNamespace(mode="offline")

        def log_artifact(self, artifact):
            uploaded.append(artifact)

            def wait():
                raise AssertionError("offline artifact futures must not be waited on")

            return SimpleNamespace(wait=wait)

    monkeypatch.setattr(logging_module.wandb, "Artifact", FakeArtifact)
    logger = object.__new__(logging_module.MainLogger)
    logger.use_wandb = True
    logger.wandb_save_model = True
    logger.wandb = FakeRun()
    logger.step_metric = "t_env"

    checkpoint_dir = tmp_path / "checkpoint"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "agent.th").write_bytes(b"checkpoint")
    logger.log_agent(str(checkpoint_dir), 500_000)

    assert len(uploaded) == 1
    assert uploaded[0].name == "agent"
    assert uploaded[0].files[0][1] == "agent.th"


def test_main_logger_accepts_unset_map_name_when_naming_wandb_group(
    tmp_path, monkeypatch
):
    init_kwargs = {}

    class FakeRun:
        id = "fake-run-id"
        dir = str(tmp_path)

        def define_metric(self, *args, **kwargs):
            pass

        def log(self, data):
            pass

        def finish(self):
            pass

    def fake_init(**kwargs):
        init_kwargs.update(kwargs)
        return FakeRun()

    monkeypatch.setattr(logging_module.wandb, "init", fake_init)
    monkeypatch.setattr(logging_module.wandb, "Settings", lambda **kwargs: kwargs)

    logging_module.MainLogger(
        console_logger=SimpleNamespace(info=lambda *_args, **_kwargs: None),
        config={
            "name": "maic",
            "env": "team-nav-v0",
            "env_args": {"map_name": None, "key": "team-nav-v0"},
        },
        args=SimpleNamespace(
            use_wandb=True,
            run_name="",
            wandb_group="",
            time_id="",
            scenario="",
            unique_token="map-name-test",
            seed=1,
            wandb_team="test-entity",
            wandb_project="test-project",
            wandb_mode="offline",
            eval_run_id=None,
        ),
    )

    assert init_kwargs["group"].startswith("maic_team-nav-v0_")
    assert not init_kwargs["group"].startswith("maic_team-nav-v0__")
