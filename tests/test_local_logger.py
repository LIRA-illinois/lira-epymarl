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
            run_name="metrics-test",
            wandb_team="test-entity",
            wandb_project="test-project",
            wandb_mode="offline",
            eval_run_id=None,
        ),
    )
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
