from pathlib import Path
from types import SimpleNamespace

import pytest

from src.simulation.run import Simulation


@pytest.mark.parametrize("wandb_save_model", [False, True])
def test_simulation_save_obeys_wandb_save_model_and_local_cleanup(
    tmp_path,
    wandb_save_model,
):
    log_calls = []
    simulation = object.__new__(Simulation)
    simulation.args = SimpleNamespace(
        local_results_path=str(tmp_path),
        unique_token="model-save-test",
        delete_local_models=True,
        wandb_save_model=wandb_save_model,
    )
    simulation.runner = SimpleNamespace(t_env=500_000)
    simulation.learner = SimpleNamespace(
        save_models=lambda path: (Path(path) / "agent.th").write_bytes(b"weights")
    )

    def log_agent(save_path, t):
        assert (Path(save_path) / "agent.th").is_file()
        log_calls.append((save_path, t))

    simulation.logger = SimpleNamespace(info=lambda *_args: None, log_agent=log_agent)

    simulation.save()

    assert len(log_calls) == int(wandb_save_model)
    assert not (tmp_path / "models").exists()


def test_simulation_save_keeps_local_checkpoint_when_cleanup_is_unset(tmp_path):
    simulation = object.__new__(Simulation)
    simulation.args = SimpleNamespace(
        local_results_path=str(tmp_path),
        unique_token="model-save-test",
        wandb_save_model=False,
    )
    simulation.runner = SimpleNamespace(t_env=500_000)
    simulation.learner = SimpleNamespace(
        save_models=lambda path: (Path(path) / "agent.th").write_bytes(b"weights")
    )
    simulation.logger = SimpleNamespace(info=lambda *_args: None)

    simulation.save()

    assert (tmp_path / "models" / "model-save-test" / "500000" / "agent.th").is_file()
