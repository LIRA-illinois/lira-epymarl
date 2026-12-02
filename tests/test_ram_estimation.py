import pytest

from src.experiments.ram_estimation import estimate_runner_ram_gb


def test_estimate_runner_ram_gb_uses_measured_values_and_linear_interpolation():
    assert estimate_runner_ram_gb(1) == pytest.approx(2.41)
    assert estimate_runner_ram_gb(10) == pytest.approx(10.15)
    assert estimate_runner_ram_gb(15) == pytest.approx((10.15 + 18.274181438999) / 2)


@pytest.mark.parametrize("parallel_envs", [0, -1, 1.5, True, "invalid"])
def test_estimate_runner_ram_gb_rejects_invalid_parallel_env_counts(parallel_envs):
    with pytest.raises(ValueError, match="positive integer"):
        estimate_runner_ram_gb(parallel_envs)
