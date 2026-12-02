from src.scripts.mock_exchangeable_calibration import run_experiment


def test_mock_exchangeable_calibration_reduces_permutations_without_rate_drift():
    result = run_experiment(seed=17, n_agents=3, n_episodes=200)

    assert result["labeled_support_size"] == 120
    assert result["aggregate_support_size"] == 20
    assert result["support_reduction_factor"] == 6.0
    assert result["max_permutation_rate_disagreement"] == 0.0
