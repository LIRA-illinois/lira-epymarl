from types import SimpleNamespace

import numpy as np

from src.simulation.evaluate import collect_context_evaluation_metrics


class _FakeEvaluationRunner:
    batch_size = 3

    def __init__(self):
        self.args = SimpleNamespace(
            common_reward=True,
            evaluation_epsilon=0.25,
        )
        self.mac = SimpleNamespace(
            msg_budget_per_agent=0,
            action_selector=SimpleNamespace(
                args=self.args,
                test_greedy=False,
            ),
        )
        self.calls = []

    def run(self, *, test_mode, return_log_stats, reset_options):
        assert self.args.evaluation_epsilon == 0.0
        assert self.mac.action_selector.test_greedy
        self.calls.append((test_mode, return_log_stats, reset_options))
        return {
            "batch": {
                "reward": np.asarray(
                    [
                        [[1.0], [0.0], [0.0]],
                        [[2.0], [3.0], [0.0]],
                        [[100.0], [0.0], [0.0]],
                    ]
                ),
                "filled": np.asarray(
                    [
                        [[1], [1], [0], [0]],
                        [[1], [1], [1], [0]],
                        [[1], [1], [1], [0]],
                    ]
                ),
            },
            "final_infos": [
                {
                    "task_completed": True,
                    "episode_had_delay": True,
                    "episode_delay_steps": 1,
                    "final_state": ((1, 1),),
                },
                {
                    "task_completed": False,
                    "episode_had_delay": False,
                    "episode_delay_steps": 0,
                    "final_state": ((2, 2),),
                },
                {
                    "task_completed": True,
                    "episode_had_delay": True,
                    "episode_delay_steps": 10,
                    "final_state": ((3, 3),),
                },
            ],
        }


def test_context_evaluation_metrics_use_exact_requested_episodes():
    runner = _FakeEvaluationRunner()

    metrics = collect_context_evaluation_metrics(
        runner,
        reset_options={"hl_task": [0, 1]},
        communication_capacity=1,
        n_eval_eps=2,
    )

    assert metrics["test_n_episodes"] == 2
    assert metrics["test_ep_length_mean"] == 1.5
    assert metrics["test_return_mean"] == 3.0
    assert metrics["test_return_std"] == 2.0
    assert metrics["test_task_completed_mean"] == 0.5
    assert metrics["test_episode_had_delay_mean"] == 0.5
    assert metrics["test_episode_delay_steps_mean"] == 0.5
    assert runner.calls == [(True, True, {"hl_task": [0, 1]})]
    assert runner.mac.msg_budget_per_agent == 0
    assert runner.args.evaluation_epsilon == 0.25
    assert not runner.mac.action_selector.test_greedy
