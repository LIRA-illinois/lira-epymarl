from types import SimpleNamespace

from src.simulation.training_utils import train_replay_updates


class _Sample:
    device = "cpu"

    def __init__(self, identifier):
        self.identifier = identifier

    def max_t_filled(self):
        return 2

    def __getitem__(self, _slices):
        return self


class _Buffer:
    def __init__(self, samples):
        self.samples = list(samples)

    def can_sample(self, _batch_size):
        return bool(self.samples)

    def sample(self, _batch_size):
        return self.samples.pop(0)


def test_train_replay_updates_groups_jax_blocks_and_trains_remainder():
    class Learner:
        update_block_size = 3

        def __init__(self):
            self.blocks = []
            self.single_updates = []

        def train_many(self, batches, t_env):
            self.blocks.append(([batch.identifier for batch in batches], t_env))

        def train(self, batch, t_env, episode_num):
            self.single_updates.append((batch.identifier, t_env, episode_num))

    learner = Learner()
    train_replay_updates(
        _Buffer([_Sample(i) for i in range(5)]),
        learner,
        SimpleNamespace(batch_size=2, device="cpu"),
        n_updates=5,
        t_env=40,
        episode_num=7,
    )

    assert learner.blocks == [([0, 1, 2], 40), ([3, 4], 40)]
    assert learner.single_updates == []


def test_train_replay_updates_keeps_non_jax_updates_sequential():
    class Learner:
        def __init__(self):
            self.updates = []

        def train(self, batch, t_env, episode_num):
            self.updates.append((batch.identifier, t_env, episode_num))

    learner = Learner()
    train_replay_updates(
        _Buffer([_Sample(i) for i in range(3)]),
        learner,
        SimpleNamespace(batch_size=2, device="cpu"),
        n_updates=3,
        t_env=40,
        episode_num=7,
    )

    assert learner.updates == [(0, 40, 7), (1, 40, 8), (2, 40, 9)]
