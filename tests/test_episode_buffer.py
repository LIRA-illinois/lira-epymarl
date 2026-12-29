import numpy as np
import torch as th

from src.components.episode_buffer import EpisodeBatch
from src.components.transforms import OneHot


def _make_batch():
    scheme = {
        "state": {"vshape": (2,), "dtype": th.float32},
        "actions": {"vshape": (1,), "group": "agents", "dtype": th.long},
        "reward": {"vshape": (1,), "dtype": th.float32},
        "terminated": {"vshape": (1,), "dtype": th.uint8},
    }
    return EpisodeBatch(
        scheme,
        groups={"agents": 2},
        batch_size=3,
        max_seq_length=4,
        preprocess={"actions": ("actions_onehot", [OneHot(out_dim=3)])},
    )


def test_update_with_active_batch_indices_preserves_preprocessing_and_filled():
    batch = _make_batch()

    batch.update(
        {
            "actions": np.asarray([[1, 2], [0, 1]], dtype=np.int64),
            "reward": [(1.0,), (2.0,)],
            "terminated": [(0,), (1,)],
        },
        bs=[0, 2],
        ts=0,
    )

    transition_data = batch.data.transition_data
    assert transition_data["filled"][:, 0, 0].tolist() == [1, 0, 1]
    assert transition_data["actions"][:, 0, :, 0].tolist() == [
        [1, 2],
        [0, 0],
        [0, 1],
    ]
    assert transition_data["actions_onehot"][0, 0].tolist() == [
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
    assert transition_data["actions_onehot"][2, 0].tolist() == [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]
    assert transition_data["reward"][:, 0, 0].tolist() == [1.0, 0.0, 2.0]
    assert transition_data["terminated"][:, 0, 0].tolist() == [0, 0, 1]


def test_update_with_numpy_indices_uses_generic_indexing_semantics():
    batch = _make_batch()

    batch.update(
        {
            "actions": np.asarray([[2, 1], [1, 0]], dtype=np.int64),
            "reward": [(3.0,), (4.0,)],
            "terminated": [(0,), (1,)],
        },
        bs=np.asarray([0, 2]),
        ts=1,
    )

    transition_data = batch.data.transition_data
    assert transition_data["filled"][:, 1, 0].tolist() == [1, 0, 1]
    assert transition_data["actions"][:, 1, :, 0].tolist() == [
        [2, 1],
        [0, 0],
        [1, 0],
    ]
    assert transition_data["actions_onehot"][0, 1, 0].tolist() == [0.0, 0.0, 1.0]
    assert transition_data["actions_onehot"][2, 1, 1].tolist() == [1.0, 0.0, 0.0]


def test_update_with_duplicate_indices_preprocesses_stored_values():
    batch = _make_batch()

    batch.update(
        {"actions": np.asarray([[2, 1], [1, 0]], dtype=np.int64)},
        bs=[0, 0],
        ts=0,
    )

    transition_data = batch.data.transition_data
    expected = th.nn.functional.one_hot(
        transition_data["actions"][0, 0, :, 0],
        num_classes=3,
    ).float()
    assert th.equal(transition_data["actions_onehot"][0, 0], expected)
