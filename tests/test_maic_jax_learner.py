from types import SimpleNamespace

import numpy as np
import pytest
import torch as th

jax = pytest.importorskip("jax")
jnp = jax.numpy

from src.components.episode_buffer import EpisodeBatch
from src.components.transforms import OneHot
from src.controllers.maic_controller import MAICMAC
from src.controllers.maic_jax_controller import MAICJaxMAC
from src.learners.maic_jax_learner import MAICJaxLearner, _batch_to_jax
from src.learners.maic_learner import MAICLearner
from src.modules.agents.maic_jax import (
    jax_variables_to_torch_state,
    torch_state_to_jax_variables,
)
from src.modules.mixers.qmix import QMixer
from src.modules.mixers.qmix_jax import (
    jax_qmix_state_to_torch,
    qmix_forward,
    torch_qmix_state_to_jax,
)


def _args(**kwargs):
    values = {
        "seed": 17,
        "use_cuda": False,
        "n_agents": 3,
        "n_actions": 4,
        "hidden_dim": 8,
        "nn_hidden_size": 8,
        "latent_dim": 2,
        "attention_dim": 4,
        "var_floor": 0.002,
        "mi_loss_weight": 0.001,
        "entropy_loss_weight": 0.01,
        "condition_on_msg_budget": False,
        "condition_on_subtask": False,
        "subtask_contexts": [],
        "unique_policy_per_msg_budget": False,
        "msg_filter_type": "hard_topk",
        "msg_drop_rate": None,
        "team_msg_drop_rate": None,
        "obs_last_action": False,
        "obs_agent_id": False,
        "agent_output_type": "q",
        "action_selector": "epsilon_greedy",
        "epsilon_start": 1.0,
        "epsilon_finish": 0.05,
        "epsilon_anneal_time": 100,
        "evaluation_epsilon": 0.0,
        "state_shape": (6,),
        "mixer": "qmix",
        "mixing_embed_dim": 5,
        "hypernet_layers": 2,
        "hypernet_embed": 7,
        "episode_limit": 3,
        "env_args": {},
        "target_update_interval": 1,
        "learner_log_interval": 1,
        "grad_norm_clip": 10.0,
        "lr": 0.001,
        "optim_alpha": 0.99,
        "optim_eps": 1e-5,
        "double_q": True,
        "gamma": 0.99,
    }
    return SimpleNamespace(**(values | kwargs))


def _scheme_and_batch(args):
    scheme = {
        "state": {"vshape": args.state_shape},
        "obs": {"vshape": (5,), "group": "agents"},
        "actions": {"vshape": (1,), "group": "agents", "dtype": th.long},
        "avail_actions": {
            "vshape": (args.n_actions,),
            "group": "agents",
            "dtype": th.int,
        },
        "terminated": {"vshape": (1,), "dtype": th.uint8},
        "reward": {"vshape": (1,)},
    }
    if args.condition_on_msg_budget:
        scheme["policy_context"] = {"vshape": (1,)}
    batch = EpisodeBatch(
        scheme,
        groups={"agents": args.n_agents},
        batch_size=2,
        max_seq_length=4,
        preprocess={"actions": ("actions_onehot", [OneHot(out_dim=args.n_actions)])},
        device="cpu",
    )
    transitions = {
        "state": th.randn(2, 4, *args.state_shape),
        "obs": th.randn(2, 4, args.n_agents, 5),
        "actions": th.randint(args.n_actions, (2, 4, args.n_agents, 1), dtype=th.long),
        "avail_actions": th.ones(2, 4, args.n_agents, args.n_actions, dtype=th.int),
        "terminated": th.tensor([[[0], [0], [1], [0]]] * 2, dtype=th.uint8),
        "reward": th.randn(2, 4, 1),
    }
    if args.condition_on_msg_budget:
        transitions["policy_context"] = th.tensor(
            [
                [[0.0] for _ in range(4)],
                [[1.0] for _ in range(4)],
            ]
        )
    batch.update(transitions, ts=slice(None))
    return scheme, batch


def test_torch_maic_checkpoint_preserves_target_network_state(tmp_path):
    args = _args(device="cpu", agent="maic")
    scheme, _ = _scheme_and_batch(args)

    class Logger:
        pass

    learner = MAICLearner(
        MAICMAC(scheme, {"agents": args.n_agents}, args),
        scheme,
        Logger(),
        args,
    )
    with th.no_grad():
        for parameter in learner.target_mac.agent.parameters():
            parameter.add_(1.0)
        for parameter in learner.target_mixer.parameters():
            parameter.add_(1.0)
    learner.last_target_update_t_env = 123
    learner.save_models(str(tmp_path))

    restored = MAICLearner(
        MAICMAC(scheme, {"agents": args.n_agents}, args),
        scheme,
        Logger(),
        args,
    )
    restored.load_models(str(tmp_path))

    for name, value in learner.target_mac.agent.state_dict().items():
        th.testing.assert_close(restored.target_mac.agent.state_dict()[name], value)
    for name, value in learner.target_mixer.state_dict().items():
        th.testing.assert_close(restored.target_mixer.state_dict()[name], value)
    assert restored.last_target_update_t_env == 123


@pytest.mark.parametrize("hypernet_layers", [1, 2])
def test_jax_qmix_matches_torch_qmix(hypernet_layers):
    args = _args(hypernet_layers=hypernet_layers)
    mixer = QMixer(args)
    params = torch_qmix_state_to_jax(mixer.state_dict(), args)
    agent_qs = th.randn(2, 4, args.n_agents)
    states = th.randn(2, 4, *args.state_shape)

    expected = mixer(agent_qs, states)
    actual = qmix_forward(
        params,
        jnp.asarray(agent_qs.numpy()),
        jnp.asarray(states.numpy()),
        n_agents=args.n_agents,
        embed_dim=args.mixing_embed_dim,
    )

    np.testing.assert_allclose(
        np.asarray(actual),
        expected.detach().numpy(),
        rtol=1e-5,
        atol=1e-6,
    )


def test_jax_maic_learner_updates_and_round_trips_checkpoint(tmp_path):
    args = _args(condition_on_msg_budget=True)
    scheme, batch = _scheme_and_batch(args)
    mac = MAICJaxMAC(scheme, {"agents": args.n_agents}, args)

    selected_actions = mac.select_actions(
        batch,
        t_ep=0,
        t_env=0,
        test_mode=True,
    )
    assert selected_actions.shape == (batch.batch_size, args.n_agents)
    selected_subset = mac.select_actions(
        batch,
        t_ep=0,
        t_env=0,
        bs=[1],
        test_mode=True,
    )
    assert selected_subset.shape == (1, args.n_agents)

    class Logger:
        def __init__(self):
            self.stats = {}

        def log_stat(self, name, value, t):
            self.stats[name] = (value, t)

    logger = Logger()
    learner = MAICJaxLearner(mac, scheme, logger, args)
    initial_kernel = np.asarray(mac.params["fc1"]["kernel"]).copy()
    learner.train(batch, t_env=1, episode_num=0)

    assert not np.array_equal(
        initial_kernel,
        np.asarray(learner.params["agent"]["fc1"]["kernel"]),
    )
    assert np.isfinite(logger.stats["loss"][0])
    assert "mi_loss" in logger.stats
    assert "entropy_loss" in logger.stats

    learner.target_params = jax.tree_util.tree_map(
        lambda value: value + 1,
        learner.target_params,
    )
    learner.target_batch_stats = jax.tree_util.tree_map(
        lambda value: value + 1,
        learner.target_batch_stats,
    )
    learner.last_target_update_t_env = 123
    learner.save_models(tmp_path)
    restored_mac = MAICJaxMAC(scheme, {"agents": args.n_agents}, args)
    restored_learner = MAICJaxLearner(restored_mac, scheme, logger, args)
    restored_learner.load_models(tmp_path)

    np.testing.assert_allclose(
        np.asarray(restored_learner.params["agent"]["fc1"]["kernel"]),
        np.asarray(learner.params["agent"]["fc1"]["kernel"]),
    )
    np.testing.assert_allclose(
        np.asarray(restored_learner.params["mixer"]["hyper_w_1"]["dense1"]["kernel"]),
        np.asarray(learner.params["mixer"]["hyper_w_1"]["dense1"]["kernel"]),
    )
    for expected, actual in zip(
        jax.tree_util.tree_leaves(learner.target_params),
        jax.tree_util.tree_leaves(restored_learner.target_params),
        strict=True,
    ):
        np.testing.assert_allclose(np.asarray(actual), np.asarray(expected))
    for expected, actual in zip(
        jax.tree_util.tree_leaves(learner.target_batch_stats),
        jax.tree_util.tree_leaves(restored_learner.target_batch_stats),
        strict=True,
    ):
        np.testing.assert_allclose(np.asarray(actual), np.asarray(expected))
    assert restored_learner.last_target_update_t_env == 123
    assert (tmp_path / "optax_state.npz").is_file()


def test_jax_maic_train_many_matches_sequential_updates():
    sequential_args = _args(jax_learner_scan_unroll=1)
    block_args = _args(jax_learner_scan_unroll=8)
    scheme, batch = _scheme_and_batch(sequential_args)

    class Logger:
        def __init__(self):
            self.stats = {}

        def log_stat(self, name, value, t):
            self.stats[name] = (value, t)

    sequential_logger = Logger()
    block_logger = Logger()
    sequential_mac = MAICJaxMAC(
        scheme, {"agents": sequential_args.n_agents}, sequential_args
    )
    block_mac = MAICJaxMAC(scheme, {"agents": block_args.n_agents}, block_args)
    sequential_learner = MAICJaxLearner(
        sequential_mac, scheme, sequential_logger, sequential_args
    )
    block_learner = MAICJaxLearner(block_mac, scheme, block_logger, block_args)

    for episode_num in range(3):
        sequential_learner.train(batch, t_env=3, episode_num=episode_num)
    block_learner.train_many([batch, batch, batch], t_env=3)

    for left_tree, right_tree in (
        (sequential_learner.params, block_learner.params),
        (sequential_learner.batch_stats, block_learner.batch_stats),
        (sequential_learner.target_params, block_learner.target_params),
        (sequential_learner.target_batch_stats, block_learner.target_batch_stats),
        (sequential_learner.opt_state, block_learner.opt_state),
        (sequential_learner._rng_key, block_learner._rng_key),
    ):
        for left, right in zip(
            jax.tree_util.tree_leaves(left_tree),
            jax.tree_util.tree_leaves(right_tree),
        ):
            np.testing.assert_allclose(
                np.asarray(left),
                np.asarray(right),
                rtol=1e-5,
                atol=1e-6,
            )

    assert (
        sequential_learner.last_target_update_t_env
        == block_learner.last_target_update_t_env
    )
    assert sequential_learner.log_stats_t == block_learner.log_stats_t
    assert sequential_logger.stats.keys() == block_logger.stats.keys()
    for name in sequential_logger.stats:
        np.testing.assert_allclose(
            sequential_logger.stats[name][0],
            block_logger.stats[name][0],
            rtol=1e-5,
            atol=1e-6,
        )
        assert sequential_logger.stats[name][1] == block_logger.stats[name][1]


@pytest.mark.parametrize("n_agents", [5, 7])
def test_jax_maic_learner_updates_for_exp58_team_sizes(n_agents):
    args = _args(n_agents=n_agents, n_actions=5)
    scheme, batch = _scheme_and_batch(args)
    mac = MAICJaxMAC(scheme, {"agents": n_agents}, args)

    class Logger:
        def __init__(self):
            self.stats = {}

        def log_stat(self, name, value, t):
            self.stats[name] = (float(value), t)

    logger = Logger()
    learner = MAICJaxLearner(mac, scheme, logger, args)
    learner.train(batch, t_env=1, episode_num=0)

    assert np.isfinite(logger.stats["loss"][0])


def test_fixed_length_padding_matches_truncated_learner_update():
    args = _args()
    scheme, batch = _scheme_and_batch(args)
    batch.data.transition_data["filled"][:, 2:] = 0
    valid_length = int(batch.max_t_filled().item())
    truncated_batch = batch[:, :valid_length]

    mac = MAICJaxMAC(scheme, {"agents": args.n_agents}, args)

    class Logger:
        def __init__(self):
            self.stats = {}

        def log_stat(self, name, value, t):
            self.stats[name] = (value, t)

    truncated_logger = Logger()
    padded_logger = Logger()
    truncated_learner = MAICJaxLearner(mac, scheme, truncated_logger, args)
    truncated_learner.max_sequence_length = valid_length
    padded_mac = MAICJaxMAC(scheme, {"agents": args.n_agents}, args)
    padded_learner = MAICJaxLearner(padded_mac, scheme, padded_logger, args)
    padded_learner.params = truncated_learner.params
    padded_learner.batch_stats = truncated_learner.batch_stats
    padded_learner.target_params = truncated_learner.target_params
    padded_learner.target_batch_stats = truncated_learner.target_batch_stats
    padded_learner.opt_state = truncated_learner.opt_state
    padded_learner._rng_key = truncated_learner._rng_key
    padded_mac.params = padded_learner.params["agent"]
    padded_mac.batch_stats = padded_learner.batch_stats

    padded_arrays = _batch_to_jax(batch, args, mac.device, args.episode_limit + 1)
    truncated_arrays = _batch_to_jax(truncated_batch, args, mac.device, valid_length)
    assert padded_arrays["obs"].shape[1] == args.episode_limit + 1
    assert truncated_arrays["obs"].shape[1] == valid_length
    assert int(np.asarray(padded_arrays["valid_length"])) == valid_length
    assert int(np.asarray(truncated_arrays["valid_length"])) == valid_length

    truncated_learner.train(truncated_batch, t_env=1, episode_num=0)
    padded_learner.train(batch, t_env=1, episode_num=0)

    for left_tree, right_tree in (
        (truncated_learner.params, padded_learner.params),
        (truncated_learner.batch_stats, padded_learner.batch_stats),
        (truncated_learner.target_params, padded_learner.target_params),
        (truncated_learner.target_batch_stats, padded_learner.target_batch_stats),
        (truncated_learner.opt_state, padded_learner.opt_state),
    ):
        for left, right in zip(
            jax.tree_util.tree_leaves(left_tree),
            jax.tree_util.tree_leaves(right_tree),
        ):
            np.testing.assert_allclose(
                np.asarray(left),
                np.asarray(right),
                rtol=1e-5,
                atol=1e-6,
            )
    assert truncated_logger.stats.keys() == padded_logger.stats.keys()
    for name in truncated_logger.stats:
        np.testing.assert_allclose(
            truncated_logger.stats[name][0],
            padded_logger.stats[name][0],
            rtol=1e-5,
            atol=1e-6,
        )


def test_one_maic_learner_update_matches_torch_with_deterministic_latents(
    monkeypatch,
):
    import src.learners.maic_jax_learner as jax_learner_module

    args = _args(device="cpu", agent="maic")
    th.manual_seed(23)
    scheme, batch = _scheme_and_batch(args)

    class Logger:
        def __init__(self):
            import logging

            self.stats = {}
            self.console_logger = logging.getLogger("test-maic-learner-parity")

        def log_stat(self, name, value, t):
            self.stats[name] = (float(value), t)

    torch_mac = MAICMAC(scheme, {"agents": args.n_agents}, args)
    torch_logger = Logger()
    torch_learner = MAICLearner(torch_mac, scheme, torch_logger, args)

    # Use latent means in both paths; the default budget still keeps all teammate messages.
    original_agent_step = jax_learner_module.maic_agent_step

    def deterministic_agent_step(*step_args, **step_kwargs):
        step_kwargs["test_mode"] = True
        return original_agent_step(*step_args, **step_kwargs)

    monkeypatch.setattr(jax_learner_module, "maic_agent_step", deterministic_agent_step)
    jax_mac = MAICJaxMAC(scheme, {"agents": args.n_agents}, args)
    jax_logger = Logger()
    jax_learner = MAICJaxLearner(jax_mac, scheme, jax_logger, args)

    def import_torch_state(mac, mixer):
        agent_params, agent_stats = torch_state_to_jax_variables(mac.agent.state_dict())
        mixer_params = torch_qmix_state_to_jax(mixer.state_dict(), args)
        return (
            {"agent": agent_params, "mixer": mixer_params},
            agent_stats,
        )

    params, batch_stats = import_torch_state(torch_mac, torch_learner.mixer)
    target_params, target_batch_stats = import_torch_state(
        torch_learner.target_mac, torch_learner.target_mixer
    )
    jax_learner.params = jax.device_put(params, jax_mac.device)
    jax_learner.batch_stats = jax.device_put(batch_stats, jax_mac.device)
    jax_learner.target_params = jax.device_put(target_params, jax_mac.device)
    jax_learner.target_batch_stats = jax.device_put(target_batch_stats, jax_mac.device)
    jax_learner.opt_state = jax.device_put(
        jax_learner._optimizer.init(jax_learner.params), jax_mac.device
    )
    jax_mac.params = jax_learner.params["agent"]
    jax_mac.batch_stats = jax_learner.batch_stats

    def force_test_mode(mac):
        original_forward = mac.forward

        def deterministic_forward(ep_batch, t, test_mode=False, **kwargs):
            del test_mode
            return original_forward(ep_batch, t, test_mode=True, **kwargs)

        mac.forward = deterministic_forward

    force_test_mode(torch_learner.mac)
    force_test_mode(torch_learner.target_mac)

    torch_learner.train(batch, t_env=3, episode_num=0)
    jax_learner.train(batch, t_env=3, episode_num=0)

    jax_agent_state = jax_variables_to_torch_state(
        jax_learner.params["agent"], jax_learner.batch_stats
    )
    for name, value in torch_mac.agent.state_dict().items():
        np.testing.assert_allclose(
            jax_agent_state[name],
            value.detach().cpu().numpy(),
            rtol=1e-3,
            atol=1e-5,
            err_msg=name,
        )

    jax_mixer_state = jax_qmix_state_to_torch(
        jax_learner.params["mixer"], hypernet_layers=args.hypernet_layers
    )
    for name, value in torch_learner.mixer.state_dict().items():
        np.testing.assert_allclose(
            jax_mixer_state[name],
            value.detach().cpu().numpy(),
            rtol=1e-3,
            atol=1e-5,
            err_msg=name,
        )

    jax_target_agent_state = jax_variables_to_torch_state(
        jax_learner.target_params["agent"], jax_learner.target_batch_stats
    )
    for name, value in torch_learner.target_mac.agent.state_dict().items():
        np.testing.assert_allclose(
            jax_target_agent_state[name],
            value.detach().cpu().numpy(),
            rtol=1e-3,
            atol=1e-5,
            err_msg=f"target {name}",
        )

    jax_target_mixer_state = jax_qmix_state_to_torch(
        jax_learner.target_params["mixer"], hypernet_layers=args.hypernet_layers
    )
    for name, value in torch_learner.target_mixer.state_dict().items():
        np.testing.assert_allclose(
            jax_target_mixer_state[name],
            value.detach().cpu().numpy(),
            rtol=1e-3,
            atol=1e-5,
            err_msg=f"target {name}",
        )

    assert set(torch_logger.stats) <= set(jax_logger.stats)
    for name in torch_logger.stats:
        np.testing.assert_allclose(
            torch_logger.stats[name][0],
            jax_logger.stats[name][0],
            rtol=1e-3,
            atol=1e-5,
            err_msg=name,
        )
