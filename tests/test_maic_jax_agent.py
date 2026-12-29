from types import SimpleNamespace

import numpy as np
import pytest
import torch as th

jax = pytest.importorskip("jax")
jnp = jax.numpy

from src.modules.agents.maic_agent import MAICAgent
from src.modules.agents.maic_jax import (
    maic_agent_step,
    torch_state_to_jax_variables,
)


def _args(**kwargs):
    values = {
        "n_agents": 3,
        "latent_dim": 2,
        "n_actions": 4,
        "device": "cpu",
        "hidden_dim": 8,
        "nn_hidden_size": 8,
        "attention_dim": 4,
        "var_floor": 0.002,
        "mi_loss_weight": 0.001,
        "entropy_loss_weight": 0.01,
        "condition_on_msg_budget": False,
        "unique_policy_per_msg_budget": False,
        "msg_filter_type": "hard_topk",
        "msg_drop_rate": None,
        "team_msg_drop_rate": None,
        "soft_topk_base_temperature": 0.025,
    }
    return SimpleNamespace(**(values | kwargs))


def test_jax_maic_inference_matches_torch_reference():
    th.manual_seed(7)
    args = _args()
    torch_agent = MAICAgent(input_shape=5, args=args)
    params, batch_stats = torch_state_to_jax_variables(torch_agent.state_dict())
    inputs = th.randn(2, 3, 5)
    hidden = th.randn(2, 3, 8)

    torch_q, torch_hidden, _ = torch_agent(
        inputs.reshape(6, 5),
        hidden,
        bs=2,
        test_mode=True,
    )
    jax_q, jax_hidden, jax_batch_stats, _ = maic_agent_step(
        params,
        batch_stats,
        jnp.asarray(inputs.numpy()),
        jnp.asarray(hidden.numpy()),
        jax.random.PRNGKey(0),
        args=args,
        test_mode=True,
        default_msg_budget=2,
    )

    np.testing.assert_allclose(
        np.asarray(jax_q),
        torch_q.detach().numpy().reshape(2, 3, 4),
        rtol=1e-5,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(jax_hidden),
        torch_hidden.detach().numpy().reshape(2, 3, 8),
        rtol=1e-5,
        atol=1e-6,
    )
    torch_state = torch_agent.state_dict()
    np.testing.assert_allclose(
        np.asarray(jax_batch_stats["embed_net"]["running_mean"]),
        torch_state["embed_net.1.running_mean"].numpy(),
        rtol=1e-5,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(jax_batch_stats["embed_net"]["running_var"]),
        torch_state["embed_net.1.running_var"].numpy(),
        rtol=1e-5,
        atol=1e-6,
    )


def test_jax_maic_training_losses_and_batch_stats_match_torch():
    th.manual_seed(13)
    args = _args()
    torch_agent = MAICAgent(input_shape=5, args=args)
    params, batch_stats = torch_state_to_jax_variables(torch_agent.state_dict())
    inputs = th.randn(2, 3, 5)
    hidden = th.randn(2, 3, 8)

    torch_q, _, torch_info = torch_agent(
        inputs.reshape(6, 5),
        hidden,
        bs=2,
        test_mode=True,
        train_mode=True,
    )
    jax_q, _, jax_batch_stats, jax_losses = maic_agent_step(
        params,
        batch_stats,
        jnp.asarray(inputs.numpy()),
        jnp.asarray(hidden.numpy()),
        jax.random.PRNGKey(5),
        args=args,
        test_mode=True,
        train_mode=True,
        default_msg_budget=2,
    )

    np.testing.assert_allclose(
        np.asarray(jax_q),
        torch_q.detach().numpy().reshape(2, 3, 4),
        rtol=1e-5,
        atol=1e-6,
    )
    for name in ("mi_loss", "entropy_loss"):
        np.testing.assert_allclose(
            np.asarray(jax_losses[name]),
            torch_info["losses"][name].detach().numpy(),
            rtol=1e-5,
            atol=1e-6,
        )
    torch_state = torch_agent.state_dict()
    for module_name in ("embed_net", "variational_dist_net"):
        np.testing.assert_allclose(
            np.asarray(jax_batch_stats[module_name]["running_mean"]),
            torch_state[f"{module_name}.1.running_mean"].numpy(),
            rtol=1e-5,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            np.asarray(jax_batch_stats[module_name]["running_var"]),
            torch_state[f"{module_name}.1.running_var"].numpy(),
            rtol=1e-5,
            atol=1e-6,
        )


def test_jax_maic_training_losses_and_gradients_are_finite():
    args = _args(msg_filter_type="soft_topk", unique_policy_per_msg_budget=True)
    params, batch_stats = torch_state_to_jax_variables(
        MAICAgent(input_shape=5, args=args).state_dict()
    )
    inputs = jax.random.normal(jax.random.PRNGKey(1), (2, 3, 5))
    hidden = jnp.zeros((2, 3, 8), dtype=jnp.float32)

    def objective(agent_params):
        q_values, _, _, losses = maic_agent_step(
            agent_params,
            batch_stats,
            inputs,
            hidden,
            jax.random.PRNGKey(2),
            args=args,
            train_mode=True,
            default_msg_budget=2,
        )
        return jnp.square(q_values).mean() + sum(losses.values())

    gradients = jax.grad(objective)(params)
    assert jnp.isfinite(objective(params))
    assert all(
        bool(jnp.all(jnp.isfinite(leaf)))
        for leaf in jax.tree_util.tree_leaves(gradients)
    )


def test_jax_maic_soft_topk_matches_torch_reference():
    th.manual_seed(11)
    args = _args(msg_filter_type="soft_topk", unique_policy_per_msg_budget=True)
    torch_agent = MAICAgent(input_shape=5, args=args)
    torch_agent.msg_budget_per_agent = 2
    inputs = th.randn(2, 3, 5)
    hidden = th.randn(2, 3, 8)

    torch_q, _, _ = torch_agent(
        inputs.reshape(6, 5),
        hidden,
        bs=2,
        test_mode=True,
    )
    params, batch_stats = torch_state_to_jax_variables(torch_agent.state_dict())
    jax_q, _, _, _ = maic_agent_step(
        params,
        batch_stats,
        jnp.asarray(inputs.numpy()),
        jnp.asarray(hidden.numpy()),
        jax.random.PRNGKey(3),
        args=args,
        test_mode=True,
        default_msg_budget=2,
    )

    np.testing.assert_allclose(
        np.asarray(jax_q),
        torch_q.detach().numpy().reshape(2, 3, 4),
        rtol=2e-5,
        atol=2e-6,
    )
