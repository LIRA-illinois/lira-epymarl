from __future__ import annotations

from collections.abc import Mapping
from math import sqrt
from numbers import Real

import jax
import jax.numpy as jnp
import numpy as np


def validate_maic_jax_args(args) -> None:
    filter_type = getattr(args, "msg_filter_type", "hard_topk")
    if filter_type not in {"hard_topk", "soft_topk"}:
        raise ValueError(f"Unknown message filter type: {filter_type}")

    msg_drop_rate = getattr(args, "msg_drop_rate", None)
    team_drop_rate = getattr(args, "team_msg_drop_rate", None)
    if msg_drop_rate is not None and team_drop_rate is not None:
        raise ValueError("Pass either msg_drop_rate or team_msg_drop_rate, not both.")
    for name, rate in (
        ("msg_drop_rate", msg_drop_rate),
        ("team_msg_drop_rate", team_drop_rate),
    ):
        if rate is not None and (not isinstance(rate, Real) or not 0.0 <= rate <= 1.0):
            raise ValueError(f"{name} must be between 0.0 and 1.0.")

    if (
        filter_type == "soft_topk"
        and getattr(args, "soft_topk_base_temperature", 0.0) <= 0
    ):
        raise ValueError("soft_topk_base_temperature must be positive.")


def _linear_init(key, input_dim: int, output_dim: int) -> dict[str, jax.Array]:
    bound = 1.0 / sqrt(input_dim)
    kernel_key, bias_key = jax.random.split(key)
    return {
        "kernel": jax.random.uniform(
            kernel_key,
            (input_dim, output_dim),
            minval=-bound,
            maxval=bound,
        ),
        "bias": jax.random.uniform(
            bias_key,
            (output_dim,),
            minval=-bound,
            maxval=bound,
        ),
    }


def _batch_norm_init(width: int) -> tuple[dict[str, jax.Array], dict[str, jax.Array]]:
    return (
        {
            "scale": jnp.ones((width,), dtype=jnp.float32),
            "bias": jnp.zeros((width,), dtype=jnp.float32),
        },
        {
            "running_mean": jnp.zeros((width,), dtype=jnp.float32),
            "running_var": jnp.ones((width,), dtype=jnp.float32),
            "num_batches_tracked": jnp.asarray(0, dtype=jnp.int32),
        },
    )


def init_maic_variables(key, input_dim: int, args):
    """Initialize MAIC parameters and mutable BatchNorm state."""
    keys = iter(jax.random.split(key, 16))
    hidden_dim = args.hidden_dim
    nn_hidden_size = args.nn_hidden_size
    latent_dim = args.latent_dim
    n_agents = args.n_agents

    embed_bn_params, embed_bn_stats = _batch_norm_init(nn_hidden_size)
    variational_bn_params, variational_bn_stats = _batch_norm_init(nn_hidden_size)
    params = {
        "fc1": _linear_init(next(keys), input_dim, hidden_dim),
        "rnn": {
            "weight_ih": jax.random.uniform(
                next(keys),
                (3 * hidden_dim, hidden_dim),
                minval=-1.0 / sqrt(hidden_dim),
                maxval=1.0 / sqrt(hidden_dim),
            ),
            "weight_hh": jax.random.uniform(
                next(keys),
                (3 * hidden_dim, hidden_dim),
                minval=-1.0 / sqrt(hidden_dim),
                maxval=1.0 / sqrt(hidden_dim),
            ),
            "bias_ih": jax.random.uniform(
                next(keys),
                (3 * hidden_dim,),
                minval=-1.0 / sqrt(hidden_dim),
                maxval=1.0 / sqrt(hidden_dim),
            ),
            "bias_hh": jax.random.uniform(
                next(keys),
                (3 * hidden_dim,),
                minval=-1.0 / sqrt(hidden_dim),
                maxval=1.0 / sqrt(hidden_dim),
            ),
        },
        "fc2": _linear_init(next(keys), hidden_dim, args.n_actions),
        "embed_net": {
            "dense1": _linear_init(next(keys), hidden_dim, nn_hidden_size),
            "batch_norm": embed_bn_params,
            "dense2": _linear_init(
                next(keys), nn_hidden_size, n_agents * latent_dim * 2
            ),
        },
        "variational_dist_net": {
            "dense1": _linear_init(
                next(keys), hidden_dim + args.n_actions, nn_hidden_size
            ),
            "batch_norm": variational_bn_params,
            "dense2": _linear_init(next(keys), nn_hidden_size, latent_dim * 2),
        },
        "msg_net": {
            "dense1": _linear_init(next(keys), hidden_dim + latent_dim, nn_hidden_size),
            "dense2": _linear_init(next(keys), nn_hidden_size, args.n_actions),
        },
        "w_query": _linear_init(next(keys), hidden_dim, args.attention_dim),
        "w_key": _linear_init(next(keys), latent_dim, args.attention_dim),
    }
    batch_stats = {
        "embed_net": embed_bn_stats,
        "variational_dist_net": variational_bn_stats,
    }
    return params, batch_stats


def torch_state_to_jax_variables(state_dict: Mapping[str, object]):
    """Convert a MAICAgent state_dict into the functional JAX tree layout."""

    def array(value):
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        return jnp.asarray(value)

    def dense(prefix: str, *, transpose: bool = True):
        weight = array(state_dict[f"{prefix}.weight"])
        return {
            "kernel": weight.T if transpose else weight,
            "bias": array(state_dict[f"{prefix}.bias"]),
        }

    params = {
        "fc1": dense("fc1"),
        "rnn": {
            "weight_ih": array(state_dict["rnn.weight_ih"]),
            "weight_hh": array(state_dict["rnn.weight_hh"]),
            "bias_ih": array(state_dict["rnn.bias_ih"]),
            "bias_hh": array(state_dict["rnn.bias_hh"]),
        },
        "fc2": dense("fc2"),
        "embed_net": {
            "dense1": dense("embed_net.0"),
            "batch_norm": {
                "scale": array(state_dict["embed_net.1.weight"]),
                "bias": array(state_dict["embed_net.1.bias"]),
            },
            "dense2": dense("embed_net.3"),
        },
        "variational_dist_net": {
            "dense1": dense("variational_dist_net.0"),
            "batch_norm": {
                "scale": array(state_dict["variational_dist_net.1.weight"]),
                "bias": array(state_dict["variational_dist_net.1.bias"]),
            },
            "dense2": dense("variational_dist_net.3"),
        },
        "msg_net": {
            "dense1": dense("msg_net.0"),
            "dense2": dense("msg_net.2"),
        },
        "w_query": dense("w_query"),
        "w_key": dense("w_key"),
    }
    batch_stats = {
        "embed_net": {
            "running_mean": array(state_dict["embed_net.1.running_mean"]),
            "running_var": array(state_dict["embed_net.1.running_var"]),
            "num_batches_tracked": array(state_dict["embed_net.1.num_batches_tracked"]),
        },
        "variational_dist_net": {
            "running_mean": array(state_dict["variational_dist_net.1.running_mean"]),
            "running_var": array(state_dict["variational_dist_net.1.running_var"]),
            "num_batches_tracked": array(
                state_dict["variational_dist_net.1.num_batches_tracked"]
            ),
        },
    }
    return params, batch_stats


def jax_variables_to_torch_state(params, batch_stats):
    """Convert functional JAX variables to the MAICAgent state-dict layout."""

    def array(value):
        return np.asarray(jax.device_get(value))

    def dense(prefix: str, layer):
        return {
            f"{prefix}.weight": array(layer["kernel"].T),
            f"{prefix}.bias": array(layer["bias"]),
        }

    state = {}
    state.update(dense("fc1", params["fc1"]))
    state.update(dense("fc2", params["fc2"]))
    state.update(
        {
            "rnn.weight_ih": array(params["rnn"]["weight_ih"]),
            "rnn.weight_hh": array(params["rnn"]["weight_hh"]),
            "rnn.bias_ih": array(params["rnn"]["bias_ih"]),
            "rnn.bias_hh": array(params["rnn"]["bias_hh"]),
        }
    )
    for name in ("embed_net", "variational_dist_net"):
        network = params[name]
        stats = batch_stats[name]
        state.update(dense(f"{name}.0", network["dense1"]))
        state.update(dense(f"{name}.3", network["dense2"]))
        state.update(
            {
                f"{name}.1.weight": array(network["batch_norm"]["scale"]),
                f"{name}.1.bias": array(network["batch_norm"]["bias"]),
                f"{name}.1.running_mean": array(stats["running_mean"]),
                f"{name}.1.running_var": array(stats["running_var"]),
                f"{name}.1.num_batches_tracked": array(stats["num_batches_tracked"]),
            }
        )
    state.update(dense("msg_net.0", params["msg_net"]["dense1"]))
    state.update(dense("msg_net.2", params["msg_net"]["dense2"]))
    state.update(dense("w_query", params["w_query"]))
    state.update(dense("w_key", params["w_key"]))
    return state


def _linear(inputs, params):
    return inputs @ params["kernel"] + params["bias"]


def _batch_norm(inputs, params, stats):
    mean = jnp.mean(inputs, axis=0)
    variance = jnp.mean(jnp.square(inputs - mean), axis=0)
    sample_count = inputs.shape[0]
    unbiased_variance = variance * (sample_count / max(sample_count - 1, 1))
    updated_stats = {
        "running_mean": 0.9 * stats["running_mean"] + 0.1 * mean,
        "running_var": 0.9 * stats["running_var"] + 0.1 * unbiased_variance,
        "num_batches_tracked": stats["num_batches_tracked"] + 1,
    }
    normalized = (inputs - mean) * jax.lax.rsqrt(variance + 1e-5)
    return normalized * params["scale"] + params["bias"], updated_stats


def _gru_cell(inputs, hidden, params):
    input_gates = (inputs @ params["weight_ih"].T + params["bias_ih"]).reshape(
        inputs.shape[0], 3, -1
    )
    hidden_gates = (hidden @ params["weight_hh"].T + params["bias_hh"]).reshape(
        hidden.shape[0], 3, -1
    )
    reset_gate = jax.nn.sigmoid(input_gates[:, 0] + hidden_gates[:, 0])
    update_gate = jax.nn.sigmoid(input_gates[:, 1] + hidden_gates[:, 1])
    new_gate = jnp.tanh(input_gates[:, 2] + reset_gate * hidden_gates[:, 2])
    return (1.0 - update_gate) * new_gate + update_gate * hidden


def _drop_rate(args, message_budget, default_msg_budget: int):
    team_rate = getattr(args, "team_msg_drop_rate", None)
    if team_rate is None:
        return getattr(args, "msg_drop_rate", None)
    if message_budget is None:
        budget = max(default_msg_budget, 0)
        possible = args.n_agents * budget
        if possible == 0:
            return 0.0
        return 1.0 - (1.0 - team_rate) ** (1.0 / possible)

    budget = jnp.clip(message_budget, 0, args.n_agents - 1)
    possible = args.n_agents * budget
    rate = 1.0 - jnp.power(1.0 - team_rate, 1.0 / jnp.maximum(possible, 1))
    return jnp.where(possible > 0, rate, 0.0).reshape(-1, 1, 1, 1)


def _hard_filter(alpha, n_agents: int, budget, default_budget: int):
    if budget is None:
        if default_budget == 0:
            return jnp.zeros_like(alpha)
        top_indices = jax.lax.top_k(alpha[..., 0], default_budget)[1]
        mask = jnp.any(
            jax.nn.one_hot(top_indices, n_agents, dtype=jnp.bool_),
            axis=-2,
        )
        return jnp.where(mask[..., None], alpha, 0.0)

    per_agent_budget = jnp.rint(jnp.clip(budget, 0, n_agents - 1)).astype(jnp.int32)
    top_indices = jax.lax.top_k(alpha[..., 0], n_agents - 1)[1]
    ranks = jnp.arange(n_agents - 1)[None, None, :]
    allowed = ranks < per_agent_budget[:, None, None]
    top_mask = jax.nn.one_hot(top_indices, n_agents, dtype=jnp.bool_)
    mask = jnp.any(top_mask & allowed[..., None], axis=-2)
    return jnp.where(mask[..., None], alpha, 0.0)


def _soft_filter(alpha, n_agents: int, default_budget: int, args, compute_loss: bool):
    if default_budget <= 0:
        raise ValueError("soft_topk requires a positive message budget.")

    softness = 0.1
    temperature = args.soft_topk_base_temperature * default_budget
    x = jnp.moveaxis(alpha, 2, -1)
    mean = jnp.mean(x, axis=-1, keepdims=True)
    variance = jnp.mean(jnp.square(x - mean), axis=-1, keepdims=True)
    x = jax.nn.sigmoid((x - mean) / jnp.sqrt(variance + 1e-6))

    differences = x[..., :, None] - x[..., None, :]
    pairwise_absolute = differences * (
        2.0 * jax.nn.sigmoid(differences / softness) - 1.0
    )
    pairwise_sum = jnp.sum(pairwise_absolute, axis=-1)

    rank_indices = jnp.arange(
        n_agents,
        n_agents - default_budget,
        -1,
        dtype=x.dtype,
    )
    coefficients = n_agents + 1 - 2 * rank_indices
    z = -(
        coefficients.reshape((1, 1, 1, default_budget, 1)) * x[..., None, :]
        + pairwise_sum[..., None, :]
    )
    soft_indices = jax.nn.softmax(z / softness, axis=-1)
    soft_indices = jnp.moveaxis(soft_indices, -2, 2)
    soft_mask = jnp.sum(soft_indices, axis=2).reshape(alpha.shape)
    filtered_alpha = alpha * soft_mask

    if not compute_loss:
        filtered_alpha = filtered_alpha.at[
            :, jnp.arange(n_agents), jnp.arange(n_agents), 0
        ].set(-1e9)
    return jax.nn.softmax(filtered_alpha / temperature, axis=2)


def _attention(
    params,
    hidden,
    latent,
    batch_size: int,
    n_agents: int,
    attention_dim: int,
    *,
    compute_loss: bool,
    test_mode: bool,
    msg_budget,
    default_msg_budget: int,
    args,
):
    hidden_for_attention = jax.lax.stop_gradient(hidden) if compute_loss else hidden
    latent_for_attention = jax.lax.stop_gradient(latent) if compute_loss else latent
    scale = 1.0 if compute_loss else sqrt(attention_dim)
    query = _linear(hidden_for_attention, params["w_query"])[:, None, :]
    key = _linear(latent_for_attention, params["w_key"])
    key = key.reshape(batch_size * n_agents, n_agents, attention_dim).transpose(0, 2, 1)
    logits = jnp.matmul(query / scale, key).reshape(batch_size, n_agents, n_agents)
    if not compute_loss:
        logits = logits.at[:, jnp.arange(n_agents), jnp.arange(n_agents)].set(-1e9)
    alpha = jax.nn.softmax(logits, axis=-1)[..., None]

    if getattr(args, "condition_on_msg_budget", False) and msg_budget is not None:
        return _hard_filter(alpha, n_agents, msg_budget, n_agents - 1)
    if (
        getattr(args, "unique_policy_per_msg_budget", False)
        or getattr(args, "condition_on_msg_budget", False)
        or test_mode
    ):
        filter_type = getattr(args, "msg_filter_type", "hard_topk")
        if filter_type == "soft_topk":
            if getattr(args, "condition_on_msg_budget", False):
                raise ValueError(
                    "The JAX MAIC backend does not support soft_topk with "
                    "condition_on_msg_budget."
                )
            return _soft_filter(
                alpha,
                n_agents,
                default_msg_budget,
                args,
                compute_loss,
            )
        if filter_type != "hard_topk":
            raise NotImplementedError(
                f"Unknown MAIC message filter type: {filter_type}"
            )
        return _hard_filter(
            alpha,
            n_agents,
            None,
            default_msg_budget,
        )
    return alpha


def maic_agent_step(
    params,
    batch_stats,
    inputs,
    hidden_state,
    key,
    *,
    args,
    test_mode: bool = False,
    train_mode: bool = False,
    msg_budget_per_agent=None,
    default_msg_budget: int | None = None,
):
    """Functional MAIC forward step returning outputs and updated BN state."""
    batch_size = inputs.shape[0]
    n_agents = args.n_agents
    hidden_dim = args.hidden_dim
    default_msg_budget = (
        n_agents - 1 if default_msg_budget is None else default_msg_budget
    )
    flat_inputs = inputs.reshape(batch_size * n_agents, -1)
    flat_hidden = hidden_state.reshape(batch_size * n_agents, hidden_dim)

    x = jax.nn.relu(_linear(flat_inputs, params["fc1"]))
    next_hidden = _gru_cell(x, flat_hidden, params["rnn"])
    q_local = _linear(next_hidden, params["fc2"])
    next_batch_stats = batch_stats
    losses = {}

    if n_agents == 1:
        return (
            q_local.reshape(batch_size, n_agents, args.n_actions),
            next_hidden.reshape(batch_size, n_agents, hidden_dim),
            next_batch_stats,
            losses,
        )

    embed = params["embed_net"]
    embed_x = _linear(next_hidden, embed["dense1"])
    embed_x, embed_stats = _batch_norm(
        embed_x, embed["batch_norm"], batch_stats["embed_net"]
    )
    embed_x = jax.nn.leaky_relu(embed_x, negative_slope=0.01)
    latent_parameters = _linear(embed_x, embed["dense2"])

    latent_width = n_agents * args.latent_dim
    latent_parameters = latent_parameters.at[:, latent_width:].set(
        jnp.maximum(jnp.exp(latent_parameters[:, latent_width:]), args.var_floor)
    )
    latent_embed = latent_parameters.reshape(
        batch_size * n_agents, 2, n_agents, args.latent_dim
    )
    loc = latent_embed[:, 0]
    variance = latent_embed[:, 1]
    latent_key, dropout_key = jax.random.split(key)
    if test_mode:
        latent = loc
    else:
        latent = loc + jnp.sqrt(variance) * jax.random.normal(
            latent_key, loc.shape, dtype=loc.dtype
        )
    latent = latent.reshape(batch_size * n_agents * n_agents, args.latent_dim)

    hidden_by_agent = next_hidden.reshape(batch_size, n_agents, hidden_dim)
    repeated_hidden = jnp.tile(hidden_by_agent, (1, n_agents, 1)).reshape(
        batch_size * n_agents * n_agents, hidden_dim
    )
    msg_x = jnp.concatenate((repeated_hidden, latent), axis=-1)
    msg_x = jax.nn.leaky_relu(
        _linear(msg_x, params["msg_net"]["dense1"]),
        negative_slope=0.01,
    )
    messages = _linear(msg_x, params["msg_net"]["dense2"]).reshape(
        batch_size, n_agents, n_agents, args.n_actions
    )
    alpha = _attention(
        params,
        next_hidden,
        latent,
        batch_size,
        n_agents,
        args.attention_dim,
        compute_loss=False,
        test_mode=test_mode,
        msg_budget=msg_budget_per_agent,
        default_msg_budget=default_msg_budget,
        args=args,
    )
    gated_messages = alpha * messages
    drop_rate = _drop_rate(args, msg_budget_per_agent, default_msg_budget)
    if drop_rate is not None:
        sent = jnp.any(gated_messages != 0, axis=-1, keepdims=True)
        keep = jax.random.uniform(dropout_key, sent.shape) >= drop_rate
        gated_messages = gated_messages * (sent & keep).astype(gated_messages.dtype)
    q_out = q_local + jnp.sum(gated_messages, axis=1).reshape(
        batch_size * n_agents, args.n_actions
    )

    if train_mode:
        if getattr(args, "mi_loss_weight", 0.0) > 0:
            with jax.named_scope("mi_loss"):
                latent_mean = latent_embed[:, 0].reshape(
                    batch_size * n_agents * n_agents, args.latent_dim
                )
                latent_variance = latent_embed[:, 1].reshape(
                    batch_size * n_agents * n_agents, args.latent_dim
                )
                selected_actions = jnp.argmax(q_out, axis=-1)
                one_hot_actions = jax.nn.one_hot(
                    selected_actions, args.n_actions, dtype=q_out.dtype
                )
                one_hot_actions = jnp.repeat(
                    one_hot_actions.reshape(batch_size, 1, n_agents, args.n_actions),
                    n_agents,
                    axis=1,
                ).reshape(batch_size * n_agents * n_agents, args.n_actions)
                repeated_hidden = jnp.repeat(
                    hidden_by_agent[:, :, None, :], n_agents, axis=2
                ).reshape(batch_size * n_agents * n_agents, hidden_dim)
                variational_input = jnp.concatenate(
                    (repeated_hidden, one_hot_actions), axis=-1
                )
                variational = params["variational_dist_net"]
                variational_x = _linear(variational_input, variational["dense1"])
                variational_x, variational_stats = _batch_norm(
                    variational_x,
                    variational["batch_norm"],
                    batch_stats["variational_dist_net"],
                )
                variational_x = jax.nn.leaky_relu(variational_x, negative_slope=0.01)
                inferred = _linear(variational_x, variational["dense2"])
                inferred = inferred.at[:, args.latent_dim :].set(
                    jnp.maximum(jnp.exp(inferred[:, args.latent_dim :]), args.var_floor)
                )
                inferred_mean = inferred[:, : args.latent_dim]
                inferred_variance = inferred[:, args.latent_dim :]
                mi_loss = 0.5 * (
                    jnp.log(inferred_variance / latent_variance)
                    + (latent_variance + jnp.square(latent_mean - inferred_mean))
                    / inferred_variance
                    - 1.0
                )
                losses["mi_loss"] = (
                    jnp.mean(jnp.sum(mi_loss, axis=-1)) * args.mi_loss_weight
                )
            next_batch_stats = {
                "embed_net": embed_stats,
                "variational_dist_net": variational_stats,
            }
        else:
            next_batch_stats = {
                "embed_net": embed_stats,
                "variational_dist_net": batch_stats["variational_dist_net"],
            }
        if getattr(args, "entropy_loss_weight", 0.0) > 0:
            with jax.named_scope("entropy_loss"):
                entropy_alpha = _attention(
                    params,
                    next_hidden,
                    latent,
                    batch_size,
                    n_agents,
                    args.attention_dim,
                    compute_loss=True,
                    test_mode=False,
                    msg_budget=msg_budget_per_agent,
                    default_msg_budget=default_msg_budget,
                    args=args,
                )
                entropy_alpha = jnp.maximum(entropy_alpha, 1e-4)
                entropy = -jnp.sum(entropy_alpha * jnp.log2(entropy_alpha), axis=-1)
                losses["entropy_loss"] = jnp.mean(entropy) * args.entropy_loss_weight
    else:
        next_batch_stats = {
            "embed_net": embed_stats,
            "variational_dist_net": batch_stats["variational_dist_net"],
        }

    return (
        q_out.reshape(batch_size, n_agents, args.n_actions),
        next_hidden.reshape(batch_size, n_agents, hidden_dim),
        next_batch_stats,
        losses,
    )
