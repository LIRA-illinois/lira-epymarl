from __future__ import annotations

from collections.abc import Mapping
from math import prod, sqrt
from numbers import Integral

import jax
import jax.numpy as jnp


def _linear_init(key, input_dim: int, output_dim: int):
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


def init_qmix_variables(key, args, additional_state_dim: int = 0):
    state_shape = args.state_shape
    state_dim = (
        int(state_shape) if isinstance(state_shape, Integral) else prod(state_shape)
    ) + additional_state_dim
    embed_dim = args.mixing_embed_dim
    hypernet_layers = getattr(args, "hypernet_layers", 1)
    if hypernet_layers not in (1, 2):
        raise ValueError("The JAX QMIX mixer supports one or two hypernet layers.")

    keys = iter(jax.random.split(key, 8))

    def hypernetwork(output_dim: int):
        if hypernet_layers == 1:
            return _linear_init(next(keys), state_dim, output_dim)
        return {
            "dense1": _linear_init(
                next(keys), state_dim, args.hypernet_embed
            ),
            "dense2": _linear_init(
                next(keys), args.hypernet_embed, output_dim
            ),
        }

    return {
        "hyper_w_1": hypernetwork(embed_dim * args.n_agents),
        "hyper_w_final": hypernetwork(embed_dim),
        "hyper_b_1": _linear_init(next(keys), state_dim, embed_dim),
        "value": {
            "dense1": _linear_init(next(keys), state_dim, embed_dim),
            "dense2": _linear_init(next(keys), embed_dim, 1),
        },
    }


def _linear(inputs, params):
    return inputs @ params["kernel"] + params["bias"]


def _hypernetwork(inputs, params):
    if "dense1" not in params:
        return _linear(inputs, params)
    return _linear(jax.nn.relu(_linear(inputs, params["dense1"])), params["dense2"])


def qmix_forward(params, agent_qs, states, *, n_agents: int, embed_dim: int):
    """Pure QMIX forward pass for arrays shaped ``(batch, time, ...)``."""
    batch_size = agent_qs.shape[0]
    states = states.reshape(-1, states.shape[-1])
    agent_qs = agent_qs.reshape(-1, n_agents, 1)
    w1 = jnp.abs(_hypernetwork(states, params["hyper_w_1"]))
    w1 = w1.reshape(-1, n_agents, embed_dim)
    b1 = _linear(states, params["hyper_b_1"]).reshape(-1, 1, embed_dim)
    hidden = jax.nn.elu(jnp.matmul(agent_qs.transpose(0, 2, 1), w1) + b1)

    w_final = jnp.abs(_hypernetwork(states, params["hyper_w_final"]))
    w_final = w_final.reshape(-1, embed_dim, 1)
    value_hidden = jax.nn.relu(_linear(states, params["value"]["dense1"]))
    value = _linear(value_hidden, params["value"]["dense2"]).reshape(-1, 1, 1)
    q_tot = jnp.matmul(hidden, w_final) + value
    return q_tot.reshape(batch_size, -1, 1)


def vdn_forward(agent_qs):
    return jnp.sum(agent_qs, axis=-1, keepdims=True)


def torch_qmix_state_to_jax(state_dict: Mapping[str, object], args):
    """Convert a PyTorch QMixer state dict to the JAX parameter layout."""

    def array(value):
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        return jnp.asarray(value)

    def dense(prefix: str):
        return {
            "kernel": array(state_dict[f"{prefix}.weight"]).T,
            "bias": array(state_dict[f"{prefix}.bias"]),
        }

    def hypernetwork(prefix: str):
        if getattr(args, "hypernet_layers", 1) == 1:
            return dense(prefix)
        return {
            "dense1": dense(f"{prefix}.0"),
            "dense2": dense(f"{prefix}.2"),
        }

    return {
        "hyper_w_1": hypernetwork("hyper_w_1"),
        "hyper_w_final": hypernetwork("hyper_w_final"),
        "hyper_b_1": dense("hyper_b_1"),
        "value": {
            "dense1": dense("V.0"),
            "dense2": dense("V.2"),
        },
    }


def jax_qmix_state_to_torch(params, *, hypernet_layers: int):
    """Convert a JAX QMIX parameter tree to PyTorch-compatible tensor names."""
    import numpy as np
    import torch as th

    def export_dense(output: dict, prefix: str, layer):
        output[f"{prefix}.weight"] = th.as_tensor(
            np.asarray(jax.device_get(layer["kernel"].T)).copy()
        )
        output[f"{prefix}.bias"] = th.as_tensor(
            np.asarray(jax.device_get(layer["bias"])).copy()
        )

    state = {}
    for name in ("hyper_w_1", "hyper_w_final"):
        hyper = params[name]
        if hypernet_layers == 1:
            export_dense(state, name, hyper)
        else:
            export_dense(state, f"{name}.0", hyper["dense1"])
            export_dense(state, f"{name}.2", hyper["dense2"])
    export_dense(state, "hyper_b_1", params["hyper_b_1"])
    export_dense(state, "V.0", params["value"]["dense1"])
    export_dense(state, "V.2", params["value"]["dense2"])
    return state
