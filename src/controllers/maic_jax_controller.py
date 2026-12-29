from __future__ import annotations

from collections.abc import Mapping
from math import prod
from numbers import Integral
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import torch as th

from src.components.action_selectors import REGISTRY as action_REGISTRY
from src.modules.agents.maic_jax import (
    init_maic_variables,
    jax_variables_to_torch_state,
    maic_agent_step,
    torch_state_to_jax_variables,
    validate_maic_jax_args,
)


class MAICJaxMAC:
    """Controller interface for the functional JAX MAIC agent."""

    def __init__(self, scheme, groups, args):
        self.args = args
        validate_maic_jax_args(args)
        self.n_agents = args.n_agents
        self._obs_last_action = args.obs_last_action
        self._obs_agent_id = args.obs_agent_id
        self.agent_output_type = args.agent_output_type
        self._input_shape = self._get_input_shape(scheme)

        available_devices = jax.devices()
        gpu_devices = [
            device for device in available_devices if device.platform == "gpu"
        ]
        if getattr(args, "use_cuda", True) and gpu_devices:
            self.device = gpu_devices[0]
        else:
            cpu_devices = [
                device for device in available_devices if device.platform == "cpu"
            ]
            if not cpu_devices:
                cpu_devices = jax.devices("cpu")
            if not cpu_devices:
                raise RuntimeError("The JAX MAIC backend requires a JAX CPU device.")
            self.device = cpu_devices[0]
        seed = int(getattr(args, "seed", 0))
        with jax.default_device(self.device):
            init_key, self._rng_key = jax.random.split(jax.random.PRNGKey(seed))
            self.params, self.batch_stats = init_maic_variables(
                init_key, self._input_shape, args
            )
        self._agent_step = jax.jit(
            lambda params, stats, inputs, hidden, key, budgets, *, test_mode, train_mode, default_msg_budget: (
                maic_agent_step(
                    params,
                    stats,
                    inputs,
                    hidden,
                    key,
                    args=args,
                    test_mode=test_mode,
                    train_mode=train_mode,
                    msg_budget_per_agent=budgets,
                    default_msg_budget=default_msg_budget,
                )
            ),
            static_argnames=("test_mode", "train_mode", "default_msg_budget"),
        )
        correlated = getattr(args, "correlated_exploration", False)
        correlated_probability = getattr(args, "correlated_exploration_prob", 0.5)
        self._select_jax_actions = jax.jit(
            lambda q_values, avail_actions, epsilon, key: _epsilon_greedy_actions(
                q_values,
                avail_actions,
                epsilon,
                key,
                correlated_exploration=correlated,
                correlated_exploration_prob=correlated_probability,
            )
        )
        self.hidden_states = None
        self._msg_budget_per_agent = self.n_agents - 1
        self.action_selector = action_REGISTRY[args.action_selector](args)

    @property
    def agent(self):
        return self

    @property
    def msg_budget_per_agent(self):
        return self._msg_budget_per_agent

    @msg_budget_per_agent.setter
    def msg_budget_per_agent(self, value: int):
        self._msg_budget_per_agent = int(value)

    def init_hidden(self, batch_size: int):
        with jax.default_device(self.device):
            self.hidden_states = jnp.zeros(
                (batch_size, self.n_agents, self.args.hidden_dim), dtype=jnp.float32
            )

    def _build_inputs(self, batch, t: int):
        bs = batch.batch_size
        obs = _to_jax(batch["obs"][:, t]).reshape(bs, self.n_agents, -1)
        last_action = None
        if self._obs_last_action:
            last_action = (
                jnp.zeros((bs, self.n_agents, self.args.n_actions), dtype=jnp.float32)
                if t == 0
                else _to_jax(batch["actions_onehot"][:, t - 1])
            )
        policy_context = None
        if getattr(self.args, "condition_on_msg_budget", False) or getattr(
            self.args, "condition_on_subtask", False
        ):
            policy_context = _to_jax(batch["policy_context"][:, t])
        return self._build_inputs_from_arrays(obs, last_action, policy_context)

    def _build_inputs_from_arrays(self, obs, last_action, policy_context):
        inputs = [jnp.asarray(obs).reshape(obs.shape[0], self.n_agents, -1)]

        if self._obs_last_action:
            if last_action is None:
                raise ValueError("MAIC requires previous actions for its policy input.")
            inputs.append(jnp.asarray(last_action, dtype=jnp.float32))

        if self._obs_agent_id:
            agent_ids = jnp.broadcast_to(
                jnp.eye(self.n_agents, dtype=jnp.float32),
                (obs.shape[0], self.n_agents, self.n_agents),
            )
            inputs.append(agent_ids)

        if getattr(self.args, "condition_on_msg_budget", False) or getattr(
            self.args, "condition_on_subtask", False
        ):
            if policy_context is None:
                raise ValueError("Context-conditioned MAIC requires policy_context.")
            context = jnp.asarray(policy_context, dtype=jnp.float32)
            context = jnp.broadcast_to(
                context[:, None, :],
                (obs.shape[0], self.n_agents, context.shape[-1]),
            )
            inputs.append(context)

        return jnp.asarray(jnp.concatenate(inputs, axis=-1), dtype=jnp.float32)

    def rollout_policy_step(
        self,
        params,
        batch_stats,
        inputs,
        hidden_states,
        rng_key,
        avail_actions,
        epsilon,
        policy_context,
        default_msg_budget: int,
        *,
        test_mode: bool,
    ):
        """Select actions without crossing the JAX device boundary."""
        rng_key, step_key = jax.random.split(rng_key)
        msg_budget = None
        if getattr(self.args, "condition_on_msg_budget", False):
            if policy_context is None:
                raise ValueError("Budget-conditioned MAIC requires policy_context.")
            context_budget = jnp.asarray(policy_context)[:, 0]
            msg_budget = jnp.rint(context_budget * max(self.n_agents - 1, 0)).astype(
                jnp.int32
            )

        agent_outputs, next_hidden, next_batch_stats, _ = self._agent_step(
            params,
            batch_stats,
            inputs,
            hidden_states,
            step_key,
            test_mode=test_mode,
            train_mode=False,
            budgets=msg_budget,
            default_msg_budget=default_msg_budget,
        )
        rng_key, action_key = jax.random.split(rng_key)
        actions = self._select_jax_actions(
            agent_outputs,
            jnp.asarray(avail_actions, dtype=jnp.bool_),
            epsilon,
            action_key,
        )
        return rng_key, next_hidden, next_batch_stats, actions

    def _get_contextual_msg_budgets(self, batch, t: int):
        context_budget = _to_jax(batch["policy_context"][:, t, 0])
        return jnp.rint(context_budget * max(self.n_agents - 1, 0)).astype(jnp.int32)

    def _forward_jax(self, ep_batch, t: int, *, test_mode=False, train_mode=False):
        if self.hidden_states is None:
            self.init_hidden(ep_batch.batch_size)

        with jax.default_device(self.device):
            self._rng_key, step_key = jax.random.split(self._rng_key)
            msg_budget = None
            if getattr(self.args, "condition_on_msg_budget", False):
                msg_budget = self._get_contextual_msg_budgets(ep_batch, t)

            agent_outs, self.hidden_states, self.batch_stats, losses = self._agent_step(
                self.params,
                self.batch_stats,
                self._build_inputs(ep_batch, t),
                self.hidden_states,
                step_key,
                test_mode=test_mode,
                train_mode=train_mode,
                budgets=msg_budget,
                default_msg_budget=self._msg_budget_per_agent,
            )
        return agent_outs, losses

    def forward(self, ep_batch, t: int, test_mode=False, **kwargs):
        agent_outs, losses = self._forward_jax(
            ep_batch,
            t,
            test_mode=test_mode,
            train_mode=kwargs.get("train_mode", False),
        )
        device = ep_batch["avail_actions"].device
        outputs = th.as_tensor(
            np.asarray(jax.device_get(agent_outs)).copy(),
            dtype=th.float32,
            device=device,
        )

        if self.agent_output_type == "pi_logits":
            avail_actions = ep_batch["avail_actions"][:, t]
            if getattr(self.args, "mask_before_softmax", True):
                outputs = outputs.masked_fill(avail_actions == 0, -1e10)
            outputs = th.softmax(outputs, dim=-1)
            if not test_mode:
                epsilon_action_num = outputs.size(-1)
                if getattr(self.args, "mask_before_softmax", True):
                    epsilon_action_num = avail_actions.sum(dim=-1, keepdim=True)
                outputs = (
                    1 - self.action_selector.epsilon
                ) * outputs + self.action_selector.epsilon / epsilon_action_num
                if getattr(self.args, "mask_before_softmax", True):
                    outputs = outputs.masked_fill(avail_actions == 0, 0.0)

        info = {
            "losses": {
                name: th.as_tensor(np.asarray(jax.device_get(value)))
                for name, value in losses.items()
            }
        }
        return outputs, info

    def select_actions(
        self, ep_batch, t_ep: int, t_env: int, bs=slice(None), test_mode=False
    ):
        avail_actions = ep_batch["avail_actions"][:, t_ep]
        agent_outputs, _ = self._forward_jax(
            ep_batch,
            t_ep,
            test_mode=test_mode,
            train_mode=False,
        )
        if self.args.action_selector == "epsilon_greedy":
            epsilon = self.action_selector.schedule.eval(t_env)
            self.action_selector.epsilon = epsilon
            if test_mode:
                epsilon = float(self.args.evaluation_epsilon)
            with jax.default_device(self.device):
                selected = self._select_jax_actions(
                    agent_outputs,
                    _to_jax(avail_actions).astype(jnp.bool_),
                    epsilon,
                    self._next_random_key(),
                )
            batch_indices = (
                jnp.asarray(bs, dtype=jnp.int32) if isinstance(bs, list) else bs
            )
            selected = selected[batch_indices]
            return th.as_tensor(
                np.asarray(jax.device_get(selected)).copy(),
                dtype=th.long,
                device=avail_actions.device,
            )

        device = avail_actions.device
        outputs = th.as_tensor(
            np.asarray(jax.device_get(agent_outputs)).copy(),
            dtype=th.float32,
            device=device,
        )
        return self.action_selector.select_action(
            outputs[bs],
            avail_actions[bs],
            t_env,
            test_mode=test_mode,
        )

    def _next_random_key(self):
        with jax.default_device(self.device):
            self._rng_key, key = jax.random.split(self._rng_key)
        return key

    def parameters(self):
        return jax.tree_util.tree_leaves(self.params)

    def load_state(self, other_mac):
        self.load_state_dict(other_mac.state_dict())

    def state_dict(self):
        state = jax_variables_to_torch_state(self.params, self.batch_stats)
        return {
            name: th.as_tensor(np.asarray(value).copy()).detach().cpu()
            for name, value in state.items()
        }

    def load_state_dict(self, state_dict: Mapping[str, object], strict: bool = True):
        del strict
        with jax.default_device(self.device):
            if "params" in state_dict and "batch_stats" in state_dict:
                params = jax.tree_util.tree_map(jnp.asarray, state_dict["params"])
                batch_stats = jax.tree_util.tree_map(
                    jnp.asarray, state_dict["batch_stats"]
                )
            else:
                params, batch_stats = torch_state_to_jax_variables(state_dict)
        self.params = params
        self.batch_stats = batch_stats

    def to(self, device):
        del device
        return self

    def cuda(self):
        return self

    def save_models(self, path):
        th.save(self.state_dict(), f"{path}/agent.th")

    def load_models(self, path: str | Mapping[str, object]):
        if isinstance(path, (str, Path)):
            state_dict = th.load(
                f"{path}/agent.th",
                map_location="cpu",
                weights_only=True,
            )
        else:
            state_dict = path
        self.load_state_dict(state_dict)

    def _get_input_shape(self, scheme):
        obs_shape = scheme["obs"]["vshape"]
        input_shape = (
            int(obs_shape) if isinstance(obs_shape, Integral) else prod(obs_shape)
        )
        if self._obs_last_action:
            input_shape += scheme["actions_onehot"]["vshape"][0]
        if self._obs_agent_id:
            input_shape += self.n_agents
        if getattr(self.args, "condition_on_msg_budget", False):
            input_shape += 1
        if getattr(self.args, "condition_on_subtask", False):
            input_shape += len(self.args.subtask_contexts)
        return input_shape


def _to_jax(value):
    if isinstance(value, th.Tensor):
        value = value.detach().cpu().numpy()
    return jnp.asarray(value)


def _epsilon_greedy_actions(
    q_values,
    avail_actions,
    epsilon: float,
    key,
    *,
    correlated_exploration: bool,
    correlated_exploration_prob: float,
):
    greedy = jnp.argmax(jnp.where(avail_actions, q_values, -jnp.inf), axis=-1)
    logits = jnp.where(avail_actions, 0.0, -jnp.inf)
    keys = jax.random.split(key, 5)
    independent_random = jax.random.uniform(keys[0], q_values.shape[:2]) < epsilon
    independent_actions = jax.random.categorical(keys[1], logits, axis=-1)

    if correlated_exploration:
        use_correlated = (
            jax.random.uniform(keys[2], (q_values.shape[0],))
            < correlated_exploration_prob
        )
        correlated_random = jax.random.uniform(keys[3], (q_values.shape[0],)) < epsilon
        shared_rank = jax.random.uniform(keys[4], (q_values.shape[0],))
        available_counts = jnp.sum(avail_actions, axis=-1)
        rank = jnp.floor(shared_rank[:, None] * available_counts).astype(jnp.int32)
        selected = (
            jnp.cumsum(avail_actions.astype(jnp.int32), axis=-1) > rank[..., None]
        )
        correlated_actions = jnp.argmax(selected, axis=-1)
        pick_random = jnp.where(
            use_correlated[:, None],
            correlated_random[:, None],
            independent_random,
        )
        random_actions = jnp.where(
            use_correlated[:, None],
            correlated_actions,
            independent_actions,
        )
    else:
        pick_random = independent_random
        random_actions = independent_actions

    return jnp.where(pick_random, random_actions, greedy)
