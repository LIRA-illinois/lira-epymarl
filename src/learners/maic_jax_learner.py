from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import torch as th

from src.modules.agents.maic_jax import maic_agent_step
from src.modules.mixers.qmix_jax import (
    init_qmix_variables,
    jax_qmix_state_to_torch,
    qmix_forward,
    torch_qmix_state_to_jax,
    vdn_forward,
)


class MAICJaxLearner:
    """JAX/Optax learner matching the MAIC Q-learning update."""

    def __init__(self, mac, scheme, logger, args):
        self.mac = mac
        self.args = args
        self.logger = logger
        self.device = mac.device
        self.log_stats_t = -args.learner_log_interval - 1
        self.last_target_update_t_env = 0

        episode_limit = getattr(args, "episode_limit", None)
        if episode_limit is None:
            episode_limit = args.env_args.get("max_episode_steps", 1)
        self.max_sequence_length = int(episode_limit) + 1
        scan_unroll = int(getattr(args, "jax_learner_scan_unroll", 1))
        if scan_unroll < 1:
            raise ValueError("jax_learner_scan_unroll must be positive.")
        self.scan_unroll = min(scan_unroll, self.max_sequence_length)
        self.target_update_interval_steps = args.target_update_interval * episode_limit

        policy_context_shape = scheme.get("policy_context", {}).get("vshape")
        self.policy_context_dim = (
            0 if policy_context_shape is None else int(np.prod(policy_context_shape))
        )
        self.mixer_type = args.mixer
        self.mixer_params = None
        if self.mixer_type == "qmix":
            with jax.default_device(self.device):
                init_key, self._rng_key = jax.random.split(
                    jax.random.PRNGKey(int(getattr(args, "seed", 0)) + 1)
                )
                self.mixer_params = init_qmix_variables(
                    init_key, args, additional_state_dim=self.policy_context_dim
                )
        elif self.mixer_type in (None, "vdn"):
            with jax.default_device(self.device):
                self._rng_key = jax.random.PRNGKey(int(getattr(args, "seed", 0)) + 1)
        else:
            raise ValueError(f"Unknown mixer for JAX MAIC: {self.mixer_type}")

        self._rng_key = jax.device_put(self._rng_key, self.device)
        self.params = jax.device_put(
            {"agent": mac.params, "mixer": self.mixer_params or {}}, self.device
        )
        self.batch_stats = jax.device_put(mac.batch_stats, self.device)
        self.target_params = jax.tree_util.tree_map(lambda value: value, self.params)
        self.target_batch_stats = jax.tree_util.tree_map(
            lambda value: value, self.batch_stats
        )

        self._optimizer = optax.chain(
            optax.clip_by_global_norm(args.grad_norm_clip),
            optax.rmsprop(
                learning_rate=args.lr,
                decay=args.optim_alpha,
                eps=args.optim_eps,
                eps_in_sqrt=False,
            ),
        )
        self.opt_state = jax.device_put(self._optimizer.init(self.params), self.device)
        self.update_block_size = int(getattr(args, "jax_update_block_size", 1))
        if self.update_block_size < 1:
            raise ValueError("jax_update_block_size must be positive.")
        train_step = self._build_train_step()
        self._train_step = jax.jit(
            train_step,
            static_argnames=("default_msg_budget",),
        )
        self._train_steps = jax.jit(
            self._build_train_steps(train_step),
            static_argnames=("default_msg_budget",),
        )

    def _build_train_step(self):
        args = self.args
        n_agents = args.n_agents
        mixer_type = self.mixer_type
        policy_context_dim = self.policy_context_dim
        scan_unroll = self.scan_unroll

        def build_inputs(arrays):
            batch_size, sequence_length = arrays["obs"].shape[:2]
            obs = arrays["obs"].reshape(batch_size, sequence_length, n_agents, -1)
            input_parts = [obs]

            if args.obs_last_action:
                actions = arrays["actions_onehot"]
                previous_actions = jnp.concatenate(
                    (jnp.zeros_like(actions[:, :1]), actions[:, :-1]),
                    axis=1,
                )
                input_parts.append(previous_actions)
            if args.obs_agent_id:
                agent_ids = jnp.broadcast_to(
                    jnp.eye(n_agents, dtype=jnp.float32),
                    (batch_size, sequence_length, n_agents, n_agents),
                )
                input_parts.append(agent_ids)
            if getattr(args, "condition_on_msg_budget", False) or getattr(
                args, "condition_on_subtask", False
            ):
                context = arrays["policy_context"]
                input_parts.append(
                    jnp.broadcast_to(
                        context[:, :, None, :],
                        (batch_size, sequence_length, n_agents, context.shape[-1]),
                    )
                )
            return jnp.concatenate(input_parts, axis=-1)

        def unroll(
            agent_params,
            batch_stats,
            inputs,
            valid_length,
            key,
            *,
            train_mode,
            budgets,
            default_msg_budget,
        ):
            batch_size = inputs.shape[0]
            initial_hidden = jnp.zeros(
                (batch_size, n_agents, args.hidden_dim), dtype=jnp.float32
            )

            zero_losses = {}
            if train_mode and n_agents > 1:
                if getattr(args, "mi_loss_weight", 0.0) > 0:
                    zero_losses["mi_loss"] = jnp.asarray(0.0, dtype=inputs.dtype)
                if getattr(args, "entropy_loss_weight", 0.0) > 0:
                    zero_losses["entropy_loss"] = jnp.asarray(0.0, dtype=inputs.dtype)

            def body(carry, timestep_inputs):
                if budgets is None:
                    input_t, valid_t = timestep_inputs
                    budget_t = None
                else:
                    input_t, budget_t, valid_t = timestep_inputs

                def apply_step(current_carry):
                    hidden, stats, rng = current_carry
                    rng, step_key = jax.random.split(rng)
                    q_values, next_hidden, next_stats, losses = maic_agent_step(
                        agent_params,
                        stats,
                        input_t,
                        hidden,
                        step_key,
                        args=args,
                        train_mode=train_mode,
                        msg_budget_per_agent=budget_t,
                        default_msg_budget=default_msg_budget,
                    )
                    return (next_hidden, next_stats, rng), (q_values, losses)

                def skip_step(current_carry):
                    q_values = jnp.zeros(
                        (batch_size, n_agents, args.n_actions), dtype=inputs.dtype
                    )
                    return current_carry, (q_values, zero_losses)

                return jax.lax.cond(valid_t, apply_step, skip_step, carry)

            scan_inputs = jnp.swapaxes(inputs, 0, 1)
            valid_steps = jnp.arange(inputs.shape[1]) < valid_length
            if budgets is not None:
                scan_inputs = (
                    scan_inputs,
                    jnp.swapaxes(budgets, 0, 1),
                    valid_steps,
                )
            else:
                scan_inputs = (scan_inputs, valid_steps)
            (_, final_stats, next_key), (q_values, losses) = jax.lax.scan(
                body,
                (initial_hidden, batch_stats, key),
                scan_inputs,
                unroll=scan_unroll,
            )
            return (
                jnp.swapaxes(q_values, 0, 1),
                final_stats,
                next_key,
                losses,
            )

        def mix(agent_qs, states, mixer_params):
            if mixer_type == "qmix":
                return qmix_forward(
                    mixer_params,
                    agent_qs,
                    states,
                    n_agents=n_agents,
                    embed_dim=args.mixing_embed_dim,
                )
            if mixer_type == "vdn":
                return vdn_forward(agent_qs)
            return agent_qs

        def update(
            params,
            batch_stats,
            target_params,
            target_batch_stats,
            opt_state,
            arrays,
            key,
            update_target,
            *,
            default_msg_budget,
        ):
            inputs = build_inputs(arrays)
            budgets = None
            if getattr(args, "condition_on_msg_budget", False):
                budgets = jnp.rint(
                    arrays["policy_context"][..., 0] * max(n_agents - 1, 0)
                ).astype(jnp.int32)
            valid_length = arrays["valid_length"]

            target_key, online_key = jax.random.split(key)
            with jax.named_scope("target_recurrent_unroll"):
                target_q, next_target_stats, target_key, _ = unroll(
                    target_params["agent"],
                    target_batch_stats,
                    inputs,
                    valid_length,
                    target_key,
                    train_mode=False,
                    budgets=budgets,
                    default_msg_budget=default_msg_budget,
                )
            del target_key
            target_q = jax.lax.stop_gradient(target_q)
            rewards = arrays["reward"][:, :-1]
            actions = arrays["actions"][:, :-1].astype(jnp.int32)
            terminated = arrays["terminated"][:, :-1].astype(jnp.float32)
            avail_actions = arrays["avail_actions"].astype(jnp.bool_)
            sequence_mask = arrays["filled"][:, :-1].astype(jnp.float32)
            sequence_mask = jnp.concatenate(
                (
                    sequence_mask[:, :1],
                    sequence_mask[:, 1:] * (1.0 - terminated[:, :-1]),
                ),
                axis=1,
            )
            sequence_mask = (
                sequence_mask
                * (jnp.arange(sequence_mask.shape[1]) < valid_length - 1)[None, :, None]
            )

            states = arrays["state"].reshape(
                arrays["state"].shape[0], arrays["state"].shape[1], -1
            )
            if policy_context_dim:
                states = jnp.concatenate((states, arrays["policy_context"]), axis=-1)

            def loss_fn(current_params):
                with jax.named_scope("online_recurrent_unroll"):
                    online_q, next_batch_stats, _, aux_losses = unroll(
                        current_params["agent"],
                        batch_stats,
                        inputs,
                        valid_length,
                        online_key,
                        train_mode=True,
                        budgets=budgets,
                        default_msg_budget=default_msg_budget,
                    )
                chosen_q = jnp.take_along_axis(
                    online_q[:, :-1],
                    actions,
                    axis=-1,
                ).squeeze(-1)

                target_candidates = target_q[:, 1:]
                target_candidates = jnp.where(
                    avail_actions[:, 1:],
                    target_candidates,
                    -9999999.0,
                )
                if args.double_q:
                    live_candidates = jnp.where(
                        avail_actions[:, 1:],
                        online_q[:, 1:],
                        -9999999.0,
                    )
                    greedy_actions = jnp.argmax(live_candidates, axis=-1, keepdims=True)
                    target_max = jnp.take_along_axis(
                        target_candidates,
                        greedy_actions,
                        axis=-1,
                    ).squeeze(-1)
                else:
                    target_max = jnp.max(target_candidates, axis=-1)

                mixed_chosen = mix(
                    chosen_q,
                    states[:, :-1],
                    current_params["mixer"],
                )
                mixed_target = mix(
                    target_max,
                    states[:, 1:],
                    target_params["mixer"],
                )
                q_targets = rewards + args.gamma * (1.0 - terminated) * mixed_target
                td_error = mixed_chosen - q_targets
                mask = jnp.broadcast_to(sequence_mask, td_error.shape)
                masked_td_error = td_error * mask
                mask_elems = jnp.maximum(jnp.sum(mask), 1.0)
                q_loss = jnp.sum(jnp.square(masked_td_error)) / mask_elems

                aux_loss_dict = {
                    name: jnp.sum(values) / jnp.maximum(valid_length, 1)
                    for name, values in aux_losses.items()
                }
                total_loss = q_loss + sum(aux_loss_dict.values())
                logs = {
                    "q_loss": q_loss,
                    "td_error_abs": jnp.sum(jnp.abs(masked_td_error)) / mask_elems,
                    "q_taken_mean": jnp.sum(mixed_chosen * mask)
                    / (mask_elems * n_agents),
                    "target_mean": jnp.sum(q_targets * mask) / (mask_elems * n_agents),
                }
                return total_loss, (next_batch_stats, aux_loss_dict, logs)

            with jax.named_scope("loss_and_gradients"):
                (loss, (next_batch_stats, aux_losses, logs)), grads = (
                    jax.value_and_grad(loss_fn, has_aux=True)(params)
                )
            grad_norm = jnp.sqrt(
                sum(
                    jnp.sum(jnp.square(value))
                    for value in jax.tree_util.tree_leaves(grads)
                )
            )
            with jax.named_scope("optimizer"):
                updates, opt_state = self._optimizer.update(grads, opt_state, params)
                params = optax.apply_updates(params, updates)

            next_target_params = jax.tree_util.tree_map(
                lambda online, target: jnp.where(update_target, online, target),
                params,
                target_params,
            )
            next_target_stats = jax.tree_util.tree_map(
                lambda online, target: jnp.where(update_target, online, target),
                next_batch_stats,
                next_target_stats,
            )
            logs = logs | aux_losses
            logs["loss"] = loss
            logs["grad_norm"] = grad_norm
            return (
                params,
                next_batch_stats,
                next_target_params,
                next_target_stats,
                opt_state,
                logs,
            )

        return update

    def _build_train_steps(self, train_step):
        def update_block(
            params,
            batch_stats,
            target_params,
            target_batch_stats,
            opt_state,
            rng_key,
            arrays,
            update_targets,
            *,
            default_msg_budget,
        ):
            def body(carry, inputs):
                (
                    current_params,
                    current_batch_stats,
                    current_target_params,
                    current_target_batch_stats,
                    current_opt_state,
                    current_rng_key,
                ) = carry
                batch_arrays, update_target = inputs
                next_rng_key, step_key = jax.random.split(current_rng_key)
                (
                    next_params,
                    next_batch_stats,
                    next_target_params,
                    next_target_batch_stats,
                    next_opt_state,
                    logs,
                ) = train_step(
                    current_params,
                    current_batch_stats,
                    current_target_params,
                    current_target_batch_stats,
                    current_opt_state,
                    batch_arrays,
                    step_key,
                    update_target,
                    default_msg_budget=default_msg_budget,
                )
                next_carry = (
                    next_params,
                    next_batch_stats,
                    next_target_params,
                    next_target_batch_stats,
                    next_opt_state,
                    next_rng_key,
                )
                return next_carry, logs

            initial_carry = (
                params,
                batch_stats,
                target_params,
                target_batch_stats,
                opt_state,
                rng_key,
            )
            final_carry, logs = jax.lax.scan(
                body,
                initial_carry,
                (arrays, update_targets),
            )
            return (*final_carry, logs)

        return update_block

    def train(self, batch, t_env: int, episode_num: int):
        del episode_num
        prepare_for_logging = t_env - self.log_stats_t >= self.args.learner_log_interval
        update_target = (
            t_env - self.last_target_update_t_env
        ) >= self.target_update_interval_steps
        arrays = _batch_to_jax(batch, self.args, self.device, self.max_sequence_length)
        self._rng_key, step_key = jax.random.split(self._rng_key)
        (
            self.params,
            self.batch_stats,
            self.target_params,
            self.target_batch_stats,
            self.opt_state,
            logs,
        ) = self._train_step(
            self.params,
            self.batch_stats,
            self.target_params,
            self.target_batch_stats,
            self.opt_state,
            arrays,
            step_key,
            jax.device_put(jnp.asarray(update_target), self.device),
            default_msg_budget=self.mac.msg_budget_per_agent,
        )

        self.mac.params = self.params["agent"]
        self.mac.batch_stats = self.batch_stats
        if update_target:
            self.last_target_update_t_env = t_env
            if hasattr(self.logger, "console_logger"):
                self.logger.console_logger.info("Updated JAX target network")

        if prepare_for_logging:
            for name, value in logs.items():
                self.logger.log_stat(
                    name,
                    float(np.asarray(jax.device_get(value))),
                    t_env,
                )
            self.log_stats_t = t_env

    def train_many(self, batches, t_env: int):
        if not batches:
            raise ValueError("train_many requires at least one replay batch.")
        if len(batches) == 1:
            self.train(batches[0], t_env, episode_num=0)
            return

        arrays = _batches_to_jax(
            batches,
            self.args,
            self.device,
            self.max_sequence_length,
        )
        update_target_flags = []
        last_target_update_t_env = self.last_target_update_t_env
        for _ in batches:
            update_target = (
                t_env - last_target_update_t_env
            ) >= self.target_update_interval_steps
            update_target_flags.append(update_target)
            if update_target:
                last_target_update_t_env = t_env

        prepare_for_logging_flags = []
        log_stats_t = self.log_stats_t
        for _ in batches:
            prepare_for_logging = (
                t_env - log_stats_t
            ) >= self.args.learner_log_interval
            prepare_for_logging_flags.append(prepare_for_logging)
            if prepare_for_logging:
                log_stats_t = t_env

        (
            self.params,
            self.batch_stats,
            self.target_params,
            self.target_batch_stats,
            self.opt_state,
            self._rng_key,
            logs,
        ) = self._train_steps(
            self.params,
            self.batch_stats,
            self.target_params,
            self.target_batch_stats,
            self.opt_state,
            self._rng_key,
            arrays,
            jax.device_put(jnp.asarray(update_target_flags), self.device),
            default_msg_budget=self.mac.msg_budget_per_agent,
        )

        self.mac.params = self.params["agent"]
        self.mac.batch_stats = self.batch_stats
        if any(update_target_flags):
            self.last_target_update_t_env = last_target_update_t_env
            if hasattr(self.logger, "console_logger"):
                for update_target in update_target_flags:
                    if update_target:
                        self.logger.console_logger.info("Updated JAX target network")

        if any(prepare_for_logging_flags):
            host_logs = jax.device_get(logs)
            for update_idx, prepare_for_logging in enumerate(prepare_for_logging_flags):
                if not prepare_for_logging:
                    continue
                for name, values in host_logs.items():
                    self.logger.log_stat(
                        name,
                        float(np.asarray(values[update_idx])),
                        t_env,
                    )
                self.log_stats_t = t_env

    def cuda(self):
        return self

    def to(self, device):
        del device
        return self

    def save_models(self, path):
        checkpoint_dir = Path(path)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.mac.params = self.params["agent"]
        self.mac.batch_stats = self.batch_stats
        self.mac.save_models(str(checkpoint_dir))

        if self.mixer_type == "qmix":
            th.save(
                jax_qmix_state_to_torch(
                    self.params["mixer"],
                    hypernet_layers=getattr(self.args, "hypernet_layers", 1),
                ),
                checkpoint_dir / "mixer.th",
            )

        flat_state, _ = jax.tree_util.tree_flatten(self.opt_state)
        np.savez(
            checkpoint_dir / "optax_state.npz",
            *[np.asarray(jax.device_get(value)) for value in flat_state],
        )
        flat_target_state, _ = jax.tree_util.tree_flatten(
            (self.target_params, self.target_batch_stats)
        )
        np.savez(
            checkpoint_dir / "target_state.npz",
            *[np.asarray(jax.device_get(value)) for value in flat_target_state],
            last_target_update_t_env=np.asarray(self.last_target_update_t_env),
        )

    def load_models(self, path):
        checkpoint_dir = Path(path)
        self.mac.load_models(str(checkpoint_dir))
        self.params = {
            "agent": self.mac.params,
            "mixer": self.params["mixer"],
        }
        if self.mixer_type == "qmix":
            mixer_state = th.load(
                checkpoint_dir / "mixer.th",
                map_location="cpu",
                weights_only=True,
            )
            with jax.default_device(self.device):
                self.params["mixer"] = torch_qmix_state_to_jax(mixer_state, self.args)
        self.batch_stats = self.mac.batch_stats

        target_state_path = checkpoint_dir / "target_state.npz"
        if target_state_path.exists():
            target_template = (self.target_params, self.target_batch_stats)
            flat_template, target_treedef = jax.tree_util.tree_flatten(target_template)
            with jax.default_device(self.device):
                with np.load(target_state_path) as saved_state:
                    flat_target_state = [
                        jnp.asarray(saved_state[f"arr_{index}"])
                        for index in range(len(flat_template))
                    ]
                    self.target_params, self.target_batch_stats = (
                        jax.tree_util.tree_unflatten(
                            target_treedef,
                            flat_target_state,
                        )
                    )
                    if "last_target_update_t_env" in saved_state:
                        self.last_target_update_t_env = int(
                            saved_state["last_target_update_t_env"]
                        )
        else:
            self.target_params = jax.tree_util.tree_map(lambda value: value, self.params)
            self.target_batch_stats = jax.tree_util.tree_map(
                lambda value: value, self.batch_stats
            )

        optimizer_path = checkpoint_dir / "optax_state.npz"
        if optimizer_path.exists():
            flat_template, treedef = jax.tree_util.tree_flatten(self.opt_state)
            with np.load(optimizer_path) as saved_state:
                flat_state = [
                    jnp.asarray(saved_state[f"arr_{index}"])
                    for index in range(len(flat_template))
                ]
            self.opt_state = jax.tree_util.tree_unflatten(treedef, flat_state)


def _batch_to_numpy(batch, args, max_sequence_length=None):
    fields = {
        "obs": np.float32,
        "actions": np.int32,
        "actions_onehot": np.float32,
        "avail_actions": np.bool_,
        "reward": np.float32,
        "terminated": np.float32,
        "filled": np.float32,
        "state": np.float32,
    }

    def host_array(value, dtype):
        if isinstance(value, th.Tensor):
            value = value.detach().cpu().numpy()
        return np.asarray(value, dtype=dtype)

    arrays = {name: host_array(batch[name], dtype) for name, dtype in fields.items()}
    if getattr(args, "condition_on_msg_budget", False) or getattr(
        args, "condition_on_subtask", False
    ):
        arrays["policy_context"] = host_array(batch["policy_context"], np.float32)

    sequence_length = arrays["obs"].shape[1]
    if max_sequence_length is None:
        episode_limit = getattr(args, "episode_limit", None)
        if episode_limit is None:
            episode_limit = args.env_args.get("max_episode_steps", 1)
        max_sequence_length = int(episode_limit) + 1
    max_sequence_length = int(max_sequence_length)
    if sequence_length > max_sequence_length:
        raise ValueError(
            f"Batch sequence length {sequence_length} exceeds configured maximum "
            f"{max_sequence_length}."
        )

    valid_length = int(np.max(np.sum(arrays["filled"][..., 0], axis=1)))
    if valid_length < 1 or valid_length > sequence_length:
        raise ValueError(
            f"Invalid filled sequence length {valid_length} for batch length "
            f"{sequence_length}."
        )

    padding_length = max_sequence_length - sequence_length
    for name, value in arrays.items():
        if value.ndim < 2 or value.shape[1] != sequence_length:
            raise ValueError(
                f"Expected {name} to have sequence dimension {sequence_length}; "
                f"got shape {value.shape}."
            )
        if padding_length:
            padding = [(0, 0)] * value.ndim
            padding[1] = (0, padding_length)
            arrays[name] = np.pad(value, padding)
    arrays["valid_length"] = np.asarray(valid_length, dtype=np.int32)
    return arrays


def _batch_to_jax(batch, args, device, max_sequence_length=None):
    arrays = _batch_to_numpy(batch, args, max_sequence_length)
    return jax.device_put(arrays, device)


def _batches_to_jax(batches, args, device, max_sequence_length=None):
    if not batches:
        raise ValueError("At least one replay batch is required.")
    host_batches = [
        _batch_to_numpy(batch, args, max_sequence_length) for batch in batches
    ]
    field_names = host_batches[0].keys()
    if any(batch.keys() != field_names for batch in host_batches[1:]):
        raise ValueError("Replay batches must have matching fields.")
    arrays = {
        name: np.stack([batch[name] for batch in host_batches], axis=0)
        for name in field_names
    }
    return jax.device_put(arrays, device)
