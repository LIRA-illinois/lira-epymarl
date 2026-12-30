import copy
from collections import defaultdict
from math import prod
from numbers import Integral
from os.path import exists, join
from typing import Literal, cast

import pandas as pd
import torch as th
from torch.optim import RMSprop

from src.components.episode_buffer import EpisodeBatch
from src.modules.mixers.qmix import QMixer
from src.modules.mixers.vdn import VDNMixer


class MAICLearner:
    def __init__(self, mac, scheme, logger, args):
        self.args = args
        self.mac = mac
        self.logger = logger

        self.params = list(mac.parameters())
        policy_context_shape = scheme.get("policy_context", {}).get("vshape")
        self.policy_context_dim = (
            0
            if policy_context_shape is None
            else (
                int(policy_context_shape)
                if isinstance(policy_context_shape, Integral)
                else int(prod(policy_context_shape))
            )
        )

        self.last_target_update_t_env = 0
        episode_limit = getattr(args, "episode_limit", None)
        if episode_limit is None:
            episode_limit = args.env_args.get("max_episode_steps", 1)
        self.target_update_interval_steps = args.target_update_interval * episode_limit

        self.mixer = None
        if args.mixer is not None:
            if args.mixer == "vdn":
                self.mixer = VDNMixer()
            elif args.mixer == "qmix":
                self.mixer = QMixer(
                    args, additional_state_dim=self.policy_context_dim
                )
            else:
                raise ValueError("Mixer {} not recognised.".format(args.mixer))
            self.params += list(self.mixer.parameters())
            self.target_mixer = copy.deepcopy(self.mixer)

        self.optimiser = RMSprop(
            params=self.params, lr=args.lr, alpha=args.optim_alpha, eps=args.optim_eps
        )

        # a little wasteful to deepcopy (e.g. duplicates action selector), but should work for any MAC
        self.target_mac = copy.deepcopy(mac)

        self.log_stats_t = -self.args.learner_log_interval - 1

    def train(self, batch: EpisodeBatch, t_env: int, episode_num: int):
        # logging signal
        prepare_for_logging = (
            True
            if t_env - self.log_stats_t >= self.args.learner_log_interval
            else False
        )

        update_target_network = (
            t_env - self.last_target_update_t_env
        ) >= self.target_update_interval_steps

        # total loss for this training epoch
        loss = 0
        # all other logs for data from this training epoch
        logs: dict = {}

        mac_out, aux_losses, agent_logs = self._get_agent_batch_outputs(
            batch, prepare_for_logging
        )

        # standard q learning loss
        q_loss, q_loss_logs = self._compute_q_learning_loss(
            mac_out=mac_out,
            batch=batch,
            prepare_for_logging=prepare_for_logging,
        )
        loss += q_loss
        logs = logs | q_loss_logs

        # total auxiliary loss + reformat to loss dict for logging
        aux_loss, loss_dict = self._process_aux_losses(aux_losses, batch.max_seq_length)
        loss += aux_loss

        # take an optimization step
        self.optimiser.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = th.nn.utils.clip_grad_norm_(self.params, self.args.grad_norm_clip)
        self.optimiser.step()

        # update target network
        if update_target_network:
            self._update_target_network()
            self.last_target_update_t_env = t_env

        # logging
        if prepare_for_logging:
            logs["loss"] = loss
            logs["grad_norm"] = grad_norm

            # get the aux losses to log
            logs = logs | loss_dict

            # process other agent data for logging
            logs = logs | self._process_agent_logs(
                agent_logs,
                batch.max_seq_length,
            )

            self._log_data(logs, t_env)
            self.log_stats_t = t_env

    def _get_agent_batch_outputs(
        self, batch: EpisodeBatch, prepare_for_logging: bool = False
    ):
        aux_losses = []
        agent_logs: dict = defaultdict(list)

        # Calculate estimated Q-Values
        mac_out = []
        self.mac.init_hidden(batch.batch_size)

        for t in range(batch.max_seq_length):
            agent_outs, agent_info = self.mac.forward(
                batch,
                t=t,
                prepare_for_logging=prepare_for_logging,
                train_mode=True,
                mixer=self.target_mixer,
            )
            mac_out.append(agent_outs)

            # aux losses and agent logs
            aux_losses.append(agent_info["losses"])

            # unpack agent_logs
            if prepare_for_logging and agent_info.get("logs", False):
                for k, v in agent_info["logs"].items():
                    agent_logs[k].append(v)

        # Concat over time
        mac_out = th.stack(mac_out, dim=1)

        return mac_out, aux_losses, agent_logs

    def _get_mixer_states(self, batch: EpisodeBatch, time_slice: slice) -> th.Tensor:
        states = batch["state"][:, time_slice]
        if self.policy_context_dim == 0:
            return states

        states = states.reshape(*states.shape[:2], -1)
        policy_context = batch["policy_context"][:, time_slice]
        return th.cat((states, policy_context), dim=-1)

    def _compute_q_learning_loss(
        self,
        mac_out: th.Tensor,
        batch: EpisodeBatch,
        prepare_for_logging: bool = False,
    ):

        rewards = batch["reward"][:, :-1]
        actions = batch["actions"][:, :-1]
        terminated = batch["terminated"][:, :-1].float()
        mask = batch["filled"][:, :-1].float()
        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])
        avail_actions = cast(th.Tensor, batch["avail_actions"])

        # Pick the Q-Values for the actions taken by each agent
        chosen_action_qvals = th.gather(mac_out[:, :-1], dim=3, index=actions).squeeze(
            3
        )  # Remove the last dim

        # Calculate the Q-Values necessary for the target
        target_mac_out = []
        self.target_mac.init_hidden(batch.batch_size)
        with th.no_grad():
            for t in range(batch.max_seq_length):
                target_agent_outs, _ = self.target_mac.forward(batch, t=t)
                # We don't need the first timestep's Q-Value estimate for calculating targets
                if t > 0:
                    target_mac_out.append(target_agent_outs)

            target_mac_out = th.stack(target_mac_out, dim=1)  # Concat across time

            # Mask out unavailable actions
            target_mac_out[avail_actions[:, 1:] == 0] = -9999999

            # Max over target Q-Values
            if self.args.double_q:
                # Get actions that maximise live Q (for double q-learning)
                mac_out_detach = mac_out.detach().masked_fill(
                    avail_actions == 0, -9999999.0
                )
                cur_max_actions = mac_out_detach[:, 1:].max(dim=3, keepdim=True)[1]
                target_mac_max_qvals = th.gather(
                    target_mac_out, 3, cur_max_actions
                ).squeeze(3)
            else:
                target_mac_max_qvals = target_mac_out.max(dim=3)[0]

            if self.mixer is not None:
                target_mac_max_qvals = self.target_mixer(
                    target_mac_max_qvals, self._get_mixer_states(batch, slice(1, None))
                )

        # Mix
        if self.mixer is not None:
            chosen_action_qvals = self.mixer(
                chosen_action_qvals, self._get_mixer_states(batch, slice(None, -1))
            )

        # Calculate 1-step Q-Learning targets
        q_targets = rewards + self.args.gamma * (1 - terminated) * target_mac_max_qvals

        # Td-error
        td_error = chosen_action_qvals - q_targets

        # 0-out the targets that came from padded data
        mask = mask.expand_as(td_error)
        masked_td_error = td_error * mask

        # Normal L2 loss, take mean over actual data
        loss = (masked_td_error**2).sum() / mask.sum()

        # info to be logged
        logs = {}
        if prepare_for_logging:
            mask_elems = mask.sum().item()

            logs["td_error_abs"] = masked_td_error.abs().sum() / mask_elems
            logs["q_taken_mean"] = (chosen_action_qvals * mask).sum() / (
                mask_elems * self.args.n_agents
            )
            logs["target_mean"] = (q_targets * mask).sum() / (
                mask_elems * self.args.n_agents
            )

        return loss, logs

    def _process_aux_losses(
        self, losses: list[dict], max_seq_length: int
    ) -> tuple[float, dict]:
        total_loss = 0
        loss_dict = {}
        for item in losses:
            for k, v in item.items():
                loss_dict[k] = loss_dict.get(k, 0) + v
                total_loss += v

        # take mean over max episode length
        if len(loss_dict) > 0:
            for k in loss_dict.keys():
                loss_dict[k] /= max_seq_length
        total_loss /= max_seq_length

        return total_loss, loss_dict

    def _process_agent_logs(
        self,
        agent_logs: dict,
        max_seq_length: int,
    ) -> dict:
        # take mean over max episode length
        for k, v in agent_logs.items():
            if isinstance(v, list):
                log_data = th.concat(v)

                # average over time
                log_data = th.mean(log_data, axis=0)
                agent_logs[k] = log_data

            else:
                agent_logs[k] /= max_seq_length

        return agent_logs

    def _log_data(self, data: dict, t):
        for k, v in data.items():
            # v is a vector, log as a wandb table
            if (
                hasattr(v, "shape")
                and len(v.shape) > 1
                and v.shape[0] == self.args.n_agents
            ):
                # add a t_env column
                columns = [f"agent_{i}" for i in range(self.args.n_agents)] + [
                    self.logger.step_metric
                ]
                row_data = v.tolist() + [[t]]
                row = {column: entry for column, entry in zip(columns, row_data)}
                df_data = pd.DataFrame(data=row)
                self.logger.log_table(key=k, value=df_data, t=t)

            else:
                self.logger.log_stat(k, v.item(), t)

    def _update_target_network(self):
        self.target_mac.load_state(self.mac)
        if self.mixer is not None:
            self.target_mixer.load_state_dict(self.mixer.state_dict())
        self.logger.console_logger.info("Updated target network")

    def to(self, device: int | Literal["cuda"]):
        self.mac.to(device)
        self.target_mac.to(device)
        if self.mixer is not None:
            self.mixer.to(device)
            self.target_mixer.to(device)

    def cuda(self):
        self.mac.cuda()
        self.target_mac.cuda()
        if self.mixer is not None:
            self.mixer.cuda()
            self.target_mixer.cuda()

    def save_models(self, path):
        self.mac.save_models(path)
        th.save(
            self.target_mac.agent.state_dict(),
            join(path, "target_agent.th"),
        )
        if self.mixer is not None:
            th.save(self.mixer.state_dict(), join(path, "mixer.th"))
            th.save(self.target_mixer.state_dict(), join(path, "target_mixer.th"))
        th.save(self.optimiser.state_dict(), join(path, "opt.th"))
        th.save(
            {"last_target_update_t_env": self.last_target_update_t_env},
            join(path, "learner_state.th"),
        )

    def load_models(self, path):
        self.mac.load_models(path)
        target_agent_path = join(path, "target_agent.th")
        if exists(target_agent_path):
            self.target_mac.agent.load_state_dict(
                th.load(
                    target_agent_path,
                    map_location=lambda storage, loc: storage,
                    weights_only=True,
                )
            )
        else:
            self.target_mac.load_models(path)
        if self.mixer is not None:
            self.mixer.load_state_dict(
                th.load(
                    join(path, "mixer.th"),
                    map_location=lambda storage, loc: storage,
                    weights_only=True,
                )
            )
            target_mixer_path = join(path, "target_mixer.th")
            if exists(target_mixer_path):
                self.target_mixer.load_state_dict(
                    th.load(
                        target_mixer_path,
                        map_location=lambda storage, loc: storage,
                        weights_only=True,
                    )
                )
            else:
                self.target_mixer.load_state_dict(self.mixer.state_dict())
        self.optimiser.load_state_dict(
            th.load(
                join(path, "opt.th"),
                map_location=lambda storage, loc: storage,
                weights_only=True,
            )
        )
        learner_state_path = join(path, "learner_state.th")
        if exists(learner_state_path):
            learner_state = th.load(
                learner_state_path,
                map_location="cpu",
                weights_only=True,
            )
            self.last_target_update_t_env = int(
                learner_state["last_target_update_t_env"]
            )
