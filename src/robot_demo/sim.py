"""Small time-stepped simulator for integrating the robot demo runtime.

This module intentionally models only timing and message flow. Replace
``RobotDemoSimulator._observation`` and ``_execute_action`` with ROS2 adapters
when integrating with the real simulator or hardware.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from dataclasses import dataclass
from uuid import uuid4

import numpy as np

from .maic_runtime import (
    ActionDecision,
    CentralSubtaskCoordinator,
    HeuristicMAICAgent,
    MAICAck,
    PolicyContext,
    RobotObservation,
    SubtaskPlan,
)


@dataclass(frozen=True, slots=True)
class SimulationStep:
    """Results emitted by one synchronized simulation tick."""

    step_id: int
    decisions: tuple[ActionDecision, ...]
    acknowledgements: tuple[MAICAck, ...]
    context_version: int
    completed_subtask: bool


class RobotDemoSimulator:
    """Time-step/message-flow harness with no physical agent state."""

    def __init__(
        self,
        *,
        n_agents: int = 3,
        n_actions: int = 5,
        subtask_steps: int = 3,
        seed: int | None = 0,
    ) -> None:
        if n_agents < 1 or n_actions < 1 or subtask_steps < 1:
            raise ValueError("n_agents, n_actions, and subtask_steps must be positive.")
        self.n_agents = n_agents
        self.n_actions = n_actions
        self.subtask_steps = subtask_steps
        self._seed = seed
        self._agents: tuple[HeuristicMAICAgent, ...] = ()
        self._coordinator: CentralSubtaskCoordinator | None = None
        self._episode_id: str | None = None
        self._step_id = -1

    @property
    def context_version(self) -> int:
        if self._coordinator is None:
            raise RuntimeError("reset must be called before reading context_version.")
        return self._coordinator.plan.context.version

    def reset(self, episode_id: str | None = None) -> None:
        """Start an episode and distribute its initial subtask."""
        self._episode_id = episode_id or str(uuid4())
        self._step_id = -1
        self._agents = tuple(
            HeuristicMAICAgent(
                robot_id=agent_id,
                n_agents=self.n_agents,
                n_actions=self.n_actions,
                seed=None if self._seed is None else self._seed + agent_id,
            )
            for agent_id in range(self.n_agents)
        )
        initial_plan = SubtaskPlan(
            subtask_id="subtask-0",
            context=PolicyContext(
                subtask=(0, 1),
                message_budget=max(self.n_agents - 1, 0),
                version=0,
            ),
        )
        self._coordinator = CentralSubtaskCoordinator(
            self._agents,
            initial_plan,
            self._next_plan,
        )
        self._coordinator.start_episode(self._episode_id)

    def step(self) -> SimulationStep:
        """Advance one tick, deliver MAIC messages, and ACK each delivery."""
        if self._coordinator is None or self._episode_id is None:
            raise RuntimeError("reset must be called before step.")
        self._step_id += 1
        decisions = []
        acknowledgements = []
        for agent in self._agents:
            decision = agent.step(self._observation(agent.robot_id))
            decisions.append(decision)
            self._execute_action(decision)
            for message in decision.outgoing_messages:
                receiver = self._agents[message.recipient_id]
                ack = receiver.receive_message(message)
                acknowledgements.append(ack)
                if ack.accepted:
                    agent.acknowledge(message.message_id)
        completed_subtask = (
            (self._step_id + 1) % self.subtask_steps == 0
        )
        if completed_subtask:
            self._coordinator.complete_subtask(
                self._coordinator.plan.subtask_id
            )
        return SimulationStep(
            step_id=self._step_id,
            decisions=tuple(decisions),
            acknowledgements=tuple(acknowledgements),
            context_version=self.context_version,
            completed_subtask=completed_subtask,
        )

    def run(self, steps: int) -> Iterable[SimulationStep]:
        """Yield ``steps`` ticks for a demo loop or integration test."""
        if steps < 0:
            raise ValueError("steps must be non-negative.")
        for _ in range(steps):
            yield self.step()

    def _observation(self, agent_id: int) -> RobotObservation:
        del agent_id  # The template deliberately does not model agent state.
        assert self._episode_id is not None
        return RobotObservation(
            episode_id=self._episode_id,
            step_id=self._step_id,
            values=np.zeros(3, dtype=np.float32),
            available_actions=np.ones(self.n_actions, dtype=np.bool_),
        )

    def _execute_action(self, decision: ActionDecision) -> None:
        """Integration hook for sending an action to ROS2 or a simulator."""
        del decision

    def _next_plan(self, version: int, previous: SubtaskPlan) -> SubtaskPlan:
        return SubtaskPlan(
            subtask_id=f"subtask-{version + 1}",
            context=PolicyContext(
                subtask=previous.context.subtask,
                message_budget=previous.context.message_budget,
                version=version + 1,
            ),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--subtask-steps", type=int, default=3)
    args = parser.parse_args()

    simulator = RobotDemoSimulator(subtask_steps=args.subtask_steps)
    simulator.reset("demo-episode")
    for tick in simulator.run(args.steps):
        actions = [decision.action_id for decision in tick.decisions]
        print(
            f"step={tick.step_id} context_version={tick.context_version} "
            f"actions={actions} acks={len(tick.acknowledgements)} "
            f"subtask_complete={tick.completed_subtask}"
        )


if __name__ == "__main__":
    main()
