"""Runtime contracts for a discrete-space MAIC robot demonstration.

The classes in this module deliberately do not depend on ROS2. A ROS2 node can
serialize these dataclasses into messages, while tests and simulations can use
them directly.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Final
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray

FloatVector: Final = NDArray[np.float32]
BoolVector: Final = NDArray[np.bool_]
ScorePolicy = Callable[["RobotObservation"], NDArray[np.float32]]
SubtaskSelector = Callable[[int, "SubtaskPlan"], "SubtaskPlan"]


def _validate_agent_id(agent_id: int, n_agents: int) -> None:
    if not 0 <= agent_id < n_agents:
        raise ValueError(f"agent_id must be in [0, {n_agents}); got {agent_id}.")


@dataclass(frozen=True, slots=True)
class PolicyContext:
    """Context shared by all agents for one high-level subtask."""

    subtask: tuple[int, int]
    message_budget: int
    version: int

    def validate(self, n_agents: int) -> None:
        if len(self.subtask) != 2:
            raise ValueError("subtask must be a (source_state, destination_state) pair.")
        if not 0 <= self.message_budget <= max(n_agents - 1, 0):
            raise ValueError(
                f"message_budget must be in [0, {max(n_agents - 1, 0)}]."
            )
        if self.version < 0:
            raise ValueError("context version must be non-negative.")


@dataclass(frozen=True, slots=True)
class RobotObservation:
    """Structured robot state before conversion to the trained policy vector."""

    episode_id: str
    step_id: int
    values: NDArray[np.float32]
    available_actions: BoolVector

    def validate(self, n_actions: int) -> None:
        if self.step_id < 0:
            raise ValueError("step_id must be non-negative.")
        values = np.asarray(self.values)
        available = np.asarray(self.available_actions)
        if values.ndim != 1:
            raise ValueError("observation values must be a one-dimensional vector.")
        if available.shape != (n_actions,):
            raise ValueError(
                f"available_actions must have shape ({n_actions},), got "
                f"{available.shape}."
            )
        if not available.any():
            raise ValueError("at least one action must be available.")


@dataclass(frozen=True, slots=True)
class MAICMessage:
    """One sender-to-recipient MAIC incentive vector."""

    episode_id: str
    step_id: int
    sender_id: int
    recipient_id: int
    message_id: str
    context_version: int
    payload: FloatVector

    def validate(self, n_agents: int, n_actions: int) -> None:
        _validate_agent_id(self.sender_id, n_agents)
        _validate_agent_id(self.recipient_id, n_agents)
        if self.sender_id == self.recipient_id:
            raise ValueError("MAIC messages cannot be addressed to the sender.")
        if self.step_id < 0 or self.context_version < 0:
            raise ValueError("step_id and context_version must be non-negative.")
        payload = np.asarray(self.payload)
        if payload.shape != (n_actions,):
            raise ValueError(
                f"payload must have shape ({n_actions},), got {payload.shape}."
            )
        if payload.dtype != np.float32:
            raise ValueError("payload must use float32 precision.")
        if not np.isfinite(payload).all():
            raise ValueError("payload must contain only finite values.")


@dataclass(frozen=True, slots=True)
class MAICAck:
    """Application-level acknowledgement for a MAIC message."""

    message_id: str
    receiver_id: int
    accepted: bool = True
    reason: str = ""


@dataclass(frozen=True, slots=True)
class ActionDecision:
    """Action and messages emitted for one synchronized policy step."""

    episode_id: str
    step_id: int
    action_id: int
    outgoing_messages: tuple[MAICMessage, ...]


@dataclass(frozen=True, slots=True)
class SubtaskPlan:
    """Planner output distributed to every robot at a subtask boundary."""

    subtask_id: str
    context: PolicyContext


class HeuristicMAICAgent:
    """Discrete heuristic policy with MAIC-compatible random incentives.

    The heuristic supplies local action scores. Incoming MAIC vectors are added
    to those scores before unavailable actions are masked. Outgoing vectors are
    random in this first-cut demo and preserve the learned MAIC wire shape.
    """

    def __init__(
        self,
        robot_id: int,
        n_agents: int = 3,
        n_actions: int = 5,
        *,
        score_policy: ScorePolicy | None = None,
        seed: int | None = None,
        max_message_retries: int = 3,
    ) -> None:
        _validate_agent_id(robot_id, n_agents)
        if n_agents < 1 or n_actions < 1:
            raise ValueError("n_agents and n_actions must be positive.")
        if max_message_retries < 0:
            raise ValueError("max_message_retries must be non-negative.")
        self.robot_id = robot_id
        self.n_agents = n_agents
        self.n_actions = n_actions
        self._score_policy = score_policy or self._default_score_policy
        self._rng = np.random.default_rng(seed)
        self._max_message_retries = max_message_retries
        self._context: PolicyContext | None = None
        self._episode_id: str | None = None
        self._last_step_id = -1
        self._received: dict[str, MAICMessage] = {}
        self._unacknowledged: dict[str, tuple[MAICMessage, int]] = {}

    def reset(self, episode_id: str, context: PolicyContext) -> None:
        context.validate(self.n_agents)
        self._episode_id = episode_id
        self._context = context
        self._last_step_id = -1
        self._received.clear()
        self._unacknowledged.clear()

    def update_context(self, context: PolicyContext) -> None:
        if self._episode_id is None:
            raise RuntimeError("reset must be called before update_context.")
        context.validate(self.n_agents)
        if self._context is not None and context.version <= self._context.version:
            raise ValueError("subtask context versions must increase monotonically.")
        self._context = context
        self._received.clear()

    def receive_message(self, message: MAICMessage) -> MAICAck:
        message.validate(self.n_agents, self.n_actions)
        if self._episode_id != message.episode_id:
            return MAICAck(message.message_id, self.robot_id, False, "wrong episode")
        if self._context is None or message.context_version != self._context.version:
            return MAICAck(
                message.message_id, self.robot_id, False, "stale context version"
            )
        if message.recipient_id != self.robot_id:
            return MAICAck(message.message_id, self.robot_id, False, "wrong recipient")
        self._received.setdefault(message.message_id, message)
        return MAICAck(message.message_id, self.robot_id)

    def acknowledge(self, message_id: str) -> None:
        if message_id not in self._unacknowledged:
            raise KeyError(f"unknown message_id: {message_id}")
        del self._unacknowledged[message_id]

    def messages_to_resend(self) -> tuple[MAICMessage, ...]:
        retryable = []
        for message, retries in self._unacknowledged.values():
            if retries < self._max_message_retries:
                retryable.append(message)
        return tuple(retryable)

    def resend(self, message_id: str) -> MAICMessage:
        """Return a message for retransmission and consume one retry."""
        try:
            message, retries = self._unacknowledged[message_id]
        except KeyError as error:
            raise KeyError(f"unknown message_id: {message_id}") from error
        if retries >= self._max_message_retries:
            raise TimeoutError(f"message delivery timed out: {message_id}")
        self._unacknowledged[message_id] = (message, retries + 1)
        return message

    def step(self, observation: RobotObservation) -> ActionDecision:
        if self._episode_id is None or self._context is None:
            raise RuntimeError("reset must be called before step.")
        observation.validate(self.n_actions)
        if observation.episode_id != self._episode_id:
            raise ValueError("observation belongs to a different episode.")
        if observation.step_id <= self._last_step_id:
            raise ValueError("observation step_id must increase monotonically.")

        scores = np.asarray(self._score_policy(observation), dtype=np.float32)
        if scores.shape != (self.n_actions,):
            raise ValueError(f"score policy must return shape ({self.n_actions},).")
        incoming = [
            message.payload
            for message in self._received.values()
            if message.step_id == observation.step_id
        ]
        if incoming:
            scores = scores + np.sum(incoming, axis=0, dtype=np.float32)
        scores = np.where(observation.available_actions, scores, -np.inf)
        action_id = int(np.argmax(scores))
        outgoing = self._generate_messages(observation.step_id)
        self._last_step_id = observation.step_id
        return ActionDecision(
            self._episode_id,
            observation.step_id,
            action_id,
            outgoing,
        )

    def _generate_messages(self, step_id: int) -> tuple[MAICMessage, ...]:
        assert self._episode_id is not None
        assert self._context is not None
        messages = []
        recipients: Iterable[int] = range(self.n_agents)
        for recipient_id in recipients:
            if recipient_id == self.robot_id:
                continue
            message = MAICMessage(
                episode_id=self._episode_id,
                step_id=step_id,
                sender_id=self.robot_id,
                recipient_id=recipient_id,
                message_id=str(uuid4()),
                context_version=self._context.version,
                payload=self._rng.standard_normal(self.n_actions).astype(np.float32),
            )
            messages.append(message)
            self._unacknowledged[message.message_id] = (message, 0)
        return tuple(messages)

    @staticmethod
    def _default_score_policy(observation: RobotObservation) -> NDArray[np.float32]:
        scores = np.zeros(observation.available_actions.shape, dtype=np.float32)
        scores[observation.available_actions] = 1.0
        return scores


class CentralSubtaskCoordinator:
    """Distributes planner decisions and advances context at boundaries."""

    def __init__(
        self,
        agents: Iterable[HeuristicMAICAgent],
        initial_plan: SubtaskPlan,
        next_plan: SubtaskSelector,
    ) -> None:
        self._agents = tuple(agents)
        if not self._agents:
            raise ValueError("at least one agent is required.")
        self._plan = initial_plan
        self._next_plan = next_plan
        self._plan.context.validate(self._agents[0].n_agents)
        for agent in self._agents:
            agent.reset("", self._plan.context)
        self._episode_id: str | None = None

    @property
    def plan(self) -> SubtaskPlan:
        return self._plan

    def start_episode(self, episode_id: str) -> None:
        self._episode_id = episode_id
        for agent in self._agents:
            agent.reset(episode_id, self._plan.context)

    def complete_subtask(self, completed_subtask_id: str) -> SubtaskPlan:
        if self._episode_id is None:
            raise RuntimeError("start_episode must be called first.")
        if completed_subtask_id != self._plan.subtask_id:
            raise ValueError("completed subtask does not match the active plan.")
        next_plan = self._next_plan(self._plan.context.version, self._plan)
        if next_plan.context.version <= self._plan.context.version:
            raise ValueError("planner must return a higher context version.")
        next_plan.context.validate(self._agents[0].n_agents)
        self._plan = next_plan
        for agent in self._agents:
            agent.update_context(next_plan.context)
        return next_plan
