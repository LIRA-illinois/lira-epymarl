import numpy as np

from src.robot_demo import (
    CentralSubtaskCoordinator,
    HeuristicMAICAgent,
    PolicyContext,
    RobotObservation,
    SubtaskPlan,
)


def _context(version=0, budget=2):
    return PolicyContext(subtask=(0, 1), message_budget=budget, version=version)


def _observation(step_id=0):
    return RobotObservation(
        episode_id="episode",
        step_id=step_id,
        values=np.zeros(3, dtype=np.float32),
        available_actions=np.ones(5, dtype=np.bool_),
    )


def test_random_incentive_messages_have_wire_shape_and_are_acknowledged():
    sender = HeuristicMAICAgent(robot_id=0, seed=7)
    receiver = HeuristicMAICAgent(robot_id=1, seed=8)
    sender.reset("episode", _context())
    receiver.reset("episode", _context())

    decision = sender.step(_observation())
    assert len(decision.outgoing_messages) == 2
    message = next(
        message
        for message in decision.outgoing_messages
        if message.recipient_id == receiver.robot_id
    )
    assert message.payload.dtype == np.float32
    assert message.payload.shape == (5,)

    assert receiver.receive_message(message).accepted
    assert receiver.receive_message(message).accepted
    sender.acknowledge(message.message_id)
    assert message not in sender.messages_to_resend()


def test_message_resend_has_a_bounded_retry_count():
    sender = HeuristicMAICAgent(robot_id=0, max_message_retries=1)
    sender.reset("episode", _context())
    message = sender.step(_observation()).outgoing_messages[0]

    assert sender.resend(message.message_id) == message
    with np.testing.assert_raises(TimeoutError):
        sender.resend(message.message_id)


def test_incoming_incentive_changes_heuristic_action():
    receiver = HeuristicMAICAgent(
        robot_id=1,
        score_policy=lambda _: np.zeros(5, dtype=np.float32),
    )
    receiver.reset("episode", _context())
    sender = HeuristicMAICAgent(robot_id=0, seed=2)
    sender.reset("episode", _context())
    message = sender.step(_observation()).outgoing_messages[0]
    receiver.receive_message(message)

    decision = receiver.step(_observation())
    assert decision.action_id == int(np.argmax(message.payload))


def test_subtask_coordinator_versions_context_for_all_agents():
    agents = [HeuristicMAICAgent(robot_id=i) for i in range(3)]
    initial = SubtaskPlan("first", _context())
    next_plan = SubtaskPlan("second", _context(version=1, budget=1))
    coordinator = CentralSubtaskCoordinator(
        agents, initial, lambda _, __: next_plan
    )
    coordinator.start_episode("episode")
    stale_message = agents[1].step(_observation()).outgoing_messages[0]

    assert coordinator.complete_subtask("first") == next_plan
    ack = agents[0].receive_message(stale_message)
    assert not ack.accepted
    assert ack.reason == "stale context version"
