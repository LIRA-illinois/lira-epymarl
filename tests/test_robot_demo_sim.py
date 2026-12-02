from src.robot_demo.sim import RobotDemoSimulator


def test_simulator_steps_messages_and_advances_context():
    simulator = RobotDemoSimulator(subtask_steps=2, seed=3)
    simulator.reset("episode")

    first = simulator.step()
    second = simulator.step()

    assert first.step_id == 0
    assert len(first.decisions) == 3
    assert len(first.acknowledgements) == 6
    assert all(ack.accepted for ack in first.acknowledgements)
    assert not first.completed_subtask
    assert second.completed_subtask
    assert second.context_version == 1


def test_simulator_rejects_invalid_step_count():
    simulator = RobotDemoSimulator()
    simulator.reset("episode")

    try:
        list(simulator.run(-1))
    except ValueError as error:
        assert str(error) == "steps must be non-negative."
    else:
        raise AssertionError("negative step count should fail")
