# Discrete robot demo execution

The first demo uses a heuristic action-score function and random MAIC-compatible
incentive vectors. The ROS2 layer serializes the Python contracts from
`src.robot_demo.maic_runtime`; it does not change policy semantics.

```mermaid
sequenceDiagram
    participant P as Central planner
    participant R1 as Robot 1 policy
    participant R2 as Robot 2 policy
    participant R3 as Robot 3 policy
    participant E as Robot/environment adapters

    P->>R1: subtask + message budget + context_version
    P->>R2: subtask + message budget + context_version
    P->>R3: subtask + message budget + context_version
    loop Each discrete timestep
        E->>R1: structured observation + available actions
        E->>R2: structured observation + available actions
        E->>R3: structured observation + available actions
        R1->>R2: float32[5] MAIC message + message_id
        R2-->>R1: ACK(message_id)
        R1->>R3: float32[5] MAIC message + message_id
        R3-->>R1: ACK(message_id)
        R2->>R1: float32[5] MAIC message + message_id
        R1-->>R2: ACK(message_id)
        R2->>R3: float32[5] MAIC message + message_id
        R3-->>R2: ACK(message_id)
        R3->>R1: float32[5] MAIC message + message_id
        R1-->>R3: ACK(message_id)
        R3->>R2: float32[5] MAIC message + message_id
        R2-->>R3: ACK(message_id)
        R1->>E: discrete action_id
        R2->>E: discrete action_id
        R3->>E: discrete action_id
        E-->>R1: execution ACK + next observation
        E-->>R2: execution ACK + next observation
        E-->>R3: execution ACK + next observation
    end
    E->>P: subtask completion
    P->>R1: next subtask + new context_version
    P->>R2: next subtask + new context_version
    P->>R3: next subtask + new context_version
```

## Wire-level invariants

- `episode_id`, `step_id`, and `context_version` are included in every MAIC
  message.
- A receiver ACKs a message ID and stores only the first copy. Duplicate
  retransmissions are safe.
- A stale context or wrong recipient is rejected explicitly.
- The sender resends the same message ID, not a newly generated payload.
- Exceeding the retry limit is a hard timeout; the operator or supervisor must
  stop the demo.
- The observation adapter must produce the exact flat vector used by the
  checkpoint, including any agent-ID and previous-action features.

## Minimal integration template

`src.robot_demo.sim` provides a transport-independent time-stepped harness:

```sh
python -m src.robot_demo.sim --steps 6 --subtask-steps 3
```

It creates zero-valued observations, runs the heuristic policies, routes each
MAIC message to its recipient, ACKs successful deliveries, and advances
`context_version` at each subtask boundary. It does not track robot state.
Replace `_observation` with the ROS2 observation adapter and `_execute_action`
with the simulator or hardware action call when integrating the real system.
