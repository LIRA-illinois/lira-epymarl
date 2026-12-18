# Team-navigation near-goal start curriculum

The optional curriculum mixes each task's normal initial-state distribution
with its task-specific `near_goal_init_state_dist`. It is training-only and
does not prescribe a route or change the reward: the high-level policy still
chooses between the upper and lower paths.

Enable it per experiment with:

```yaml
env_args.navigation_start_curriculum.enabled:
  values: [true]
env_args.navigation_start_curriculum.initial_near_goal_probability:
  values: [0.2]
env_args.navigation_start_curriculum.final_near_goal_probability:
  values: [0.05]
```

The near-goal probability anneals linearly from the initial to final value over
`t_max` environment steps. The team-navigation environment defaults to disabled.
Curriculum sampling is skipped during evaluation, so ordinary evaluation uses
the configured full-start distributions. Enabling the feature for a task
without a `near_goal_init_state_dist` raises an error rather than silently
falling back.

For high-level policies that select a transition online, the route-specific
near-goal spawn is applied after the high-level choice and before the first
low-level action. Fixed-task and non-hierarchical training use the same
task-level distribution at reset.

## Spawn examples

Orange squares are agents, yellow squares are goals, and the red region marks
the configured lower-route hazard. Normal panels use representative states
from each task's full-start distribution; curriculum panels use that task's
configured curriculum distribution. For `0 -> 3`, agents spawn at `x=6`
beside the goal column. The red one-cell strip is at the lower hallway entrance
(`x=4`), so these curriculum starts do not trigger it.

![Normal and near-goal starts for all five transitions](figures/team_navigation_curriculum_spawns.png)

The separate upper-goal variant moves the `0 -> 1` goals one cell left and
keeps its curriculum starts one cell before those goals:

`submodules/gym-multigrid/gym_multigrid/envs/maps/team_navigation/navigation_two_hallway_merge_3_agents_upper_goals_left_1.yaml`

Use that path as `env_args.navigation_config` to compare it with the original
`navigation_two_hallway_merge_3_agents.yaml`.

![Current and left-shifted upper-goal task starts](figures/team_navigation_upper_goals_left_1.png)
