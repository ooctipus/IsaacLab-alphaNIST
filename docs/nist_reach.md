---
orphan: true
---

# Precise and NIST deployment reaching

Two opt-in tasks complement the existing vanilla Reach task:

| Task | Interface |
| --- | --- |
| `IsaacContrib-Reach-Franka-Precise` | General TCP-pose baseline: absolute nominal-offset joint targets, 44 observations, uncompensated gravity, hand-aligned TCP at local Z = 0.107 m. |
| `IsaacContrib-Reach-Franka-NIST` | NIST robot and grasp TCP, seven relative arm commands, 79 deployable observations, compensated gravity, fixed open gripper. |

Both define success as position-error norm below 2.5 mm, shortest rotation-error norm
below 1 degree, linear speed below 0.02 m/s and angular speed below 0.1 rad/s, continuously
for 0.2 seconds. The NIST task runs for 20 seconds and continues after success, allowing
terminal settling to be measured. The general baseline terminates on success.
Newton/MuJoCo Warp is the default. `physics=isaacsim_physx` selects Isaac Sim PhysX
and requires an environment with that backend installed.

## Task and control contract

The NIST policy runs at 25 Hz. Like AlphaNIST, its normalized requests are not clipped;
they are scaled by 0.02 rad for joints 1–6 and 0.2 rad for joint 7. The target is:

```text
q_target = clamp(q_measured + scale * request, soft_joint_limits)
```

Set `env.actions.arm_action.normalized_action_limit` to bound requests symmetrically before
scaling. The Beta actor presets stay within `[-1, 1]` by construction. Unclipped requests can
exceed real Franka joint speed and torque limits, so a robot-side wrapper must enforce them.

With the default `env.actions.arm_action.hold_target=true`, the target is resolved
once per policy step and held. With `false`, it is rebased at each 100 Hz outer
physics step. Newton uses eight internal solver substeps per outer step; these do not rebase it. The two modes have different
dynamics; neither defines an exact joint-velocity command. The NIST robot owns
gravity compensation. The teacher adds no separate gravity torque offset.

Default observation packing, newest sample first:

| Slice | Contents |
| --- | --- |
| `0:35` | Five samples of seven measured arm joint positions in radians |
| `35:70` | Five samples of seven normalized requests |
| `70:79` | Current root-frame goal XYZ and the first two **rows** of its rotation matrix |

Quaternions use `xyzw`. History repeats initial positions and clears actions on reset.
Actor inputs contain no TCP error, velocity feedback or teacher action. The optional
`presets=privileged_critic` adds training-only observations for the PPO critic.

## PPO baselines

```bash
uv run isaaclab train --task IsaacContrib-Reach-Franka-Precise \
    --rl_library rsl_rl --num_envs 1024 --logger tensorboard

uv run isaaclab train --task IsaacContrib-Reach-Franka-NIST \
    --rl_library rsl_rl --num_envs 1024 --logger tensorboard
```

The NIST default is an MLP with heteroscedastic Gaussian exploration. Actor presets
include `mlp_gaussian`, `mlp_hetero`, `mlp_beta` and `simba_beta`. These are ordinary
PPO baselines; the teacher-assisted training command below is a distinct learning
workflow. Historical results do not establish PPO-only convergence for this recipe.

## Teacher-assisted mean-policy training

```bash
uv run python scripts/reinforcement_learning/rsl_rl/nist_reach.py train \
    --output logs/nist_reach/fresh --num_envs 1024 --iterations 3000
```

A damped differential-IK teacher supplies labels at collected states. A first-order
PD approximation converts desired velocity into the selected held/rebased offset
units. Near-limit outward directions are blocked and final targets respect joint
limits. This is an approximate control model, not an inverse dynamics controller.

Fresh actors first calibrate observation statistics on 500 teacher-controlled steps.
Each invocation also uses these steps to prefill replay; continued actors keep their
saved statistics throughout this prefill. Statistics then stay frozen. A bounded replay buffer stores observations and teacher
labels. Training selects whole teacher or neural actions per environment and control
step, while updating the neural mean by regression on aggregated data. Guidance stays
at 100% through iteration 100 and falls linearly to zero at iteration 600. Later
rollouts execute only neural actions; labels can still come from the teacher.

Outputs include `metrics.jsonl`, resolved configuration snapshots, `recipe.json` and
periodic `model_*.pt` actor checkpoints. Checkpoints contain weights, normalization,
architecture and the control contract. They do not contain a trained critic or
calibrated uncertainty. The learning-rate schedule, replay and optimizer are fresh on
each invocation; exact interrupted-training resume is not implemented.

To start a new continuation from saved actor weights and frozen normalization:

```bash
uv run python scripts/reinforcement_learning/rsl_rl/nist_reach.py train \
    --checkpoint logs/nist_reach/fresh/model_3000.pt \
    --output logs/nist_reach/continued --num_envs 1024 --iterations 1000 \
    --learning_rate 3e-5 --final_learning_rate 3e-5 \
    env.actions.arm_action.hold_target=false
```

The saved portable settings are restored before explicit overrides. A continuation
keeps the actor architecture and restarts the guidance schedule. Use a new output
directory. Historical experimental checkpoints require explicit conversion using
their saved configuration; the new loader accepts this command's actor format.

## Evaluation and deployment export

Fixed-horizon single-goal evaluation measures both ever-success and terminal settling:

```bash
uv run python scripts/reinforcement_learning/rsl_rl/nist_reach.py evaluate \
    --checkpoint logs/nist_reach/fresh/model_3000.pt \
    --output logs/nist_reach/eval_1234.json --num_envs 128 --episodes 1024 --seed 1234
```

Repeat with seed 5678. For goal-switching evaluation, append `--goals_per_sequence 5`.
Each rollout then contains five consecutive goal deadlines without resetting the
robot or observation history between goals. The report includes each sampled goal,
per-goal success, terminal errors/speeds, error percentiles and all-goals sequence
success, plus the fraction of normalized requests with magnitude of at least 1 and joint-limit
clipping at the last target of each policy step. Sampling is reseeded independently of actor construction. Record the backend,
deadline and control contract when comparing results. Single-goal qualification does
not establish arbitrary goal-transition performance or real-robot performance.

```bash
uv run python scripts/reinforcement_learning/rsl_rl/nist_reach.py export \
    --checkpoint logs/nist_reach/fresh/model_3000.pt \
    --output logs/nist_reach/exported
```

Export needs no simulator. `actor.pt` and `actor.onnx` include normalization and the
unbounded deterministic action mean. `controller.json` records timing, joint order,
scales, limits, TCP conventions and file hashes. A robot-side wrapper must pack the
observation history/goal and implement the recorded relative-target rule, target
holding/rebasing and gravity-compensation ownership. No teacher runs at deployment.

Teacher checkpoints use an actor-only format. Use this evaluator/exporter for them;
the standard `isaaclab play` command accepts the separate native PPO checkpoints.
