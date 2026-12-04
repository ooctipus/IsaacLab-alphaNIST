---
orphan: true
---

# Two-wrist AlphaNIST depth PPO

Train a visual actor from scratch with the full Factory variant task. The `alphanist`
extra supplies the existing shared camera-configuration dependencies:

```bash
uv run --extra alphanist isaaclab train --task IsaacContrib-Factory-Variant-Depth-Franka \
    --rl_library rsl_rl --num_envs 16 --max_iterations 1000 --logger tensorboard
```

The actor receives joint-position/action history and two calibrated 128×128 wrist-depth
images. Each image has one channel: depth divided by 2 meters, with non-finite values
and depths outside 0.05–2 meters replaced by zero. No validity-mask channel is appended.
Each view has its own spatial-softmax CNN. The critic receives privileged state and
geometry; the actor does not.

This opt-in task preserves vanilla Factory variant resets, control, rewards and success.
Newton/MuJoCo Warp with the Newton Warp camera renderer is the default configuration.
The 16-environment default is a starting point for checking camera memory use, not a
training-capacity recommendation. Larger runs should be sized after a smoke run.

Controller-aware experiment settings are separate additions.
The direct actor supports playback from its checkpoint. SimBa export currently supports
one encoded observation group, so playback reports that export is unavailable and continues.
The shared-decoder actor below provides standalone two-view export.


## Shared-decoder state and visual models

`SharedDecoderActorCfg` and `SharedDecoderCriticCfg` live in
`isaaclab_tasks.contrib.nist.config.agents.rsl_rl_visual_cfg`.

The intended observation sets are:

| Set | Groups |
| --- | --- |
| `actor` | `proprio`, `wrist_depth_1`, `wrist_depth_2` |
| `state_actor` | `policy`, `perception` |
| `critic` | `policy`, `perception`, `proprio` |

The visual encoder combines the wrist CNN outputs with proprioception. The state
encoder uses privileged state and flat geometry. Both produce a normalized
64-dimensional latent. One shared 256-wide, two-block decoder consumes the selected
latent together with proprioception and produces the action distribution parameters.
Both branches are trainable from scratch; no pretrained teacher is required.

During training, a `shared_decoder_branch` observation of shape `[N, 1]` selects
vision (`0`) or state (`1`) independently for each environment. The privileged critic
selects the corresponding value head. The collector is responsible for keeping the
branch fixed over an episode and retaining its behavior likelihood and branch label.
The training recipe below implements that collection/update contract and adds a latent-alignment loss.

Without the branch field, the actor runs only the visual path and needs no privileged
observations. `actor.as_jit()` returns a scriptable deployment module whose inputs are
`(proprio, wrist_depth_1, wrist_depth_2)`. `actor.as_onnx()` provides the same computation
and exporter metadata. Both omit the privileged encoder and return requested actions;
the task's controller applies its configured physical limits. The default export supports exactly two image groups. The bounded Beta recipe below
adds controller-aware gripper handling to the same visual-only export interface.

This architecture follows the [November 8 reference run](https://wandb.ai/nvr-srl/factory-shared-decoder-ppo/runs/1e56390d).
The requested single-channel image contract differs from the personal source's
depth-plus-validity input. This addition does not claim compatibility with old
two-channel checkpoints or exact reproduction of the historical run.


## Shared-decoder PPO training

Train both branches from scratch using the vanilla full-range variant task:

```bash
uv run isaaclab train --task IsaacContrib-Factory-SharedDecoder-Franka \
    --rl_library rsl_rl --num_envs 16 --max_iterations 50000 --logger tensorboard
```

For a local smoke run, reduce `--num_envs` to 4 and `--max_iterations` to 2.
Reset-bank generation still runs before learning; this command uses the task's full
default bank. Size larger runs after checking camera/rollout memory use.

The actor uses the two wrist-depth images and proprioception, or privileged state and geometry, through the shared decoder described above. Both paths learn through PPO
from their own trajectories. A branch is sampled at each episode boundary and stays
fixed until that episode ends. Stored actions retain the generating branch's original
log probabilities; updates do not relabel visual trajectories as state trajectories.
The privileged critic selects a separate value head for each branch.

### Guidance and alignment

Defaults are state-episode probability 0.5 until update 5,000, followed by cosine
decay to zero at update 35,000. Ongoing state episodes finish normally. The probability
of new state episodes and the actual fraction of state-controlled rollout steps are
logged separately.

The PPO policy, value and entropy objectives use branch means. The visual branch has
weight 1; the state branch has weight `current_probability / initial_probability`.
These weights are normalized over branches represented in the minibatch. Advantages
are normalized separately per branch. Counts and statistics are global in distributed
training, so ranks with no local examples of a branch still participate correctly.
Adaptive learning rates use the larger of the two global mean KL divergences.

An additional alignment loss trains the visual encoder to match a detached state
embedding captured at rollout time, over observations from both branches. Targets
stay fixed throughout the PPO epochs; this loss does not update the state encoder or
the shared action decoder. Normalization statistics are committed after each update.

The default alignment coefficient is constant at 0.1. Example overrides:

```bash
# Shared decoder without alignment
agent.algorithm.alignment_coef=0.0

# Decay alignment with the same cosine weight as guidance
agent.algorithm.alignment_decay=true

# Optionally clamp the state-guidance curve at 10%
agent.algorithm.state_rollout_prob_floor=0.1
```

Append the desired override to the training command. The default has no guidance
floor. Setting `state_rollout_prob_final=0.1` instead changes the cosine endpoint and
therefore changes the whole decay curve. A reset-sampling mixture such as 20% uniform
cell coverage is a separate task feature.

### Resume and visual-only evaluation

Use the standard runner's checkpoint options:

```bash
uv run isaaclab train --task IsaacContrib-Factory-SharedDecoder-Franka \
    --rl_library rsl_rl --num_envs 16 --checkpoint '<path-to-model_1000.pt>'

uv run isaaclab play --task IsaacContrib-Factory-SharedDecoder-Franka \
    --rl_library rsl_rl --num_envs 4 --checkpoint '<path-to-model.pt>'
```

Checkpoints retain models, optimizer state and completed schedule updates. The
simulator and episode-routing state start fresh when restarting a process; resume is
not a bitwise continuation of the same episodes. Evaluation omits branch metadata and
uses only the visual actor, even though the simulator can still compute privileged
observations. Exported TorchScript/ONNX actors require no privileged inputs.

All AlphaNIST training recipes leave final-observation computation disabled. Timeout
bootstrapping follows shipped RSL-RL PPO and uses the value cached before the step,
from the branch that generated the action. No extra terminal-observation evaluation is performed.

This minimal recipe uses ordinary Gaussian exploration and vanilla task controls,
rewards, resets and success. It is not an exact replay of the November run. Controller-
aware exploration, reset augmentation and historical-bank reproduction belong to the
later experiment recipe. Recurrent policies, RND, PPO symmetry augmentation and
`torch.compile` are unsupported here. Simulator reset augmentation is distinct from
PPO symmetry augmentation.

## Beta exploration for state, depth and RGB PPO

All Beta variants are opt-in. Select the task matching the policy family:

| Policy family | Beta task |
| --- | --- |
| Standalone state | `IsaacContrib-Factory-State-Beta-Franka` |
| Camera-free lab state teacher | `IsaacEye-AlphaNIST-StateTeacher-Beta-Franka` |
| Direct depth | `IsaacContrib-Factory-Variant-Depth-Beta-Franka` |
| Shared-decoder depth | `IsaacContrib-Factory-SharedDecoder-Beta-Franka` |
| Uniform scene DINO | `IsaacEye-AlphaNIST-UniformScene-Beta-Franka` |
| Uniform scene + wrist DINO | `IsaacEye-AlphaNIST-UniformWristScene-Beta-Franka` |
| Grasp-gated fixed-gaze DINO | `IsaacEye-AlphaNIST-FixedGaze-Beta-Franka` |
| Learned-gaze DINO | `IsaacEye-AlphaNIST-Foveated-Beta-Franka` |

These recipes reuse the shared distribution configuration in
`config.agents.rsl_rl_beta_cfg`. For example, to train shared-decoder depth:

```bash
uv run --extra alphanist isaaclab train \
    --task IsaacContrib-Factory-SharedDecoder-Beta-Franka \
    --rl_library rsl_rl --num_envs 16 --max_iterations 1000 --logger tensorboard
```

The seven arm commands use state-dependent Beta concentrations, transformed to
symmetric per-joint bounds in the original policy units. Both samples and deployment
means stay inside those bounds. Default policy bounds are
`[7, 7, 6.5, 5.5, 10.5, 16.5, 3.15]`; after the existing joint scaling, these correspond
to `[0.14, 0.14, 0.13, 0.11, 0.21, 0.33, 0.63]` radians. These bound target increments,
not measured joint velocity. If you change action scaling or physical limits, update
`agent.actor.distribution_cfg.arm_action_caps` accordingly.

The gripper retains Gaussian open/close exploration. The actor receives the accepted
command and normalized cooldown as the final two raw proprioception features and
uses them before normalization. During cooldown, it holds the accepted command and
excludes the gripper from log probability, entropy and KL. The first command after
reset is accepted immediately. JIT and ONNX export use the bounded Beta arm means
and apply the same gripper holding rule, without privileged observations. Standalone
state export uses its original state/geometry interface. Direct-depth and recurrent
DINO actors retain their existing checkpoint-playback and export limitations.

Each variant selects the existing 1 Hz controller/arm caps and controller-aware
rewards (arm-only action costs and an accepted-switch penalty). Controller state is
appended after the existing observations so recurrent padding and normalization do
not change readiness. Each variant retains its corresponding scene, camera layout,
reset generation, physics, renderer, success predicate and PPO optimizer/schedule.
Visual variants add no explicit joint-velocity observations; state variants use the
existing controller-aware state observation contract. Existing Gaussian recipes are
unchanged.

The recurrent RGB variants preserve GRU memory and episode resets. The learned-gaze
variant has ten actions: seven Beta arms, one cooldown-aware Gaussian gripper, and
two **state-dependent Gaussian camera actions**. Camera likelihood, entropy and KL
remain active during gripper cooldown, and the existing oracle gaze-supervision loss
is retained. `init_gaze_std` and `gaze_std_range` configure camera exploration.

The fixed-gaze Beta entry is a PPO recipe using the original grasp-gated camera
observations. Existing deterministic DAgger entries remain unchanged; selecting an
exploration distribution is not needed to run those entries.

`init_arm_std` initializes a symmetric, zero-mean Beta with the requested standard
deviation in policy units (default 1). It must be smaller than every arm cap divided
by the square root of three, because the implementation keeps concentrations above
one. Arm variance is subsequently learned through the Beta concentrations; it does
**not** use Gaussian std floors or ceilings. `init_gripper_std` and
`gripper_std_range` apply only to the Gaussian gripper. For example:

```text
agent.actor.distribution_cfg.init_arm_std=0.5
agent.actor.distribution_cfg.gripper_std_range=[0.05,2.0]
```

The motor head contains 14 arm concentration logits plus one gripper mean; learned
gaze adds two camera means and two log deviations. A Gaussian
checkpoint cannot be reinterpreted as this Beta head merely because its output width
also equals 15; this recipe trains a fresh policy.
