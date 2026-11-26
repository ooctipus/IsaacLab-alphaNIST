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
the task's controller applies its configured physical limits. Export currently supports
exactly two image groups and the default Gaussian distribution. Controller-aware
distribution setup and deployment gripper handling belong to the later task recipe.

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

## Attentive-pooling ablation

The recurrent depth experiment retains the shared-decoder PPO routing, privileged
critic, and latent alignment. Use the same one-layer 256-unit GRU for all depth
arms by setting `agent.actor.rnn_hidden_dim=256`. The historical depth recipe
defaults to its feed-forward decoder. For the matched action-head experiment, set
`agent.actor.distribution_cfg.init_std=0.3` on depth to match the foveated actor.

Set `agent.actor.fusion_mode` to `legacy`, `map_late`, or `map_tokens` on
either the shared-decoder depth or the foveated RGB PPO task. The legacy mode
uses the sensor's existing fusion. Both MAP modes read all camera tokens through
eight learned queries and two cross-attention blocks. The RGB path keeps DINO's
retinal RoPE and the trainable retinal patch-slot embeddings. Wrist depth uses
one token per CNN feature-map location with a stable ordering across both views.

`map_late` passes proprioception after pooling. `map_tokens` projects robot
state, previous motor commands, and (for RGB) executed gaze into context tokens.
The privileged depth actor retains its proprioception input during routed state
episodes. The visual depth branch in token mode uses the same decoder input width,
with the controller bypass zeroed. Use native playback with the same actor
overrides to evaluate recurrent depth checkpoints.

### Temporal ablation with aligned controller observations

Add `controller_history` to the task's presets and set
`agent.actor.fusion_mode=map_tokens`. For wrist depth, set
`agent.actor.rnn_hidden_dim=256`. For foveated RGB, combine
`presets=foveated,controller_history` with any scene presets.

| Variant | `agent.actor.temporal_mode` | `env.observations.controller_frames.history_length` |
| --- | --- | --- |
| One-frame GRU | `gru` | `1` |
| One-frame feed-forward | `projection` | `1` |
| Feed-forward history | `projection` | `5` (preset default) |

Both sensors use joint positions, end-effector velocity in the robot base frame,
and the preceding motor command. RGB also includes executed gaze. A shared
projection embeds each frame, and a learned lag embedding identifies its
history position. MAP masks missing history at resets and reads the valid
state tokens alongside the current camera tokens. The feed-forward arms use a
256-unit linear projection with SiLU before the same SimBa action head. Depth
retains the existing privileged critic, state-episode routing, and latent
alignment. The legacy actor and observation layout remain the defaults.

Use the same preset, temporal mode, and history length for native playback.

### Visual auxiliary objectives

Append `visual_auxiliary` to the presets for foveated RGB PPO or
`IsaacContrib-Factory-SharedDecoder-Franka`. The following actor overrides
enable both heads.

```text
agent.actor.object_position_loss_weight=1.0 agent.actor.task_index_loss_weight=0.1
```

The weights default to zero. A linear head predicts the movable part's XYZ root
position in the robot base frame, in meters, using Smooth L1 loss with a 5 cm
transition. A second head uses cross-entropy to classify the active assembly
variant. It distinguishes sizes within a task family. Both heads supervise the
visual embedding before the temporal core. The depth heads use the visual
embedding even when the state policy controls the episode. Simulator labels are
kept out of the actor and critic inputs.

PPO logs each active loss alongside mean Euclidean position error in meters or
top-1 task accuracy. For checkpoint resume or native playback, specify the same
preset and head weights to reconstruct the trained model.
