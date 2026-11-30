---
orphan: true
---

# Foveated AlphaNIST research

This repository is the primary AlphaNIST research workspace. IsaacEye's reusable sensors,
fixation helpers and DINO/fusion code remain in **fovi-dex**. AlphaNIST task
configs, policies and learning algorithms live in
`source/isaaclab_tasks/isaaclab_tasks/contrib/nist`. Newton and MuJoCo Warp remain
separate dependencies. The `alphanist` extra installs IsaacEye from that repository's
standalone `source/isaaceye` package, without installing the unrelated Dex task stack.

## Install

Authenticate Git for the private GitHub repositories and NVIDIA GitLab, then run:

```bash
uv sync --extra alphanist --extra wandb
```

To install the optional Isaac Sim runtime alongside perception, add `--extra isaacsim`
to the install command. This also works with `--extra alphanist-research`. The root
dependency overrides select a newer Click compatible with the Hugging Face stack;
Isaac Sim 6.2 headless PhysX stepping, RTX camera output, and DINO inference were
validated together with Click 8.5.1. This compatibility check does not establish
AlphaNIST training parity on Isaac Sim; the recipes below retain their native Warp
physics and renderer selections.

The source pins in `pyproject.toml` and `uv.lock` select the reviewed stack.
IsaacEye is pinned to the migration that removes its AlphaNIST package and task
entrypoint, plus the native SensorCamera ray-layout update (`41f6b160`). IsaacLab owns the existing `IsaacEye-AlphaNIST-*` task IDs; there is
one registration owner and no task-name migration is required. Other fovi-dex tasks
retain their implementations, shared dependencies and runtime setup. Advance the
IsaacEye pin to the accepted upstream revision after human merge.

The cameras use upstream Isaac Lab's standard Newton Warp renderer with SensorCamera
(from PR #9058). Shared sensors own their native ray layouts in IsaacEye; no
task-specific renderer or compatibility adapter is required. Recurrent PPO/DAgger
algorithms live with the task recipes. The validated AlphaNIST runtime is native Warp; historical AlphaNIST OVRTX preview/export adapters
are not part of this migration. Other tasks' RTX/OVRTX implementations stay in fovi-dex.

Provide an Isaac Sim asset root through `ISAACSIM_ASSET_ROOT`, and a local DINOv3
bundle through `ALPHANIST_DINO`. Retain the original state teacher as
`ALPHANIST_TEACHER` when starting BC/DAgger. These assets and weights are external
inputs; do not commit them. DINO must be the complete Fovi model bundle (including
`source.json`, configuration, weights and matching provenance), not a generic
DINOv3 checkpoint. Acquire the tested bundle with existing Osmo credentials:

```bash
osmo data download \
  swift://pdx.s8k.io/AUTH_team-osmo/datasets/fovi-alpha-nist/bundles/f01fd23e0dcea6080052814d52a7e36736cb897e0baf152c56da17541ddb8848/bundle/ \
  artifacts/legacy-runtime
export ALPHANIST_DINO="$PWD/artifacts/legacy-runtime/dino"
export ALPHANIST_TEACHER="$PWD/artifacts/legacy-runtime/model_27000.pt"
```

For an existing asset/dependency bundle, the research
packaging tools described below retain its verified assets and Fovi wheel.

## Train, resume and compare

The standard Isaac Lab CLI discovers all task IDs. The common camera task,
`IsaacContrib-Factory-Variant-Camera-Franka`, composes matching environment and PPO
recipes through `presets=foveated` (default), `presets=uniform_scene`, or
`presets=uniform_wrist_scene`. All three default to the measured lab bench and
calibrated D415 scene camera. `presets=scene_v2` also selects the uniform D415
recipe. DAgger is available on the existing foveated task ID.

All state-teacher and camera environment configurations live together in
`config/franka_factory_camera_env_cfg.py`, including the state version with
`eye=None`. Camera rigs and calibration live in `config/camera_cfg.py`; camera
variants select their defaults with ordinary configuration overrides. Recurrent models, storage, and PPO/DAgger
implementations live with their recipes in `config/agents/`. Task terms live in
`mdp/`, camera tools in `utils/camera.py`, and native rendering in
`isaaclab_newton.renderers.newton_warp_renderer`. The state teacher shares the
camera module's imports, but has no camera or visual observation group. Existing
task IDs retain the same resolved recipes.

```bash
# PPO learns motor actions from rewards and gaze from oracle supervision.
uv run --extra alphanist isaaclab train \
  --task IsaacContrib-Factory-Variant-Camera-Franka --rl_library rsl_rl presets=foveated \
  --num_envs 16 --max_iterations 2 --logger tensorboard \
  env.observations.vision.tokens.params.reference="$ALPHANIST_DINO"

# BC/DAgger learns motor actions from a frozen privileged teacher.
uv run --extra alphanist isaaclab train \
  --task IsaacEye-AlphaNIST-Foveated-Franka --rl_library rsl_rl \
  --agent rsl_rl_dagger_cfg_entry_point --checkpoint "$ALPHANIST_TEACHER" \
  --num_envs 16 --max_iterations 2 --logger tensorboard \
  env.observations.vision.tokens.params.reference="$ALPHANIST_DINO"

# Fresh privileged teacher in the same compact scene; no camera/DINO observations.
uv run --extra alphanist isaaclab train --rl_library rsl_rl \
  --task IsaacEye-AlphaNIST-StateTeacher-Franka \
  --num_envs 16 --max_iterations 2 --logger tensorboard
```

### Feed-forward RGB comparison with wrist depth

Use the common camera task with `presets=foveated_feedforward` for RGB-only rollouts
or `presets=foveated_state_guided` for mixed RGB and privileged-state rollouts.
Both presets use the wrist-depth task's full-range board placement and reset
workspace. They use the calibrated foveated D415, frozen DINO tokens and the
existing positional fusion in place of the depth CNNs. BF16 autocast is scoped
to RGB fusion. The feed-forward SimBa
projection, shared decoder, and branch value heads come from shared-decoder depth
PPO. Both actors in the guided preset emit the same eight motor and two gaze
actions. The oracle supervises gaze for the actor that generated each transition.
Deployment takes proprioception and RGB tokens.

The presets use a 14-second horizon, step gripper, 2 mm position tolerance, success
reward weight 25, and an 8192-entry SGS bank per rank. PPO uses 32 rollout steps,
five epochs, four minibatches, and adaptive learning rate starting at `1e-4`.
Both presets use coverage-based bank collection. In the guided preset, SGS keeps
independent success histories for the state and visual actors at each stored
pose and samples the pose and controller together. The latent alignment weight
is 0.1. This follows the routing and PPO recipe from the historical
`sgs2-4db04ed150e24954a702399b` sweep with the current Factory assets and physics.
Playback uses visual control and a uniform reset sampler.

```bash
uv run --extra alphanist isaaclab train \
  --task IsaacContrib-Factory-Variant-Camera-Franka --rl_library rsl_rl \
  --num_envs 1024 --seed 42 presets=foveated_state_guided \
  env.observations.vision.tokens.params.reference="$ALPHANIST_DINO"
```

For visual-policy resume, supply its checkpoint with `--checkpoint` and the matching
agent recipe. `--max_iterations` specifies additional updates. Checkpoint observation
and action dimensions must remain compatible. Historical policies require further
training to learn the corrected grasp-recovery and symmetry-aware success behavior.

Select `presets=uniform_scene` or `presets=uniform_wrist_scene` on the common camera
PPO command for matched uniform comparisons. The existing
`IsaacEye-AlphaNIST-UniformScene-Franka` and `IsaacEye-AlphaNIST-UniformWristScene-Franka`
IDs remain available. These baselines have motor actions only; BC is not registered.
The uniform cameras render full frames at their native aspect ratios. The
Basler views use 128 by 80 rasters and the calibrated D415 RGB uses 256 by 192
so DINO can encode each rectangular frame directly as whole patches. The
foveated policy uses the calibrated 1920 by 1080 D415 optics on its 128 by 128
retinal grid. On all vision task entry points, `legacy_camera` restores the selected
policy's original scene lens and mount. `legacy_scene` restores its previous
bench and reset ranges on the measured-bench presets. Combine them to reproduce a historical setup.
The research playback tool restores saved uniform raster sizes. When resuming
an older square uniform checkpoint with `isaaclab train`, pass
`env.scene.eye.height=128` and, for a wrist policy, `env.scene.wrist_eye.height=128`.

`presets=scene_v2` uses the uniform scene PPO recipe with the lab's external
RealSense D415. The RGB camera uses its on-device 640 by 480 optical profile and
an AprilTag pose refit in the Franka base frame. Simulated axial depth uses the
nominal D415 optics and 15 mm offset from RGB. PPO consumes the RGB stream.

### OVRTX post-training with realistic lab lighting

Runtime mesh selection is currently propagated to the native Newton renderer,
but not to OVRTX's separate USD scene. OVRTX therefore keeps the imported
geometry when AlphaNIST switches a part variant. Use the Newton Warp renderer
for variant training until shared OVRTX scene synchronization supports this;
OVRTX appearance previews do not establish variant-training correctness.


Add `realistic_lab` to any camera recipe to enable the lab panoramas, lighting,
and floor texture. `realistic_lab` selects OVRTX because its lights use native
render partitions. Select `renderer=ovrtx` alone for OVRTX with the standard
appearance. Newton/MuJoCo Warp still runs physics.

Install the `alphanist` and `ovrtx` extras and use OpenEXR to write the calibrated
retinal ray textures. IsaacLab packages all four 8-bit sRGB lab panoramas.
The lighting rig is an ordinary scene asset declared with `AssetBaseCfg`,
`MultiAssetSpawnerCfg`, and four `UsdFileCfg` panorama variants. Isaac Lab's
cloner assigns the variants once; episode resets keep each panorama fixed.
Custom rigs can replace the USD paths in `env.scene.lab_lighting.spawn.assets_cfg`.
It uses the reduced near-table rig, with three independent ceiling dimmers and
randomized sky and sun at episode reset. The closed-shade panorama gets no sky
or direct sun. Panorama registration and individual light properties are authored in the USD rig.

The panoramas supply the visible floor for a continuous backdrop. The reference
panorama includes the floor matched to the setup photos. The other three use
their original floors. The floor collider stays active, and the scene casts
dynamic shadows on the bench and robot. To receive dynamic shadows on the floor
itself, use the separate flecked ground texture with
`env.scene.ground.spawn.variants.floor=textured` and
`env.scene.lab_lighting.spawn.assets_cfg.0.variants.floor=textured`.

```bash
uv run --extra alphanist --extra ovrtx --with OpenEXR isaaclab train \
  --task IsaacContrib-Factory-Variant-Camera-Franka --rl_library rsl_rl \
  --checkpoint "$WARP_FOVEATED_CHECKPOINT" --no-resume_optimizer_state \
  --num_envs 16 --logger tensorboard presets=foveated,realistic_lab \
  agent.algorithm.learning_rate=3e-5 \
  env.observations.vision.tokens.params.reference="$ALPHANIST_DINO"
```

### Board and assembly finishes

The board, receptacles and held parts use USD-authored materials. The calibrated
steel and connector finishes from PR #20 live in `assets/NIST/calibrated/materials.usda`,
alongside portable part assets. PR #24's acrylic plate, MDF backstop, corner screws,
sticker and black/blue D-sub components retain their authored materials. Training
and the board inspector use these same assets; no whole-asset palette or mesh-specific
recoloring is applied. Warp shows base colors under its directional light; OVRTX
also evaluates metallic and roughness properties.

Nominal part finishes are fixed. Background and lighting randomization remain
available through the lab presets. Future part appearance variation should preserve
the authored component materials.

For matched, assembled-pose renders of every task, run both renderers:

```bash
uv run --extra alphanist-research --extra ovrtx python -m alpha_nist_tools.render_boards \
  --renderer ovrtx --all --output /tmp/nist-ovrtx --visualizer none
uv run --extra alphanist-research python -m alpha_nist_tools.render_boards \
  --renderer newton_warp --all --output /tmp/nist-warp --visualizer none
```

These checks hide the robot, place the selected part at its assembled pose, and
save RGB, albedo and instance masks. They reject missing parts, legacy yellow role
colors, and silhouettes outside the camera projection of the authored geometry.
Use `--complete-board` in place of `--all` to inspect every held piece
assembled together on one board, including all three gears. This display-only
composition retains the training asset materials and attachment poses. The default
top view avoids occlusion of small pegs by the taller connectors in the calibrated
camera view; images remain at the native 1920 × 1080 raster.
`ALPHANIST_RENDER_TESTS=1` enables the paired GPU regression in
`research/tests/test_board_rendering.py`. This validates posed previews;
OVRTX previews do not establish dynamic variant-training support.

### Minimal lab appearance

Task renderer extensions live in `contrib/nist/renderers`; MDP modules own
manager terms. Camera presets are composed in `franka_factory_camera_env_cfg.py`.


Add `presets=foveated,realistic_lab_minimal` to use the packaged, floor-matched
lab panorama. Choose the renderer independently. `renderer=newton_optix` requires the `optix`
extra and an OptiX-compatible driver. Warp and OptiX share the native Newton
model; OptiX execution still needs validation on a supported machine.

| Renderer selector | Foreground lighting | Background |
|---|---|---|
| `renderer=newton_warp` (default) | Newton's fixed white directional light and hemispheric ambient fill | GPU panorama lookup on rays that miss |
| `renderer=newton_optix` | The same native Newton lighting as Warp, with OptiX ray tracing | GPU panorama lookup on rays that miss |
| `renderer=ovrtx_minimal` | One white distant light at intensity 1000, pointed in Warp's direction, and constant white ambient fill at 0.2 | GPU panorama lookup on rays that miss |
| `renderer=ovrtx` | The same white distant light for direct shadows, plus one shared textured dome at intensity 1500 for diffuse fill and reflections | The same dome, sampled by native OVRTX path tracing |

The panorama and lighting stay fixed across environments and resets. The preset
uses the panorama's floor while keeping the original floor collider. To use a
separate textured floor that receives shadows, set
`env.scene.ground.spawn.variants.floor=textured`.

Warp, OptiX and OVRTX Minimal enable shadows by default in this preset.
Set `env.scene.eye.renderer_cfg.enable_shadows=false` to disable them.
OVRTX path tracing computes visibility through native light transport.
The OVRTX Minimal RGB camera output is `simple_shading_full_mdl`, which selects
native RTX Minimal mode. Training uses it as the three-channel color observation.
A separate depth-only camera keeps its standard OVRTX distance output.
Both OVRTX modes use the `ovrtx` extra and OpenEXR for the calibrated lens textures.

The default bench includes a 60 by 30 inch tabletop with its surface 29 inches above
the floor. The 36 inch mounting board begins 9.5 inches from the camera-side
edge and is half an inch thick. The Franka base is centered across the board,
with the board extending under the robot behind the tabletop. The NIST taskboard
is centered on the black mat, and the starting part ranges are anchored to
that location. The robot stays at the origin so camera offsets and reset ranges
use the physical base frame.

For distributed PPO training, launch the same CLI under torchrun:

```bash
uv run --extra alphanist python -m torch.distributed.run \
  --standalone --nproc_per_node=2 -m isaaclab train \
  --task IsaacContrib-Factory-Variant-Camera-Franka --rl_library rsl_rl presets=foveated \
  --distributed --num_envs 16 --max_iterations 2 --logger tensorboard \
  env.observations.vision.tokens.params.reference="$ALPHANIST_DINO"
```

Environment counts are per GPU and divisible by four. Use a reset bank large enough
to cover every reset-label/assembly cell. Regenerate memory calibrations for this
simulator stack; old environment-count recommendations do not establish safe capacity.

## Optional gripper timing and joint diagnostics

The standard Factory tasks accept gripper commands every policy step. Select
`rate_limited_gripper` to keep the standard arm action and accept gripper commands
at 1 Hz instead:

```bash
uv run isaaclab train --task IsaacContrib-Factory-Variant-Franka --rl_library rsl_rl \
  presets=rate_limited_gripper
```

Change the rate with `env.actions.gripper_action.control_hz=2.0`. In Python, set
`control_hz=float("inf")` to accept every policy step, or omit the preset to retain
the original binary gripper action. Each environment accepts its first command
immediately after reset; intervening commands are ignored until its next decision
opportunity. Noninteger periods alternate between neighboring policy-step counts.
The action's `controller_state` returns the accepted open flag and normalized
cooldown as an `(N, 2)` tensor; zero cooldown means the next command can be accepted.
The flag describes accepted commands rather than measured finger positions. This
preset does not add policy observations or change the policy distribution/rewards;
policies intended for a slow gripper should account for its controller state.

Add `joint_diagnostics` to sample arm joint statistics once per simulated second:

```bash
uv run isaaclab train --task IsaacContrib-Factory-Variant-Franka --rl_library rsl_rl \
  presets=rate_limited_gripper,joint_diagnostics
```

Both presets also apply to the static `IsaacContrib-Factory-Franka` task. The
gripper preset applies where the task uses `RobotActionsCfg`; foveated recipes
with their own gaze-action configuration keep that configuration.

Diagnostics report `JointVel/rms_<joint>` [rad/s], normalized RMS utilization,
maximum utilization, and the fraction above each soft velocity limit. Torque
metrics report applied and computed RMS torque [N*m] and the fraction where they
differ by more than `1e-6`. With implicit actuators these are estimates, not
measured torques. Values summarize the environment population at the event time,
not every state between samples. They stay on the device until consumed by the
logger. Diagnostics add tensor reductions only when selected; no per-step host
synchronization is added by the diagnostic term.

To change the sampling interval, use, for example,
`env.events.joint_control_stats.interval_range_s=[0.2,0.2]`. The logger may aggregate
or repeat the most recent event sample at its own cadence. Higher sampling rates
increase reduction and logging costs. Existing reset, reward, success, and assembly
settings are unaffected by these options.

## Controller-aware Factory environment

For baseline and feature-combination launch commands, see the
[state-policy training guide](nist_state_training.md).

`IsaacContrib-Factory-ControllerAware-Franka` uses the existing camera-free
SimBa/Gaussian PPO recipe with controller-aware observations and rewards:

```bash
uv run isaaclab train --rl_library rsl_rl \
  --task IsaacContrib-Factory-ControllerAware-Franka \
  --num_envs 4096 --logger tensorboard

uv run isaaclab play --rl_library rsl_rl \
  --task IsaacContrib-Factory-ControllerAware-Franka \
  --checkpoint /path/to/model.pt --num_envs 16
```

The recipe in `factory_controller_aware_env_cfg.py` composes observations, actions,
and rewards. Actor and critic receive 159 privileged state/history/controller values
and 2,304 simulator-derived geometry values. The last two state values are the
accepted gripper open flag and normalized cooldown. No camera, DINO, or shared
visual decoder is required.

The gripper accepts commands at 1 Hz and holds its accepted command during
cooldown. Action penalties apply to the arm; a separate reward penalizes accepted
gripper switches, with each episode's first command free. The standard Gaussian
policy continues to score all requested actions. State-dependent exploration and
cooldown-aware likelihood masking belong to the optional agent configuration.

The task keeps the vanilla 20 assemblies, seven reset phases, workspace, physics,
and success predicates. It uses the standard managed environment and existing
Factory-Variant training parameters. Start a fresh checkpoint for the extended
observation contract. Existing Factory and AlphaNIST tasks are unchanged.

## State-dependent exploration and controller-aware PPO

`IsaacContrib-Factory-State-Heteroscedastic-Franka` pairs the controller-aware
Factory environment above with the optional state-dependent Gaussian policy:

```bash
uv run isaaclab train --rl_library rsl_rl \
  --task IsaacContrib-Factory-State-Heteroscedastic-Franka \
  --num_envs 4096 --logger tensorboard

uv run isaaclab play --rl_library rsl_rl \
  --task IsaacContrib-Factory-State-Heteroscedastic-Franka \
  --checkpoint /path/to/model.pt --num_envs 16
```

The actor reads the accepted gripper state and cooldown from the raw observations
before normalization. During cooldown it holds the accepted command and excludes
the gripper from likelihood, entropy, and KL calculations. PPO retains the
rollout-time readiness flag for its update. Arm standard deviations depend on
state and stay in `[0.05, 2.0]`; the gripper has a learned scalar deviation.

Those bounds control exploration. Action means and Gaussian samples remain
unbounded in policy units. JIT/ONNX exports return requested mean commands while
holding the accepted gripper command during cooldown. The task uses the standard
managed environment and the same observation, action, reward, physics, and reset
configuration as the controller-aware environment task.

The agent recipe in `config/agents/rsl_rl_state_cfg.py` selects the actor and
distribution in `config/agents/state_policy.py`. It defaults to seed 42, 50,000
updates, 32 rollout steps, four minibatches, and five learning epochs. Start a
fresh checkpoint for this distribution contract. This capability does not
establish reproduction or performance of the historical reference experiment.

## Processed joint-command limits

The `rate_limited_gripper` action preset bounds processed arm increments to
`[0.14, 0.14, 0.13, 0.11, 0.21, 0.33, 0.63]` radians, in joint-number order.
The existing `env.actions.arm_action.clip` configuration applies these bounds
**after action scaling and before adding the current joint positions**. The
bounds remain in radians when the action scale changes.

The rate-limited gripper also inherits the standard action term's `clip` option.
It limits the final finger joint-position targets in meters, after binary
open/close selection and command holding. For example, limit opening to 30 mm
per finger:

```bash
uv run isaaclab train --rl_library rsl_rl \
  --task IsaacContrib-Factory-Variant-Franka presets=rate_limited_gripper \
  "env.actions.gripper_action.clip={'panda_finger.*':[0.0,0.03]}"
```

The gripper has no extra clipping by default; its ordinary open/close targets
are 0.04/0 meters per finger. The controller-aware and heteroscedastic tasks use
this rate-limited action preset. Other Factory tasks acquire these arm bounds
only when selecting the same preset; the default action preset is unchanged.

The standard environment and action manager retain **requested actions** in
their action buffers and action costs. The controller-aware recipe's five-frame
`prev_action` observation instead contains **capped arm commands in policy units**
and the original gripper request. This also applies to the heteroscedastic task,
which inherits those observations. The observation config divides the preset's
physical limits by its arm scales to build the policy-unit bounds. Both use the
same constants. If you override the arm scale or limits at launch, set
`env.observations.policy.prev_action.clip` to the matching bounds as well.
The accepted gripper command and cooldown remain separate controller observations.
Other Factory recipes retain their existing requested-action observations.

PPO and JIT/ONNX exports retain requested policy actions. Exported policies need
the same action processing and action-history observations during deployment.
No environment subclass or capped-policy export adapter is used.

## Symmetry-aware insertion

NIST variant tasks use equivalent keypoints for insertion success, policy pose
observations, and reset generation by default. This changes the pose features
and success criteria seen by existing variant checkpoints. Nuts and rods allow either end or face,
and the 4 mm square peg allows quarter turns. Rectangular 8, 12, and 16 mm pegs and
the BNC connector allow half turns. Gears allow rotation around the shaft axis.
BNC and gears keep the authored insertion end.

The observation selects the same insertion keypoint as the success reward and
termination. It removes axial twist for round rods and retains the phase of nut
threads and gear teeth, where rotation can affect contact dynamics. Point clouds
and robot state describe the actual scene.

Assembly resets sample equivalent insertion ends or orientations before
checking collisions. The existing assembly profiles supply depth, thread and
bayonet motion, and continuous yaw where configured. In-hand resets sample
equivalent grasp keypoints. Grasp IK for parts already on the board chooses
the equivalent frame closest to the current gripper. The upright pick approach
uses the actual part pose and table orientation.

For nuts, the selected collision face must be within 0.5 mm laterally and
0.025 rad of axial alignment. The signed gap from the legacy-depth target plane
must be between -0.5 mm and the configured success threshold (1 mm by default).

## Research development and reproducible runtimes

Research code lives in `research/alpha_nist_tools` and its tests in
`research/tests`. Install the research extra for these
commands; it includes the `alphanist` extra and the preview/report dependencies:

```bash
uv sync --extra alphanist-research
uv run --no-sync python -m alpha_nist_tools.checkout --workspace ..
```

Keep this IsaacLab checkout in the new workspace next to the dependency checkouts.
`checkout` uses `alpha_nist_tools/revisions.json` and refuses to alter existing
checkouts at different revisions. The primary IsaacLab revision is the clean,
committed checkout used when building the bundle; it is recorded in the resulting
manifest. There is no separate research-tool checkout or runtime package.

The research launcher makes the softened SGS curriculum explicit: `kappa=0.25`,
`eps=0.25`. These defaults apply to research training, calibration and Osmo; override
both flags to run a different experiment. The resolved sampler settings are saved
in the native training configuration, and calibration records include them.

```bash
uv run --no-sync python -m alpha_nist_tools.train \
  --sgs-kappa 0.25 --sgs-eps 0.25 \
  --num_envs 16 --max_iterations 2 --visualizer none --logger tensorboard \
  env.observations.vision.tokens.params.reference="$ALPHANIST_DINO"
```

All task, teacher, DAgger, resume and distributed options from the preceding section
also work with `alpha_nist_tools.train`. Native task launchers retain their upstream
defaults; use the research launcher to select the softened curriculum.

Commit source changes before packaging. The builder verifies the asset bundle,
exports this checkout's locked Python requirements, and archives the current
IsaacLab and recorded external dependency sources. Bootstrap builds/installs
Newton, MuJoCo Warp, RSL-RL and IsaacEye from those source archives. Only assets,
weights, the bootstrap binary and the verified Fovi wheel are retained from the
historical bundle; historical simulator wheels and requirements are discarded.

```bash
uv run --no-sync python -m alpha_nist_tools.prepare \
  --runtime-bundle artifacts/legacy-runtime --output ../bundles/alphanist-team
# Add --checkpoint /absolute/path/model.pt to include resume.pt.
uv run --no-sync python -m alpha_nist_tools.bootstrap \
  --bundle ../bundles/alphanist-team --runtime ../runtimes/alphanist-team
```

Bootstrap verifies every input checksum and writes `runtime.json` with source
revisions, bundle identity and the merged asset root. Runtime directories must be
new. Run calibration with that runtime's Python and an allocated GPU UUID:

```bash
../runtimes/alphanist-team/.venv/bin/python -m alpha_nist_tools.calibrate \
  --bundle ../bundles/alphanist-team --recipe ppo --gpu-uuid "$GPU_UUID" \
  --output ../calibration/team-ppo
```

For BC, use `--recipe bc --checkpoint "$ALPHANIST_TEACHER"`. Calibrate each task,
recipe, initialization and curriculum independently. Selection requires a sustained
64-update run with normal episode lengths and distributed memory headroom. For a
bounded diagnostic, add `--counts 16 --probe-iterations 64`; this produces
measurements, not an approved environment-count selection. `--episode-steps` is a
reset-stress diagnostic only and cannot approve production counts.

Generate a reviewable Osmo spec using `selection.json` from this exact bundle:

```bash
uv run --no-sync python -m alpha_nist_tools.osmo \
  --bundle ../bundles/alphanist-team --recipe ppo --name alphanist-team-ppo \
  --storage-url "$BUNDLE_STORAGE_URL" --spec ../jobs/team-ppo.yaml \
  --calibration ../calibration/team-ppo/selection.json \
  --nodes 2 --gpus-per-node 4 --envs-per-gpu "$ENVS_PER_GPU"
```

The selected environment count, task, recipe, checkpoint and SGS settings must
match the calibration. Add `--submit` to upload and launch. Use `--nodes 8` and
`--gpus-per-node 4` for the current 32-GPU topology, after calibration on its GPUs.
Resume requires a bundle prepared with `--checkpoint` and launch `--resume`.

## Playback, camera tuning and browser reports

```bash
uv run --no-sync python -m alpha_nist_tools.play \
  --checkpoint "$POLICY_CHECKPOINT" --dino_checkpoint "$ALPHANIST_DINO" \
  --num_envs 4 --steps 100 --reset_every 25 --visualizer none \
  --output ../replays/team-smoke
uv run --no-sync python -m alpha_nist_tools.tune \
  --num_envs 4 --output ../camera-tuning/team
# Add --uniform for the Basler baselines, or --smoke for bounded preview captures.
uv run --no-sync python -m alpha_nist_tools.tune --scene-v2 \
  --num_envs 8 --port 8080 --output ../camera-tuning/scene-v2
```

Playback restores saved model dimensions, resets recurrent state and saves retinal
snapshots. Uniform policies require the corresponding explicit `--task` selector.
To inspect the board independently of training or camera rendering:

```bash
uv run --no-sync python -m alpha_nist_tools.board_viewer \
  --port 8081 --audit ../board-inspection/audit.json
```

Set `ISAACSIM_ASSET_ROOT` as for training, or pass `--asset-root`. Select a task
recipe, asset class, and assembly. **As configured** displays the board and the
selected fixture, including additional board attachments in static gear tasks.
All training recipes now include every fixed fixture station: inactive receptacles
are welded into the taskboard, while the selected receptacle remains a separate
rigid object for its existing task/contact handling. Variant resets switch the
board, fixed part, and held part together, so the active station never acquires
a duplicate collider. Gear tasks share one gear-base fixture. Fixtures retain their source USD materials.
**Complete-board reference** adds any absent fixtures for comparison in custom
recipes; it does not modify training scenes. For the complete training boards,
it contains the same fixture stations as **As configured**. The optional held part uses its assembled
pose. All parts use their authored USD colors. Inactive fixtures use the same
source assets as selected fixtures; selection adds no color highlighting. Viser does not reproduce the
training renderer's lighting or reflective finish. Material base colors use the
same linear-to-sRGB encoding as Newton.
The viewer uses the registered configurations, reset attachment offsets,
and USD meshes, without running physics or loading a policy.

The audit writes JSON and CSV for all assembly/task combinations. It checks the
selected mounting anchor and fixture footprint against the board and inventories
separate fixture models. Through-holes already cut into the plate are not counted
as separate socket, bolt, or base models. Add `--audit-only` to write the audit
without starting Viser.

The Viser tuner uses native Newton geometry and camera output, including the active
assembly variant; save its camera pose for subsequent captures.
For the D415, switch **Preview stream** between RGB and depth while adjusting the
same mount. Under **Camera mount**, **Measured calibration** restores the
calibrated pose, **Lab photo estimate** selects the earlier photographic
estimate, and **Session start** restores the pose loaded at startup.
**Full HD (1920 × 1080 RGB)** is the default preview and uses the D415's on-device
intrinsics and the pose fitted from the full-resolution AprilTag capture.
**Native (640 × 480 RGB)** uses the on-device intrinsics for the 4:3 profile.
Both choices render depth at 1280 by 720 with nominal optics.
Click or drag on **Live D415 view** to set the sampling point for **Foveated D415 view**.
**CMF a** sets the retinal sampling density and **Foveated resolution** sets the
side length of the square preview. The foveated preview samples the active RGB or
depth raster with its current camera model. Saving the pose also records these controls.
**Save and download pose** writes `camera_pose.json` to the output
directory and downloads a copy. The tuner restores that pose on the next run.
Under **Initial reset ranges**, edit **Camera mount offsets** and **Scene poses**,
then click **Sample initial resets**. The viewer generates random starts with board
center shifts and yaw, part poses, and gripper offsets around the part's grasp
frame. Each start is screened for collisions, bounds, and IK convergence before
display. **Environment** switches between paused starts. **Show nominal mount**
lets you inspect the same scene at the base camera pose. Uncheck **Use scene
ranges** to compare camera offsets on the task's standard random starts. Saving
the camera pose records the last accepted bounds.

`python -m alpha_nist_tools.report.record_ppo_snapshot --help` documents frozen
reset-bank recording, termination auditing and browser replay export. It accepts
`--checkpoint`, `--dino_checkpoint`, `--reset_bank`, `--run_id`, `--output`, and
`--task`. Browser assets and report templates ship with the `alpha-nist-research` package.
For browser UI checks, run `npm ci` in `research/`; its `build:replay`
script rebuilds the bundled viewer. The `scripts/check_*.cjs` utilities inspect a
generated capture with Playwright installed in the development environment. Run research unit checks with:

```bash
uv run --extra alphanist-research --extra test python -m pytest \
  research/tests -q
```
