# Robot system identification replay

## Franka s002

The robot modules under
`source/isaaclab_tasks/isaaclab_tasks/contrib/nist/robots/` own the Franka models.
`franka_nominal_cfg.py` declares the nominal articulation, PD gains and armature.
`franka_s002_calibrated_cfg.py` declares the fitted torque bias, viscous and
smoothed Coulomb friction, reflected armature and gripper timing for the SRL s002 arm.
`franka_libfranka_actuator.py` declares `FrankaLibfrankaActuatorCfg` using Isaac Lab's
`ActuatorBaseCfg` and implements the explicit 1 kHz controller used by replay.
`FRANKA_PANDA_LIBFRANKA_CFG` is the nominal wrist-equipped replay robot;
`FRANKA_PANDA_CALIBRATED_CFG` replaces its actuator parameters with
`FRANKA_CALIBRATED_ACTUATORS_CFG`. Both are ordinary `ArticulationCfg` objects.
Replay resolves their actuator fields with Isaac Lab's joint-parameter resolver;
there is no separate replay model configuration or parameter table.

The libfranka actuator configs intentionally leave `class_type` unset. Integrating
them into training still requires the model-backed compensation and persistent
1 kHz controller state in the actuator lifecycle. Substituting an implicit or
ordinary PD actuator would change the controller. The replay explicitly applies
viscous and smoothed Coulomb losses once; training integration must preserve that
ownership rather than also applying them as solver friction.
Factory tasks select their robot through `config/franka_factory_cfg.py`.
The gripper starts its width ramp 240 ms after the bridge accepts a command
and moves at the recorded command speed.

Use `replay_franka_calibrated.py` in a CUDA-enabled Newton environment with USD
bindings and the MuJoCo Warp solver. The s002 validation ran on Newton
`1.9.0.dev0`. Set `CALIBRATED_REPLAY` to this replay entry point,
`FRANKA_ASSET_DIR` to the `FrankaEmika` asset directory from PR #28
(`2b538f2867`), and `TASKBOARD_USD` to the NIST taskboard USD with its
dependencies available. The replay loads the 176 g FMB D405 wrist assembly and
its collision geometry, the bench, the mounting mat, and the taskboard.
The arm uses the 1 kHz joint PD + Coriolis controller from capture PR #27
(`586d5eb2ea`), with the Desk Hand gravity compensation, torque limits, and
modeled low-pass filter used for the fit.
[Capture PR #27](https://github.com/ooctipus/IsaacLab-alphaNIST/pull/27) ·
[Wrist asset PR #28](https://github.com/ooctipus/IsaacLab-alphaNIST/pull/28)

```bash
uv run python "$CALIBRATED_REPLAY" --model calibrated \
    --asset-dir "$FRANKA_ASSET_DIR" --taskboard-usd "$TASKBOARD_USD" \
    --arm-recording "$JOINED_1KHZ_NPZ" --output "$ARM_REPLAY_NPZ"

uv run python "$CALIBRATED_REPLAY" --model calibrated \
    --asset-dir "$FRANKA_ASSET_DIR" --taskboard-usd "$TASKBOARD_USD" \
    --gripper-recording "$GRIPPER_RUN_DIR" --output "$GRIPPER_REPLAY_NPZ"
```

For the arm, pass the recording's `joined_1khz.npz`. For the gripper,
pass the run directory containing `moves.csv`. Its parent must contain
`bridge_log.csv`. Gripper comparison uses the nominal arm model at the
s002 gripper-test pose, matching the validation setup. Select `--model nominal`
for the baseline. The output NPZ contains the reference and simulated joint
positions and gripper width, the simulated torque channels, and the input tick
indices. The preset applies to this replay command. Factory task training and
the profile video tool use their existing actuator settings.

Across the s002 holdout, arm position RMSE fell from 0.1670° to 0.0885°
(47.0%) over seven arm recordings. Gripper width RMSE fell from 4.1387 mm to
1.1986 mm (71.0%) on the held-out gripper recording.

## Flexiv Rizon4s / GN01

Flexiv follows the same ownership as Franka under `contrib/nist/robots/`:

- `flexiv_nominal_cfg.py`: local Rizon4s-063867/GN01 articulation, implicit-control
  configuration, and nominal externally controlled SRL plant.
- `flexiv_nov19_calibrated_cfg.py`: directly declared `FLEXIV_CALIBRATED_ACTUATORS_CFG`
  and `FLEXIV_RIZON4S_CALIBRATED_CFG`. All identified dynamics live here in SI units.
- `flexiv_srl_actuator.py`: standard actuator fields and the Warp residual torque
  law. Native damping and armature are applied once when replay builds the model;
  the kernel subtracts bias, spring load and smooth Coulomb friction each step.

`replay_flexiv_calibrated.py` consumes these ordinary `ArticulationCfg` objects;
it does not read fitted parameters from USD or a second replay-specific schema.
The packaged geometry is under `contrib/nist/assets/Flexiv/`. Its USD layer
composes the GN01 mimic relationships and authors the arm collision APIs on the
mesh prims consumed by Newton, rather than their transform containers.

```bash
uv run python scripts/sysid/replay_flexiv_calibrated.py --model calibrated --headless --steps 100
uv run python scripts/sysid/replay_flexiv_calibrated.py --model nominal --headless --steps 100
```

Omit `--headless` to open Newton GL. Both commands use the same illustrative
80/8 joint hold controller at a 1 ms physics step with zero gravity and contacts
disabled, matching the original example. These gains are not the captured SRL
Cartesian gains. The native SRL option, its external build requirements and
the fit's provenance are documented in the asset's
[README](../../source/isaaclab_tasks/isaaclab_tasks/contrib/nist/assets/Flexiv/README.md).

The dynamics were identified on **063459** and transferred to **063867**;
transfer accuracy remains unvalidated. As with Franka's explicit replay model,
`FlexivSrlActuatorCfg.class_type` is intentionally unset: using that identified
plant in training requires the external controller lifecycle.

The separate `IsaacContrib-Factory-Variant-Flexiv` training task uses
`FLEXIV_RIZON4S_NEWTON_CFG`: implicit joint PD with gravity compensation, following
the existing Franka training controller. It does not select the calibrated SRL
plant. Its composition root is `contrib/nist/config/flexiv_factory_cfg.py`; GN01
grasp geometry lives with the other robot keypoints in `assembly_keypoints.py`.
The shared variant MDP, symmetry handling and seven reset categories are reused.

```bash
uv run isaaclab train --task IsaacContrib-Factory-Variant-Flexiv --rl_library rsl_rl
uv run isaaclab train --task IsaacContrib-Factory-Variant-Flexiv --rl_library rsl_rl presets=rate_limited_gripper
```
