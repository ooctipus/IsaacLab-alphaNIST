# Rizon4s-063867 with GN01

`rizon4s_mr8424.usd` is the flattened, kinematically calibrated arm and GN01
assembly from [Isaac MR 8424](https://gitlab-master.nvidia.com/Isaac/isaac/-/merge_requests/8424),
commit `45b7a8173d0b8b7fa6587cbeb7c2ea0e3805dd28`. The original tool record
calls the gripper **Flexiv-GN01**; its USD prim is `/Rizon4s/Grav_gripper`.
All geometry is local. `rizon4s_gn01.usda` composes the right-side mimic chains
as equivalent direct relations to the primary finger drive for Newton's importer.
It also moves the arm's collision APIs from instanceable transform containers
onto their existing mesh children: Newton otherwise omits those arm colliders.
Mesh vertices, masses, joint frames and gripper drives are preserved.

Joint dynamics are declared beside the Franka models in
`contrib/nist/robots/flexiv_nominal_cfg.py` and `flexiv_nov19_calibrated_cfg.py`.
The USD does not duplicate the fitted coefficients. Loading this geometry alone
does not activate the identified plant. Select the standard articulation config
through [SysID replay](../../../../../../../scripts/sysid/README.md).

`IsaacContrib-Factory-Variant-Flexiv` selects the nominal joint-PD training
articulation, following the Franka task's controller convention. The shared
reset chain uses the GN01's measured jaw linkage and a grasp frame 195 mm along
the flange, centered between the pads, with its closing axis along local Y.
All six gripper linkage joints are initialized consistently before collision
acceptance. This training task does not activate the external SRL controller
or the transferred dynamics fit.

The GN01 training drive converts the Franka training hand's nominal linear
PD settings into rotary joint units using the 58 mm jaw lever near closure:
effort scales by length; stiffness, damping and reflected inertia by length
squared. The two fingers' total reflected inertia is distributed across the
six linked joints. This gives a 4.06 N·m effort limit, 1.1774 N·m/rad stiffness,
0.5887 N·m·s/rad damping and about 0.000112 kg·m² armature per joint. The generic
template's 200 N·m drive caused solver failures on close commands in this
assembly. These nominal settings are not a hardware fit. MuJoCo does not
enforce the requested joint velocity limit as a hard speed clamp. The
calibrated SRL replay retains its source gripper drives and fitted arm
coefficients.

## Native SRL exercise

From the repository root in the pinned Newton environment:

```bash
uv run python scripts/sysid/replay_flexiv_calibrated.py --model calibrated --headless --steps 2000 \
  --srl-library "$SRL_NATIVE_DIR/libplant_native_srl.so" \
  --srl-profile "$FLEXIV_PROFILE_DIR/profile.json" \
  --srl-urdf "$FLEXIV_PROFILE_DIR/rizon4s_063867_payload.urdf"
```

Build the CPU replay library using the **Build** instructions in the original
Isaac checkout's
`ros_ws/src/isaac_ros_manipulation/isaac_ros_manipulation_flexiv_pickup/docs/SIMULATION_ROBOT.md`.
It uses SRL 0.12.0 at revision `32c1bf5ae65b234e649fda4ede2b517d24755d2b`.
Keep `source-manifest.json` beside `libplant_native_srl.so` and make the native
dependencies available to the dynamic loader. Set `FLEXIV_PROFILE_DIR` to
`examples/srl_response/robot/rizon4s_063867` inside that source package.
These external controller binaries, profiles and URDF are not bundled here.

The adapter verifies the profile's URDF hash and pinned SRL revision. It sends
simulated joint state and TCP feedback, using the simulated flange and profile's
tool offset. At reset it checks the controller FK against simulation within
10 micrometers and 0.1 mrad. A synthetic 10 mm world-X excursion reports RMS
and peak TCP position error. `--srl-max-tcp-error-mm` enforces a caller-selected
peak tolerance. This exercises the controller; it is not held-out identification
validation or recorded-trajectory replay. Without SRL arguments the script runs
the original illustrative 80/8 joint hold controller instead.

## Fit provenance and scope

The November 19 effective joint dynamics fit used **Rizon4s-063459** and the
stock Rizon4s/Grav plant, then transferred those dynamics to this **063867**
kinematically calibrated assembly. Transfer accuracy is **unvalidated**.
Kinematics and link inertias have not been refit. The original capture ran with
firmware gravity/friction compensation enabled; replay retains its zero-gravity
approximation and does not introduce a different compensation controller.

The selected fit, `Nov19_kp1.5_kd0.8`, used 39 captures, 55 CMA-ES generations
and a position-only full-recording objective. Physics used a 1 ms MuJoCo Warp
implicitfast step with 10 solver iterations and four line-search iterations.
The source manifest contains no held-out metrics. Captured Cartesian stiffness,
damping ratios and nullspace gains are controller provenance, not replacement
joint PD gains. The passive plant equation remains:

```text
tau = command - bias - viscous*qdot - coulomb*tanh(qdot/smoothing)
      - load_stiffness*(q - load_reference)
```

Native Newton damping supplies the viscous term once, and native armature adds
reflected inertia. `flexiv_srl_residual_torque` supplies the other three losses
once per step. Solver dry friction is not a replacement for fitted smooth friction.
The gripper's coefficients were not fitted; its original geometry, drives and
mimic relations remain in use. These are effective compensated loads, not
independently measured motor parameters.

Original inputs and provenance retained from the source layer:

- Source branch `eshrestha/sysid`, commit `c3ecb0bcabed2ab9c817491f3ffa7eff357dcfd1`.
- Packaged flattened base SHA-256: `19f4f49fd22127bb3cb851d1d548646238b95a62afff55df75a6eb2322958831`.
- Stock plant SHA-256: `e1ab1815dad108cae462a28bc0cc4f378b49998f2b9954a1b9c0da31bcf6d840`.
- Original calibrated layer SHA-256: `b34f36029e96c866041f92be42477e0911a02028e54b11acef806d00164911e6`.
- Original identified-effects SHA-256: `73100c3f046c974bd3595b8635e421f9e13693c7b93954729e140f01a6ec1dd3`.
- Fit controller URDF `rizon4s_063459_cameras_payload.urdf` SHA-256: `0110cc5f0ff1687e9b0e1ae2c5a1a06bae0561df9eb88a73a0ef535dcc7f94cc`.
- Captured SRL revision: `21fc10d53b5a53d80f3ab5491c291eef6e6686eb`.
- Anchor Bench revision: `57dcf849094a2ecb8ff2f3eb6b2c074db9e7f79a`.
- Fit Newton revision: `1e5036c48ec92d44782dfe0f448dc25d64984b58`.
