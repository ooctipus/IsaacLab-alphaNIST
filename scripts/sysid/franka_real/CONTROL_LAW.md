# Franka control law during the real sysid captures

## Current controller (from 2026-11-30)

Each capture's `capture.json` records the gains and the control PC's `robot_extras.conf`.

| | s002 | From 2026-11-30 |
|---|---|---|
| `K` (N·m/rad) | 600, 600, 600, 600, 250, 150, 50 | 600, 600, 600, 600, 250, 150, **100** |
| `D` (N·m·s/rad) | 50, 50, 50, 50, 30, 25, 15 | 50, 50, 50, 50, **8, 7, 6** |
| PD law | `K e − D dq + c` | `D (clip((K/D) e, ±v_cap) − dq) + c + b` (= `K e − D dq + c + b` below the cap) |
| `v_cap` (rad/s) | none | 1.75 ×4, 2.1 ×3 (0.8× limits) |
| `b` (N·m) | none | −0.5665, 1.0629, −0.5095, −0.9260, −0.1338, 0.6143, 0.0634 |
| `setLoad` | none | 0.4723 kg at (−0.0164, 0.0140, −0.0569) m, flange frame |
| libfranka low-pass | 100 Hz (torque slew ≤ 386 N·m/s) | off (≤ 1000 N·m/s) |

`e = q_tgt − q`. Everything else is unchanged from the s002 law below. The patches (applied in order) and the conf are in
`franka_interface/`. Background: PR #58.

## s002 controller (2026-11-19 to 2026-11-30)

This is the controller that produced every arm recording in the `2026-11-19_s002` capture. A simulator
replay must apply the same law to the same targets for the fitted parameters to describe this robot.
Values are from the deployed source: franka-interface `c18b96e` plus
[`franka_interface/franka-interface-sysid-logging.patch`](franka_interface/franka-interface-sysid-logging.patch),
libfranka 0.9.2, and frankapy `4ba2872d`.

### Arm

#### Signal path, every 1 ms (libfranka control callback)

```
streamed target (200 Hz, msg_id-tagged)      zero-order hold, no interpolation
        |
        v
q_tgt(k) = latest JointPositionSensorMessage read this step   (PassThroughJointTrajectoryGenerator)
        |
        v
tau_pd = K (q_tgt - q) - D dq + c(q, dq)                       (JointImpedanceFeedbackController)
tau_pd = franka::limitRate(1000 Nm/s, tau_pd, tau_J_d)         (per joint, vs last commanded torque)
        |
        v
tau_sent = clamp(tau_pd, +-tau_max)                            (ImpedanceControlSkill safety clamp)
tau_sent = prev + clamp((tau_sent - prev)/dt, +-1000 Nm/s) dt
        |
        v
libfranka Robot::control(..., limit_rate=true, cutoff_frequency=100 Hz):
  tau = a tau_sent + (1 - a) tau_J_d,   a = dt / (dt + 1/(2 pi 100 Hz)) = 0.386 at dt = 1 ms
  tau = franka::limitRate(1000 Nm/s, tau, tau_J_d)
        |
        v
Franka firmware: adds gravity compensation g(q) for the configured end effector and tracks the
torque with its link-side torque sensors (internal; not modelled here, identify from the data)
```

| Symbol | Value | Notes |
|---|---|---|
| `K` | `[600, 600, 600, 600, 250, 150, 50]` N·m/rad | Same as the simulator `FRANKA_ACTUATORS_CFG` stiffness |
| `D` | `[50, 50, 50, 50, 30, 25, 15]` N·m·s/rad | Same as the simulator damping. The D term damps absolute velocity: there is no velocity feed-forward. |
| `c(q, dq)` | `franka::Model::coriolis(robot_state)` | Coriolis and centrifugal torque from Franka's model, including the configured end effector |
| `tau_max` | `[87, 87, 87, 87, 12, 12, 12]` N·m | `safety_factor = 1.0`. Upstream used 0.1 (8.7/1.2 N·m and 100 N·m/s); the capture patch raised it to Franka's limits to match the simulator effort limits. |
| Torque rate limit | 1000 N·m/s per joint (`kMaxTorqueRate`, 1000 − 1e-3) | Applied three times: in the controller, in the skill clamp, and inside libfranka |
| Low-pass | first order, 100 Hz cutoff (`kDefaultCutoffFrequency`) | Filters against the previous commanded torque `tau_J_d` |
| Control period | 1 ms nominal; gaps logged | 0.1–0.2 % of steps are 2–3 ms apart (lost packets; `control_command_success_rate` ≥ 0.86) |
| Target update | 200 Hz stream, zero-order hold | Each 1 ms step uses the newest message the controller could read. Targets superseded before a read are skipped; the applied target is logged per step. |

#### Gravity compensation and payload

Gravity is compensated in the Franka firmware, not by the PD law above. The firmware model includes
the end effector configured in Desk:

| Configured in Desk (compensated) | Value |
|---|---|
| Mass `m_ee` | 0.73 kg |
| Centre of mass `F_x_Cee` (flange frame) | (−0.01, 0.00, 0.03) m |
| Inertia `I_ee` | Logged per row in `robot_state_data` (`I_ee`) |

The configured mass matches the real Hand: the Hand with fingertips and screws weighs 721 g. The wrist
camera mount is **not** in the Desk configuration, so the PD loop holds its weight:

| Uncompensated payload: FMB D405 wrist mount + 2 RealSense D405 | Value |
|---|---|
| Mass | 0.176 kg (measured: 2 × 88 g halves; each D405 59 g, printed plastic 58 g in total) |
| Centre of mass (flange `panda_link8` frame) | (0, 0, 0.013) m: on the flange axis, 13 mm toward the Hand |
| Inertia about the CoM (link8 axes; y along the camera arms) | Ixx ≈ 1.8e-3, Iyy ≈ 5e-5, Izz ≈ 1.8e-3 kg·m² |
| Geometry | Cameras at (0, ±0.112, 0.018) m in link8. The mount plate adds 1.6 mm between the flange and the Hand. |

The mass is weighed. The centre of mass and inertia combine the weights with the
[FMB mount STEP](https://functional-manipulation-benchmark.github.io/files/index.html)
(volume 101 cm³; camera pockets located from their inner walls) and Intel's D405 dimensions. At
HOME this payload accounts for roughly 0.5–0.7 N·m of the steady J4 torque in the data. To reproduce
it in simulation, add the payload to the Hand body and compensate gravity only for the configured
0.73 kg.

Other effects that are present and not modelled: USB camera cables strapped to link 7 and hanging off
the wrist, which load J6/J7 depending on pose; and the firmware torque tracking.

#### Timing within one recording

1. frankapy `goto_joints` (Franka's internal position controller) moves to the profile's first row, if
   the arm is more than 0.02 rad away. The suite only needed this before the first profile.
2. The dynamic impedance skill starts at the current joints. Rows logged before the first streamed
   message have `msg_id = -1` and hold the starting pose. The first message arrives about 0.3 s
   later; a small step at that time is expected.
3. Every CSV row is published once, 5 ms apart, on a monotonic clock. The last target is held 0.5 s.
   Then a termination message ends the skill. The skill also self-terminates at
   `duration + 1 s + 2 s` if the player dies.

For a replay, use the recorded `q_target` at 1 kHz from `joined_1khz.npz`. It includes the hold before
the first message, the skipped messages and the controller's actual timing. Replaying the profile CSV
reproduces the intent, not the exact input.

## Gripper

### Control scheme

The Franka Hand is driven through `gripper_bridge`, a small C++ process on the control PC that owns the
Hand's libfranka connection (the Hand accepts only one connection).

| Interface | Behaviour |
|---|---|
| `~command` (`std_msgs/Int8`, 0 = open, 1 = close), published every policy step | A *change* is accepted at most once per `accept_period` (1.0 s). Repeats and early changes are ignored. |
| Open | `Gripper::move(width = 0.08 m, speed = 0.1 m/s)` |
| Close | `Gripper::grasp(width = 0, speed = 0.1 m/s, force = 20 N, epsilon_inner = 0.005 m, epsilon_outer = 0.08 m)`: closes until contact, then holds the force |
| Change while moving | `Gripper::stop()` runs on a separate thread, then the new command starts as soon as the old one returns. It does not queue. |
| `~move` (`[width, speed]`, sysid only) | An explicit move accepted immediately, with the same stop-then-switch rule. The gripper sysid profiles use this input. |
| State | `~state` at 25 Hz: last accepted command, time since accepted, phase (idle, executing or stopping), width, `is_grasped`. `joint_states` carries each fresh Hand reading. |

### Why this law

Measured on this Hand (`probes/gripper_probe.py`, `probes/gripper_latency.cpp`, bridge tests):

| Measurement | Result |
|---|---|
| A new `move` sent while one is running | **Queued**: the first command ran to completion (to 0 mm) before the second started |
| `stop()` then new `move` | About 0.5–0.7 s for the fingers to stop. They reverse about 1 s after the decision. |
| Command → fingers moving | 186–285 ms through libfranka directly; 215–451 ms through the ROS action node; 249–393 ms through the bridge |
| Speed | Tracks the command: 0.020 / 0.05 / 0.095 m/s for commands of 0.02 / 0.05 / 0.1 m/s |
| Full 80 mm stroke at 0.1 m/s | About 1.45 s from command to done |
| State rate | About 27 fresh readings per second (36 ms median spacing) |
| Interface | Commands only: move, grasp, stop, homing. There is no streaming or servo mode. |

Consequences for the design:

1. **The policy must not block on the gripper.** Blocking calls stall for up to about 4 s, so the
   policy publishes its desired state at its own fixed rate and the bridge executes asynchronously.
2. **Changes faster than about 1 Hz cannot be realised.** A stop costs about 0.5–0.7 s and a reversal
   about 1 s. The 1 s acceptance period matches what the hardware can do and the simulator's
   `rate_limited_gripper` preset (`control_hz = 1.0`).
3. **Stop-then-switch instead of queueing** makes the response to a new command independent of where
   the previous one was.
4. **Close is a force-limited grasp.** `move(0)` onto a part stalls and reports an error. The
   simulator's close is a position target with an effort cap (70 N), so the bridge mirrors it with a
   force cap.

### Simulator model to match

Use the same acceptance rule and observations. Model the fingers as: start delay U(0.25, 0.40) s →
motion at the commanded speed (0.1 m/s) → settle. A change during motion costs a stop (0.3–0.45 s
after `stop()` is sent) plus a fresh start delay. Close is a grasp with a 20 N cap. The gripper sysid
recordings (`gripper/`) give the per-command timing to fit these values.
