#!/usr/bin/env python
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play one AlphaNIST sysid profile (Elena's CSV) on the Franka arm through frankapy's dynamic
joint-impedance skill, streaming every CSV row as a target with a message id.

Runs inside the frankapy container (ROS master on franka-thor). The control law on the robot is
the patched franka-interface ImpedanceControlSkill (K/D PD + Coriolis, safety_factor 1.0); its
1 kHz rows (q_target, tau_pd, tau_sent tagged with msg_id) are extracted afterwards by
thor_extract.py.

Writes to --out (new directory):
  sent.csv     msg_id, t_rel, t_wall_send, target q[7]       (one row per streamed target)
  state.csv    100 Hz robot_state from ROS (q, dq, tau_J, tau_ext_hat_filtered, m_load, m_total, robot_time)
  run.json     profile, split, CSV hash, gains, timing, outcome
"""

import argparse
import csv
import hashlib
import json
import os
import sys
import threading
import time

import numpy as np

JOINT_LOWER = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
JOINT_UPPER = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
K_GAINS = [600.0, 600.0, 600.0, 600.0, 250.0, 150.0, 100.0]
D_GAINS = [50.0, 50.0, 50.0, 50.0, 8.0, 7.0, 6.0]
MAX_PROFILE_SPEED = 0.65  # rad/s, from generate_franka_profiles.py
ABORT_TRACKING_ERR = 0.15  # rad, any joint, while streaming
ABORT_STATE_AGE = 0.25  # s without a fresh robot state while streaming
GOTO_SPEED = 0.15  # rad/s for the move to the profile's first row
HOME = [0.00871, -0.10368, -0.00794, -1.49139, -0.00083, 1.38774, 0.0]  # suite HOME (IsaacLab FRANKA_DEFAULT)


def load_profile(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    t = np.array([float(r["time_s"]) for r in rows])
    q = np.array([[float(r[f"panda_joint{i}"]) for i in range(1, 8)] for r in rows])
    fingers = np.array([[float(r["panda_finger_joint1"]), float(r["panda_finger_joint2"])] for r in rows])
    return t, q, fingers


MAX_STEP = 0.06  # rad, --step-test
GAIN_RANGE_K = (0.25, 2.0)  # x K_GAINS
GAIN_RANGE_D = (0.25, 3.0)  # x D_GAINS


def parse_gains(text, default, rng, name):
    if not text:
        return list(default)
    g = [float(v) for v in text.split(",")]
    if len(g) != 7:
        raise ValueError(f"--{name} needs 7 comma-separated values")
    ratio = np.array(g) / np.array(default)
    if np.any(ratio < rng[0]) or np.any(ratio > rng[1]):
        raise ValueError(f"--{name} {g} outside {rng[0]}..{rng[1]} x the default {default}")
    return g


def validate(t, q, fingers, task_replay=False, step_test=False):
    dt = np.diff(t)
    hz = 1.0 / np.median(dt)
    if np.max(np.abs(dt - 1.0 / hz)) > 1e-6:
        raise ValueError("profile is not uniformly sampled")
    if np.any(q < JOINT_LOWER + 0.05) or np.any(q > JOINT_UPPER - 0.05):
        raise ValueError("profile within 0.05 rad of a joint limit")
    speed = np.max(np.abs(np.diff(q, axis=0)) / dt[:, None])
    if step_test:
        jump = np.max(np.abs(np.diff(q, axis=0)))
        if jump > MAX_STEP + 1e-9:
            raise ValueError(f"step-test jump {jump:.3f} rad exceeds {MAX_STEP}")
        moving = np.flatnonzero(np.ptp(q, axis=0) > 1e-9)
        if len(moving) > 1:
            raise ValueError(f"step-test profile moves joints {moving + 1}; one at a time")
    elif speed > MAX_PROFILE_SPEED * 1.05 and not task_replay:
        raise ValueError(f"profile speed {speed:.3f} rad/s exceeds {MAX_PROFILE_SPEED}")
    if np.ptp(fingers) > 1e-9:
        raise ValueError("gripper motion in an arm profile; use the gripper bridge for gripper profiles")
    return hz, speed


class StateMonitor:
    """Latest robot state from ROS (100 Hz), recorded for live checks."""

    def __init__(self, rospy, topic):
        from franka_interface_msgs.msg import RobotState

        self.lock = threading.Lock()
        self.rows = []
        self.latest = None
        self.latest_recv = 0.0
        self.sub = rospy.Subscriber(topic, RobotState, self._cb, queue_size=10)

    def _cb(self, msg):
        now = time.time()
        q = np.array(msg.q)
        with self.lock:
            self.latest, self.latest_recv = q, time.monotonic()
            self.rows.append(
                (now, msg.robot_time, *msg.q, *msg.dq, *msg.tau_J, *msg.tau_ext_hat_filtered, msg.m_load, msg.m_total)
            )

    def get(self):
        with self.lock:
            return self.latest, self.latest_recv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--profile", required=True, help="profile CSV from generate_franka_profiles.py")
    p.add_argument("--split", default="", help="fit / heldout (recorded only)")
    p.add_argument("--out", required=True, help="new output directory")
    p.add_argument("--repeat", type=int, default=0)
    p.add_argument(
        "--goto-start", action="store_true", help=f"move to the first row at {GOTO_SPEED} rad/s if not already there"
    )
    p.add_argument(
        "--max-start-dev",
        type=float,
        default=0.02,
        help="rad; refuse to stream if further than this from the first row",
    )
    p.add_argument("--dry-run", action="store_true")
    p.add_argument(
        "--task-replay",
        action="store_true",
        help="policy-target replay: no profile speed limit and no tracking-error abort",
    )
    p.add_argument(
        "--ignore-virtual-walls",
        action="store_true",
        help="skip frankapy's workspace-wall check on the move to start (franka-interface still checks)",
    )
    p.add_argument(
        "--step-test",
        action="store_true",
        help=f"profile has target steps (one joint, each <= {MAX_STEP} rad) instead of a smooth trajectory",
    )
    p.add_argument("--k-gains", default="", help="7 comma-separated stiffnesses for this run (default K_GAINS)")
    p.add_argument("--d-gains", default="", help="7 comma-separated dampings for this run (default D_GAINS)")
    p.add_argument(
        "--via-home",
        action="store_true",
        help="go to HOME before the move to the first row, and back to HOME after a complete run",
    )
    a = p.parse_args()

    t, q, fingers = load_profile(a.profile)
    hz, speed = validate(t, q, fingers, a.task_replay, a.step_test)
    k_gains = parse_gains(a.k_gains, K_GAINS, GAIN_RANGE_K, "k-gains")
    d_gains = parse_gains(a.d_gains, D_GAINS, GAIN_RANGE_D, "d-gains")
    with open(a.profile, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    plan = {
        "profile": os.path.basename(a.profile),
        "rows": len(t),
        "hz": hz,
        "duration_s": float(t[-1]),
        "max_speed_rad_s": float(speed),
        "task_replay": a.task_replay,
        "ignore_virtual_walls": a.ignore_virtual_walls,
        "step_test": a.step_test,
        "k_gains": k_gains,
        "d_gains": d_gains,
        "start_q": q[0].tolist(),
        "finger_width_m": float(fingers[0].sum()),
    }
    print(json.dumps(plan))
    if a.dry_run:
        return
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists")
    os.makedirs(a.out)

    import rospy
    from franka_interface_msgs.msg import SensorDataGroup
    from frankapy import FrankaArm, SensorDataMessageType
    from frankapy import FrankaConstants as FC
    from frankapy.proto import JointPositionSensorMessage, ShouldTerminateSensorMessage
    from frankapy.proto_utils import make_sensor_group_msg, sensor_proto2ros_msg

    fa = FrankaArm()
    mon = StateMonitor(rospy, "/robot_state_publisher_node_1/robot_state")
    pub = rospy.Publisher(FC.DEFAULT_SENSOR_PUBLISHER_TOPIC, SensorDataGroup, queue_size=1000)

    meta = dict(
        plan,
        split=a.split,
        repeat=a.repeat,
        profile_sha256=sha,
        controller="franka-interface ImpedanceControlSkill + PassThroughJointTrajectoryGenerator "
        "+ JointImpedanceFeedbackController (sysid-logging patch, safety_factor 1.0)",
        payload="Franka Hand (Desk) + robot_extras.conf setLoad/torque_bias (see capture.json robot_extras_conf)",
        stream_hz=hz,
    )
    sent = []
    meta["max_tracking_err_rad"] = 0.0

    def terminate():
        msg = ShouldTerminateSensorMessage(timestamp=time.monotonic(), should_terminate=True)
        pub.publish(
            make_sensor_group_msg(
                termination_handler_sensor_msg=sensor_proto2ros_msg(msg, SensorDataMessageType.SHOULD_TERMINATE)
            )
        )

    try:
        # Gripper at the profile's width (Hand pose affects the arm's load slightly).
        width = float(fingers[0].sum())
        if abs(fa.get_gripper_width() - width) > 0.002:
            fa.goto_gripper(width, speed=0.04)
            time.sleep(0.5)

        def goto_slow(q_goal, label):
            d = float(np.max(np.abs(fa.get_joints() - np.asarray(q_goal))))
            if d > 0.01:
                dur = max(5.0, d / GOTO_SPEED)
                print(f"moving to {label} ({d:.3f} rad, {dur:.1f} s)", flush=True)
                fa.goto_joints(list(q_goal), duration=dur, ignore_virtual_walls=a.ignore_virtual_walls)

        if a.via_home:
            goto_slow(HOME, "HOME")
        q_now = fa.get_joints()
        dev = float(np.max(np.abs(q_now - q[0])))
        meta["start_deviation_rad"] = dev
        if dev > a.max_start_dev:
            if not a.goto_start:
                raise RuntimeError(f"{dev:.3f} rad from the profile start; rerun with --goto-start")
            dur = max(5.0, dev / GOTO_SPEED)
            print(f"moving to profile start ({dev:.3f} rad, {dur:.1f} s)", flush=True)
            fa.goto_joints(q[0].tolist(), duration=dur, ignore_virtual_walls=a.ignore_virtual_walls)
            dev = float(np.max(np.abs(fa.get_joints() - q[0])))
            meta["start_deviation_after_goto_rad"] = dev
            if dev > a.max_start_dev:
                raise RuntimeError(f"still {dev:.3f} rad from start after goto")

        deadline = time.monotonic() + 2.0
        while pub.get_num_connections() == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        if pub.get_num_connections() == 0:
            raise RuntimeError("no subscriber on the sensor topic")

        # Skill self-terminates at duration + buffer_time even if this process dies.
        fa.goto_joints(
            q[0].tolist(),
            duration=float(t[-1]) + 1.0,
            dynamic=True,
            buffer_time=2.0,
            k_gains=k_gains,
            d_gains=d_gains,
            ignore_virtual_walls=a.ignore_virtual_walls,
        )
        meta["skill_start_wall"] = time.time()
        time.sleep(0.2)

        period = 1.0 / hz
        t0 = time.monotonic()
        for i in range(len(t)):
            target_time = t0 + i * period
            while True:
                rem = target_time - time.monotonic()
                if rem <= 0:
                    break
                time.sleep(min(rem, 0.001) if rem > 0.002 else 0)
            now = time.monotonic()
            msg = JointPositionSensorMessage(id=i, timestamp=now - t0, joints=q[i].tolist())
            pub.publish(
                make_sensor_group_msg(
                    trajectory_generator_sensor_msg=sensor_proto2ros_msg(msg, SensorDataMessageType.JOINT_POSITION)
                )
            )
            sent.append((i, now - t0, time.time(), *q[i]))

            if i % 10 == 0:
                q_meas, recv = mon.get()
                if q_meas is None or now - recv > ABORT_STATE_AGE:
                    raise RuntimeError("robot state stale while streaming")
                err = float(np.max(np.abs(q_meas - q[i])))
                meta["max_tracking_err_rad"] = max(meta["max_tracking_err_rad"], err)
                if err > ABORT_TRACKING_ERR and not a.task_replay:
                    raise RuntimeError(f"tracking error {err:.3f} rad exceeds {ABORT_TRACKING_ERR}")
        time.sleep(0.5)  # hold the final target briefly (zero-order hold on the controller)
        terminate()
        fa.wait_for_skill()
        meta["result"] = "complete"
        if a.via_home:
            goto_slow(HOME, "HOME")
    except BaseException as exc:
        meta["result"] = f"aborted: {exc!r}"
        try:
            terminate()
            fa.stop_skill()
        finally:
            print(meta["result"], file=sys.stderr, flush=True)
            raise
    finally:
        meta["end_wall"] = time.time()
        meta["sent_count"] = len(sent)
        with open(os.path.join(a.out, "sent.csv"), "w") as f:
            w = csv.writer(f)
            w.writerow(["msg_id", "t_rel", "t_wall_send"] + [f"q_cmd_{j}" for j in range(7)])
            w.writerows(sent)
        with mon.lock:
            rows = list(mon.rows)
        with open(os.path.join(a.out, "state.csv"), "w") as f:
            w = csv.writer(f)
            w.writerow(
                ["t_wall", "robot_time"]
                + [f"q_{j}" for j in range(7)]
                + [f"dq_{j}" for j in range(7)]
                + [f"tau_J_{j}" for j in range(7)]
                + [f"tau_ext_{j}" for j in range(7)]
                + ["m_load", "m_total"]
            )
            w.writerows(rows)
        with open(os.path.join(a.out, "run.json"), "w") as f:
            json.dump(meta, f, indent=1)
        print(f"{meta.get('result')}: sent {len(sent)} targets", flush=True)


if __name__ == "__main__":
    main()
