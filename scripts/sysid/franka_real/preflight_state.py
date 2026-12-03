#!/usr/bin/env python
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Read-only robot check: prints robot liveness, mode, joints, errors and gripper status as JSON.

robot_mode: 1 idle, 2 move, 3 guiding, 4 reflex, 5 user stopped.
"""

import argparse
import json
import time

import rospy
from franka_interface_msgs.msg import RobotState
from sensor_msgs.msg import JointState

p = argparse.ArgumentParser()
p.add_argument("--seconds", type=float, default=1.5)
a = p.parse_args()

rospy.init_node("sysid_preflight", anonymous=True, disable_signals=True)
msgs, grip = [], []
rospy.Subscriber("/robot_state_publisher_node_1/robot_state", RobotState, lambda m: msgs.append(m), queue_size=200)
rospy.Subscriber("/franka_gripper_1/joint_states", JointState, lambda m: grip.append(m), queue_size=10)
time.sleep(a.seconds)

out = {"messages": len(msgs), "gripper": len(grip) > 0}
if msgs:
    first, last = msgs[0], msgs[-1]
    errs = last.current_errors
    out.update(
        live=len(msgs) > 20 and last.robot_time > first.robot_time,
        robot_time_advance_s=last.robot_time - first.robot_time,
        robot_mode=int(last.robot_mode),
        q=list(last.q),
        errors=[f for f in errs.__slots__ if getattr(errs, f) is True],
    )
    if grip:
        out["gripper_width_m"] = float(sum(grip[-1].position[:2]))
else:
    out["live"] = False
print(json.dumps(out))
