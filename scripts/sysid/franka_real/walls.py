# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Franka forward kinematics and franka-interface's virtual-wall check (negative clearance = wall stop)."""

import numpy as np

HOME = np.array([0.00871, -0.10368, -0.00794, -1.49139, -0.00083, 1.38774, 0.0])  # suite HOME

PLANES = [
    ((1, 0, 0), 0.75),
    ((0, 1, 0), 0.47),
    ((0, 1, 0), -0.47),
    ((0, 0, 1), -0.015),
    ((0, 0, 1), 1.25),
    ((1, 0, 0), -0.46),
]
PLANE_NAMES = ["front x=+0.75", "side y=+0.47", "side y=-0.47", "bottom z=-0.015", "top z=1.25", "back x=-0.46"]
THRESHOLDS = np.array([0.11, 0.11, 0.08, 0.08, 0.07, 0.07, 0.1])  # panda_link2..link7, flange

# Craig DH (a, d, alpha); frames 1..8 equal URDF panda_link1..panda_link8
_DH = [
    (0, 0.333, 0),
    (0, 0, -np.pi / 2),
    (0, 0.316, np.pi / 2),
    (0.0825, 0, np.pi / 2),
    (-0.0825, 0.384, -np.pi / 2),
    (0, 0, np.pi / 2),
    (0.088, 0, np.pi / 2),
    (0, 0.107, 0),
]
FINGERTIP = 0.1034  # m along the flange z axis (Franka Hand finger origin + pad)


def link_frames(q):
    """4x4 base->panda_link1..link8 transforms (index 0..7)."""
    T, out = np.eye(4), []
    for i, (a, d, alpha) in enumerate(_DH):
        th = q[i] if i < 7 else 0.0
        ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(th), np.sin(th)
        A = np.array([[1, 0, 0, a], [0, ca, -sa, 0], [0, sa, ca, 0], [0, 0, 0, 1.0]])
        B = np.array([[ct, -st, 0, 0], [st, ct, 0, 0], [0, 0, 1, d], [0, 0, 0, 1.0]])
        T = T @ A @ B
        out.append(T.copy())
    return out


def wall_clearance(q):
    """(smallest |distance| - threshold [m], description) over frames link2..flange and the six planes."""
    frames = link_frames(q)
    best = (np.inf, "")
    for k in range(7):
        p = frames[k + 1][:3, 3]
        for (n, off), name in zip(PLANES, PLANE_NAMES):
            c = abs(np.dot(n, p) - off) - THRESHOLDS[k]
            if c < best[0]:
                best = (c, f"frame {k + 1} vs {name}")
    return best


def fingertip_position(q):
    T = link_frames(q)[7]
    return T[:3, 3] + T[:3, :3] @ np.array([0, 0, FINGERTIP])
