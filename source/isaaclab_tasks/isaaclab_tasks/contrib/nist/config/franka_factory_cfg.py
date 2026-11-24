# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Franka Panda defaults and action presets for Factory tasks.

The Franka task binds these defaults without a ``presets=franka`` selector.
Action choices are declared together in :class:`RobotActionsCfg`.
"""

from __future__ import annotations

__all__: list[str] = []

from isaaclab.utils import configclass

from isaaclab_tasks.utils import PresetCfg, preset

from .. import mdp
from ..assembly_keypoints import PANDA_HAND
from ..factory_presets import (
    EndEffectorBodyCfg,
    GripperBodyNamesCfg,
    GripperGraspOffsetCfg,
    GripperJointNamesCfg,
    IKJointNamesCfg,
    JointEffortNamesCfg,
    RobotArticulationCfg,
    RobotCollisionBodyNamesCfg,
)
from ..robots.franka_nominal_cfg import FRANKA_PANDA_NEWTON_CFG, FRANKA_PANDA_PHYSX_CFG

EndEffectorBodyCfg.default = "panda_hand"
GripperJointNamesCfg.default = ["panda_finger.*"]
IKJointNamesCfg.default = ["panda_joint.*"]
GripperGraspOffsetCfg.default = PANDA_HAND.gripper_center_grasp_point
GripperBodyNamesCfg.default = "panda_(left|right)finger"
RobotCollisionBodyNamesCfg.default = "panda_link[2-7]|panda_hand|panda_(left|right)finger"
JointEffortNamesCfg.default = "(?!panda_joint7$|panda_finger_.*$).*"


RobotArticulationCfg.default = preset(
    default=FRANKA_PANDA_PHYSX_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot"),
    physx=FRANKA_PANDA_PHYSX_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot"),
    newton_mjwarp=FRANKA_PANDA_NEWTON_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot"),
)


FRANKA_ARM_SCALES = {
    "panda_joint1": 0.02,
    "panda_joint2": 0.02,
    "panda_joint3": 0.02,
    "panda_joint4": 0.02,
    "panda_joint5": 0.02,
    "panda_joint6": 0.02,
    "panda_joint7": 0.2,
}
FRANKA_ARM_LIMITS = {
    "panda_joint1": (-0.14, 0.14),
    "panda_joint2": (-0.14, 0.14),
    "panda_joint3": (-0.13, 0.13),
    "panda_joint4": (-0.11, 0.11),
    "panda_joint5": (-0.21, 0.21),
    "panda_joint6": (-0.33, 0.33),
    "panda_joint7": (-0.63, 0.63),
}


@configclass
class FrankaActionsCfg:
    arm_action = mdp.RelativeJointPositionActionCfg(
        asset_name="robot",
        joint_names=list(FRANKA_ARM_SCALES),
        preserve_order=True,
        scale=FRANKA_ARM_SCALES,
        use_zero_offset=True,
    )

    gripper_action = mdp.BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=["panda_finger.*"],
        open_command_expr={"panda_finger_.*": 0.04},
        close_command_expr={"panda_finger_.*": 0.0},
    )


@configclass
class RobotActionsCfg(PresetCfg):
    """Franka action choices; the rate-limited choice also bounds processed arm increments [rad]."""

    default = FrankaActionsCfg()
    rate_limited_gripper = default.replace(
        arm_action=default.arm_action.replace(
            clip=FRANKA_ARM_LIMITS,
        ),
        gripper_action=mdp.RateLimitedBinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=["panda_finger.*"],
            open_command_expr={"panda_finger_.*": 0.04},
            close_command_expr={"panda_finger_.*": 0.0},
            control_hz=1.0,
        ),
    )
