# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Compose the shared Factory variant MDP with the Rizon4s arm and GN01 gripper."""

from isaaclab.utils import configclass

from isaaclab_tasks.utils import PresetCfg, resolve_presets

from .. import mdp
from ..assembly_keypoints import GN01
from ..factory_presets import (
    EndEffectorBodyCfg,
    GripperBodyNamesCfg,
    GripperGraspOffsetCfg,
    GripperJointNamesCfg,
    GripperKinematicsCfg,
    IKJointNamesCfg,
    JointEffortNamesCfg,
    RobotCollisionBodyNamesCfg,
    RobotPointCloudBodyNamesCfg,
)
from ..factory_variant_env_cfg import FactoryVariantEnvCfg
from ..factory_variant_scene_cfg import FactoryVariantSceneCfg
from ..robots.flexiv_nominal_cfg import FLEXIV_ARM_JOINT_NAMES, FLEXIV_RIZON4S_NEWTON_CFG

FLEXIV_ARM_SCALES = {name: 0.2 if name == "joint7" else 0.02 for name in FLEXIV_ARM_JOINT_NAMES}
# Rated joint speed times the 40 ms policy period, in processed action units [rad].
FLEXIV_ARM_LIMITS = {
    **{f"joint{i}": (-2.094 * 0.04, 2.094 * 0.04) for i in (1, 2)},
    **{f"joint{i}": (-2.443 * 0.04, 2.443 * 0.04) for i in (3, 4)},
    **{f"joint{i}": (-4.887 * 0.04, 4.887 * 0.04) for i in (5, 6, 7)},
}


@configclass
class FlexivActionsCfg:
    arm_action = mdp.RelativeJointPositionActionCfg(
        asset_name="robot",
        joint_names=list(FLEXIV_ARM_SCALES),
        preserve_order=True,
        scale=FLEXIV_ARM_SCALES,
        use_zero_offset=True,
    )
    gripper_action = mdp.BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=["finger_joint"],
        open_command_expr={"finger_joint": 0.7854},
        close_command_expr={"finger_joint": -0.155},
    )


@configclass
class FlexivActionPresetsCfg(PresetCfg):
    """Flexiv arm increments and GN01 binary commands, with the same controller choices as Franka."""

    default = FlexivActionsCfg()
    rate_limited_gripper = default.replace(
        arm_action=default.arm_action.replace(clip=FLEXIV_ARM_LIMITS),
        gripper_action=mdp.RateLimitedBinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=["finger_joint"],
            open_command_expr={"finger_joint": 0.7854},
            close_command_expr={"finger_joint": -0.155},
            control_hz=1.0,
        ),
    )


@configclass
class FlexivFactoryVariantSceneCfg(FactoryVariantSceneCfg):
    robot = FLEXIV_RIZON4S_NEWTON_CFG


@configclass
class FlexivFactoryVariantEnvCfg(FactoryVariantEnvCfg):
    """Shared assembly MDP; only robot embodiment, actions and gripper geometry change."""

    scene: FlexivFactoryVariantSceneCfg = FlexivFactoryVariantSceneCfg()
    actions: FlexivActionPresetsCfg = FlexivActionPresetsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        # Bind this robot locally, including inactive diagnostic/reset alternatives.
        # Do not mutate shared preset defaults or consume training/renderer choices here.
        resolve_presets(
            self,
            bindings={
                EndEffectorBodyCfg: "flange",
                IKJointNamesCfg: list(FLEXIV_ARM_JOINT_NAMES),
                JointEffortNamesCfg: "joint[1-6]",
                GripperGraspOffsetCfg: GN01.gripper_center_grasp_point,
                GripperKinematicsCfg: GN01.joint_kinematics,
                GripperBodyNamesCfg: "(left|right)_finger_tip",
                GripperJointNamesCfg: [
                    "finger_joint",
                    "left_outer_finger_joint",
                    "left_inner_knuckle_joint",
                    "right_inner_knuckle_joint",
                    "right_outer_knuckle_joint",
                    "right_outer_finger_joint",
                ],
                RobotCollisionBodyNamesCfg: "link[2-7]|gripper_base|(left|right)_finger_tip",
                RobotPointCloudBodyNamesCfg: "base_link|link[1-7]|gripper_base|(left|right)_finger_tip",
            },
        )
