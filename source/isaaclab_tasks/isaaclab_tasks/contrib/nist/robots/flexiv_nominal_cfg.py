# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Rizon4s/GN01 articulation and nominal SRL plant for AlphaNIST.

The packaged assembly has robot 063867's kinematic calibration. Nominal here
refers to joint dynamics; the identified 063459 dynamics live in the dated fit.
"""

from pathlib import Path

from isaaclab_newton.sim.spawners.materials import NewtonMaterialCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.sim.spawners.materials import UsdPhysicsRigidBodyMaterialCfg

from isaaclab_assets.robots.flexiv import FLEXIV_RIZON4S_GRAV_GRIPPER_CFG

from ..assembly_keypoints import GN01
from .flexiv_srl_actuator import FlexivSrlActuatorCfg

FLEXIV_ARM_JOINT_NAMES = tuple(f"joint{i}" for i in range(1, 8))
_JAW_LEVER = GN01.joint_kinematics.link_length
_GRIPPER_ARMATURE = 0.2 * _JAW_LEVER**2 / len(GN01.joint_kinematics.joint_multipliers)
FLEXIV_DEFAULT_STATE_CFG = ArticulationCfg.InitialStateCfg(
    joint_pos={
        "joint1": 0.6558923125267029,
        "joint2": -0.5541404485702515,
        "joint3": -0.9327046871185303,
        "joint4": 1.892462968826294,
        "joint5": 0.542621910572052,
        "joint6": 0.6192409992218018,
        "joint7": 1.0405675172805786,
    },
)

FLEXIV_RIZON4S_GN01_CFG = FLEXIV_RIZON4S_GRAV_GRIPPER_CFG.replace(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=FLEXIV_RIZON4S_GRAV_GRIPPER_CFG.spawn.replace(
        usd_path=str(Path(__file__).parents[1] / "assets/Flexiv/rizon4s_gn01.usda"),
    ),
    init_state=FLEXIV_DEFAULT_STATE_CFG,
)

FLEXIV_RIZON4S_NEWTON_CFG = FLEXIV_RIZON4S_GN01_CFG.replace(
    spawn=FLEXIV_RIZON4S_GN01_CFG.spawn.replace(
        activate_contact_sensors=True,
        rigid_props=sim_utils.MujocoRigidBodyPropertiesCfg(gravcomp=1.0),
        collision_props=sim_utils.CollisionPropertiesCfg(
            contact_offset=0.005,
            rest_offset=0.0,
            mesh_collision_property=sim_utils.NewtonMeshCollisionPropertiesCfg(mesh_approximation_name="convexHull"),
        ),
        physics_material=[
            UsdPhysicsRigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
            NewtonMaterialCfg(contact_stiffness=1.0e6, contact_damping=2000.0),
        ],
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={
            "joint1": 0.0,
            "joint2": -0.698,
            "joint3": 0.0,
            "joint4": 1.571,
            "joint5": 0.0,
            "joint6": 0.698,
            "joint7": 0.0,
            "finger_joint": 0.7854,
            "left_outer_finger_joint": -0.7854,
            "left_inner_knuckle_joint": 0.7854,
            "right_inner_knuckle_joint": 0.7854,
            "right_outer_knuckle_joint": 0.7854,
            "right_outer_finger_joint": -0.7854,
        }
    ),
    actuators={
        **FLEXIV_RIZON4S_GRAV_GRIPPER_CFG.actuators,
        # Match the Franka training hand's nominal linear PD at the closed-jaw
        # lever arm: effort scales by length, gains/inertia by length squared.
        # Distribute the two fingers' reflected inertia across six linked joints.
        # This is nominal training tuning, not an identified GN01 motor model.
        "gripper_drive": ImplicitActuatorCfg(
            joint_names_expr=["finger_joint"],
            joint_effort_limit=70.0 * _JAW_LEVER,
            joint_velocity_limit=0.6,
            stiffness=350.0 * _JAW_LEVER**2,
            damping=175.0 * _JAW_LEVER**2,
            friction=0.0,
            armature=_GRIPPER_ARMATURE,
        ),
        "gripper_passive": ImplicitActuatorCfg(
            joint_names_expr=[".*_knuckle_joint", ".*_outer_finger_joint"],
            joint_effort_limit=1.0,
            stiffness=0.0,
            damping=0.0,
            friction=0.0,
            armature=_GRIPPER_ARMATURE,
        ),
    },
)

# External SRL supplies the arm effort. Preserve the USD's gripper drives rather
# than borrowing joint gains from the generic implicit-control robot above.
FLEXIV_SRL_ACTUATORS_CFG = {
    "arm": FlexivSrlActuatorCfg(
        joint_names_expr=["joint[1-7]"],
        stiffness=0.0,
        damping=0.0,
        armature=0.0,
        viscous_friction=0.0,
        load_reference=FLEXIV_DEFAULT_STATE_CFG.joint_pos,
    ),
    "gripper": ImplicitActuatorCfg(joint_names_expr=["(?!joint[1-7]$).*"], stiffness=None, damping=None),
}

FLEXIV_RIZON4S_SRL_CFG = FLEXIV_RIZON4S_GN01_CFG.replace(actuators=FLEXIV_SRL_ACTUATORS_CFG)
