# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from pathlib import Path

from isaaclab_newton.sim.spawners.materials import NewtonMaterialCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.sim.spawners.materials import UsdPhysicsRigidBodyMaterialCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR

from isaaclab_tasks.utils import PresetCfg, preset

from .assembly_keypoints import NIST_BOARD_CFG

ASSET_DIR = f"{ISAACLAB_NUCLEUS_DIR}/Factory"


ASSEMBLY_SOCKET_RIGID_BODY_PROPS_CFG = sim_utils.RigidBodyPropertiesCfg(
    kinematic_enabled=True,
    solver_position_iteration_count=192,
    solver_velocity_iteration_count=1,
)

ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG = sim_utils.RigidBodyPropertiesCfg(
    solver_position_iteration_count=192,
    solver_velocity_iteration_count=1,
)


@configclass
class _SocketCollisionPropsCfg(PresetCfg):
    """Backend-aware collision props for assembly sockets (bolts, holes, bases)."""

    default = sim_utils.CollisionPropertiesCfg(contact_offset=0.0025, rest_offset=0.0)
    newton_mjwarp = sim_utils.NewtonSDFCollisionPropertiesCfg(
        rest_offset=0.0,
        contact_gap=0.005,
        sdf_max_resolution=256,
        sdf_narrow_band_inner=-0.005,
        sdf_narrow_band_outer=0.005,
    )
    physx = default


@configclass
class _PlugCollisionPropsCfg(PresetCfg):
    """Backend-aware collision props for assembly plugs (nuts, pegs, gears)."""

    default = sim_utils.CollisionPropertiesCfg(contact_offset=0.0025, rest_offset=0.0)
    newton_mjwarp = sim_utils.NewtonSDFCollisionPropertiesCfg(
        contact_offset=0.0025,
        rest_offset=0.0,
        contact_gap=0.005,
        sdf_max_resolution=256,
        sdf_narrow_band_inner=-0.005,
        sdf_narrow_band_outer=0.005,
    )
    physx = default


ASSEMBLY_SOCKET_COLLISION_PROPS_CFG = _SocketCollisionPropsCfg()

ASSEMBLY_PLUG_COLLISION_PROPS_CFG = _PlugCollisionPropsCfg()

# Newton-only stiff contact material for the assembly pair. Raising stiffness globally
# (default_shape_cfg) makes the grasped-nut-vs-gripper contact explode on banked reset
# states (the reset acceptance gate cannot see the closed-finger pose); scoping ke/kd to
# the nut/bolt shapes keeps threading stiff while robot/board/table contacts stay soft.
# newton:contactStiffness/Damping map to shape ke/kd -> geom_solref = (2/kd, (kd/2)/sqrt(ke)).
# MuJoCo's REFSAFE clamps the time constant to >= 2*dt, so a solver rate implies a
# stiffness ceiling: kd <= solver_hz, and critical damping is ke = (kd/2)^2. At the
# 800 Hz solver below that is kd=800, ke=1.6e5. Asking for more does not buy a stiffer
# contact, only a silently clamped one. Screened against nut-through-thread on m16,
# m12 and m8 under a 50 N press: worst penetration 0.14 of a thread pitch.
# The friction fragment is REQUIRED: binding a material that authors no physics:*Friction
# resolves the shape's friction to 0, and mu=0 contacts with condim=3 zero the pyramidal
# row invweight -> efc_D is floored to 1/MJ_MINVAL (~1e15) -> the float32 Newton-solver
# Hessian degenerates -> NaN on contact-rich states (seated insertion; mjwarp warns
# "friction[0] < MJ_MINMU with condim=3 may cause NaN" at model build).
ASSEMBLY_CONTACT_MATERIAL_CFG = preset(
    default=None,
    newton_mjwarp=[
        UsdPhysicsRigidBodyMaterialCfg(static_friction=0.75, dynamic_friction=0.75),
        NewtonMaterialCfg(contact_stiffness=1.6e5, contact_damping=800.0),
    ],
)

# Newton-only stiff contact material for the ROBOT colliders. Same friction-fragment
# requirement as above (stiffness-only binding would zero mu). Friction 1.0 matches the
# robot USD's authored value; the robot_material startup event overrides it at init.
# (1e6, 2000) -> solref (1e-3, 1.0), damping-matched.
ROBOT_CONTACT_MATERIAL_CFG = preset(
    default=None,
    newton_mjwarp=[
        UsdPhysicsRigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
        NewtonMaterialCfg(contact_stiffness=1.0e6, contact_damping=2000.0),
    ],
)

GROUND_CFG = AssetBaseCfg(
    prim_path="/World/ground",
    spawn=sim_utils.GroundPlaneCfg(),
    init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.868)),
)

DOMELIGHT_CFG = AssetBaseCfg(
    prim_path="/World/DomeLight",
    spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=1500.0),
)


FRANKA_ACTUATORS_CFG = {
    # inspired by libfranka's joint_impedance_control.cpp
    "panda_arm": ImplicitActuatorCfg(
        joint_names_expr=["panda_joint[1-7]"],
        joint_effort_limit={"panda_joint[1-4]": 87.0, "panda_joint[5-7]": 12.0},
        actuator_velocity_limit={"panda_joint[1-4]": 2.175, "panda_joint[5-7]": 2.61},
        joint_velocity_limit={"panda_joint[1-4]": 20.0, "panda_joint[5-7]": 25.0},
        stiffness={
            "panda_joint[1-4]": 600.0,
            "panda_joint5": 250.0,
            "panda_joint6": 150.0,
            "panda_joint7": 50.0,
        },
        damping={
            "panda_joint[1-4]": 50.0,
            "panda_joint5": 30.0,
            "panda_joint6": 25.0,
            "panda_joint7": 15.0,
        },
        armature={
            "panda_joint[1-2]": 0.6057,
            "panda_joint[3-4]": 0.4625,
            "panda_joint[5-7]": 0.2055,
        },
    ),
    "panda_hand": ImplicitActuatorCfg(
        joint_names_expr=["panda_finger_joint1"],
        joint_effort_limit=70.0,
        actuator_velocity_limit=0.2,
        joint_velocity_limit=2.0,
        stiffness=350.0,
        damping=175.0,
        armature=0.1,
    ),
    "panda_finger2_passive": ImplicitActuatorCfg(
        joint_names_expr=["panda_finger_joint2"],
        joint_effort_limit=1.0,
        actuator_velocity_limit=0.2,
        joint_velocity_limit=2.0,
        stiffness=0.0,
        damping=0.0,
        armature=0.1,
    ),
}

FRANKA_DEFAULT_STATE_CFG = ArticulationCfg.InitialStateCfg(
    joint_pos={
        "panda_joint1": 0.00871,
        "panda_joint2": -0.10368,
        "panda_joint3": -0.00794,
        "panda_joint4": -1.49139,
        "panda_joint5": -0.00083,
        "panda_joint6": 1.38774,
        "panda_joint7": 0.0,
        "panda_finger_joint2": 0.04,
    },
    pos=(0.0, 0.0, 0.0),
    rot=(0.0, 0.0, 0.0, 1.0),
)

FRANKA_PANDA_PHYSX_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Robots/FrankaEmika/franka_panda.usda",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=True,
            solver_position_iteration_count=192,
            solver_velocity_iteration_count=1,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=192,
            solver_velocity_iteration_count=1,
        ),
        collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.005, rest_offset=0.0),
    ),
    init_state=FRANKA_DEFAULT_STATE_CFG,
    actuators=FRANKA_ACTUATORS_CFG,
)


def franka_newton_usd_path():
    """Newton Franka USD; ``presets=fmb_d405_wrist`` adds the real robot's D405 wrist mount."""
    return preset(
        default=str(Path(__file__).parent / "assets/FrankaEmika/franka_panda_alphanist.usda"),
        fmb_d405_wrist=str(Path(__file__).parent / "assets/FrankaEmika/franka_panda_alphanist_fmb_d405.usda"),
    )


FRANKA_PANDA_NEWTON_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=franka_newton_usd_path(),
        activate_contact_sensors=True,
        # Newton/MuJoCo: leave gravity ON and compensate it per-body via mjc:gravcomp,
        # instead of PhysX's disable_gravity hack. gravcomp=1.0 = full compensation.
        rigid_props=sim_utils.MujocoRigidBodyPropertiesCfg(gravcomp=1.0),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=False),
        collision_props=sim_utils.CollisionPropertiesCfg(
            contact_offset=0.005,
            rest_offset=0.0,
            mesh_collision_property=sim_utils.NewtonMeshCollisionPropertiesCfg(mesh_approximation_name="convexHull"),
        ),
        physics_material=ROBOT_CONTACT_MATERIAL_CFG,
        joint_drive_props=sim_utils.JointDrivePropertiesCfg(ensure_drives_exist=True),
    ),
    init_state=FRANKA_DEFAULT_STATE_CFG,
    actuators=FRANKA_ACTUATORS_CFG,
)

# Table
TABLE_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Table",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/Mounts/UWPatVention/pat_vention.usd",
        rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.4, 0.0, -0.868), rot=(0.0, 0.0, -0.70711, 0.70711)),
)

x, y, z = NIST_BOARD_CFG.nist_board_center.pos
# NIST Board
NISTBOARD_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/NistBoard",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/Taskboard/nistboard.usd",
        rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
        scale=(1.0, 1.0, 1.0),
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
        make_uninstanceable=True,
    ),
    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.65 - x, 0.0 - y, 0.0206 - z), rot=(0.0, 1.0, 0.0, 0.0)),
)

##
# Assembly Tools
##


BOLT_M16_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/BOLT_M16",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/bolt_m16.usd",
        rigid_props=ASSEMBLY_SOCKET_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
        collision_props=ASSEMBLY_SOCKET_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


NUT_M16_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/NUT_M16",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/nut_m16.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.03),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


BOLT_M12_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/BOLT_M12",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/bolt_m12.usd",
        rigid_props=ASSEMBLY_SOCKET_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
        collision_props=ASSEMBLY_SOCKET_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


NUT_M12_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/NUT_M12",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/nut_m12.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.03),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


BOLT_M8_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/BOLT_M8",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/bolt_m8.usd",
        rigid_props=ASSEMBLY_SOCKET_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
        collision_props=ASSEMBLY_SOCKET_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


NUT_M8_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/NUT_M8",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/nut_m8.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.03),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


BOLT_M4_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/BOLT_M4",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/bolt_m4.usd",
        rigid_props=ASSEMBLY_SOCKET_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
        collision_props=ASSEMBLY_SOCKET_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


NUT_M4_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/NUT_M4",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/nut_m4.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.03),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)

HOLE_16MM_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/HOLE_16MM",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/round_hole_16mm.usd",
        rigid_props=ASSEMBLY_SOCKET_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
        collision_props=ASSEMBLY_SOCKET_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


ROD_16MM_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/ROD_16MM",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/round_peg_16mm.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.019),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


HOLE_12MM_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/HOLE_12MM",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/round_hole_12mm.usd",
        rigid_props=ASSEMBLY_SOCKET_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
        collision_props=ASSEMBLY_SOCKET_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


ROD_12MM_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/ROD_12MM",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/round_peg_12mm.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.019),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


HOLE_8MM_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/HOLE_8MM",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/round_hole_8mm.usd",
        rigid_props=ASSEMBLY_SOCKET_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
        collision_props=ASSEMBLY_SOCKET_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


ROD_8MM_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/ROD_8MM",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/round_peg_8mm.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.019),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


HOLE_4MM_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/HOLE_4MM",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/round_hole_4mm.usd",
        rigid_props=ASSEMBLY_SOCKET_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
        collision_props=ASSEMBLY_SOCKET_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


ROD_4MM_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/ROD_4MM",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/round_peg_4mm.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.019),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


RECTANGULAR_HOLE_16MM_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/RECTANGULAR_HOLE_16MM",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/rectangular_hole_16mm.usd",
        rigid_props=ASSEMBLY_SOCKET_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
        collision_props=ASSEMBLY_SOCKET_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


RECTANGULAR_PEG_16MM_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/RECTANGULAR_PEG_16MM",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/rectangular_peg_16mm.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.019),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


RECTANGULAR_HOLE_12MM_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/RECTANGULAR_HOLE_12MM",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/rectangular_hole_12mm.usd",
        rigid_props=ASSEMBLY_SOCKET_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
        collision_props=ASSEMBLY_SOCKET_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


RECTANGULAR_PEG_12MM_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/RECTANGULAR_PEG_12MM",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/rectangular_peg_12mm.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.019),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


RECTANGULAR_HOLE_8MM_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/RECTANGULAR_HOLE_8MM",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/rectangular_hole_8mm.usd",
        rigid_props=ASSEMBLY_SOCKET_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
        collision_props=ASSEMBLY_SOCKET_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


RECTANGULAR_PEG_8MM_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/RECTANGULAR_PEG_8MM",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/rectangular_peg_8mm.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.019),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


RECTANGULAR_HOLE_4MM_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/RECTANGULAR_HOLE_4MM",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/rectangular_hole_4mm.usd",
        rigid_props=ASSEMBLY_SOCKET_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
        collision_props=ASSEMBLY_SOCKET_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


RECTANGULAR_PEG_4MM_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/RECTANGULAR_PEG_4MM",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/rectangular_peg_4mm.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.019),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


LARGE_GEAR_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/LARGE_GEAR",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/gear_large.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.019),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


MEDIUM_GEAR_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/MEDIUM_GEAR",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/gear_medium.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.012),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


SMALL_GEAR_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/SMALL_GEAR",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/gear_small.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.019),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)

GEAR_BASE_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/GEAR_BASE",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/gear_base.usd",
        rigid_props=ASSEMBLY_SOCKET_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
        collision_props=ASSEMBLY_SOCKET_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


USBA_PLUG_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/USB_A_PLUG",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/usb_a_plug.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)

USBA_SOCKET_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/USB_A_Socket",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/usb_a_socket.usd",
        rigid_props=ASSEMBLY_SOCKET_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.012),
        collision_props=ASSEMBLY_SOCKET_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


WATERPROOF_SOCKET_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/WATERPROOF_SOCKET",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/waterproof_socket.usd",
        rigid_props=ASSEMBLY_SOCKET_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
        collision_props=ASSEMBLY_SOCKET_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)

WATERPROOF_PLUG_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/WATERPROOF_PLUG",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/waterproof_plug.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


DSUB_SOCKET_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/D_SUB_SOCKET",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/dsub_socket.usd",
        rigid_props=ASSEMBLY_SOCKET_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
        collision_props=ASSEMBLY_SOCKET_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


DSUB_PLUG_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/D_SUB_PLUG",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/dsub_plug.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.005),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


BNC_SOCKET_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/BNC_SOCKET",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/bnc_socket.usd",
        rigid_props=ASSEMBLY_SOCKET_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
        collision_props=ASSEMBLY_SOCKET_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


BNC_PLUG_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/BNC_PLUG",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/bnc_plug.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


RJ45_SOCKET_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/RJ45_SOCKET",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/rj45_socket.usd",
        rigid_props=ASSEMBLY_SOCKET_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
        collision_props=ASSEMBLY_SOCKET_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


RJ45_PLUG_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/RJ45_PLUG",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/NIST/rj45_plug.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)
