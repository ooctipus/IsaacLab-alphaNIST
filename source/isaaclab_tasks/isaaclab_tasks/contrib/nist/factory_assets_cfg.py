# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from pathlib import Path

from isaaclab_newton.sim.schemas import NewtonSDFCollisionCfg
from isaaclab_newton.sim.spawners.materials import NewtonMaterialCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.sim.spawners.materials import UsdPhysicsRigidBodyMaterialCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR

from isaaclab_tasks.utils import PresetCfg, preset

from .assembly_keypoints import NIST_BOARD_CFG

ASSET_DIR = f"{ISAACLAB_NUCLEUS_DIR}/Factory"
NIST_ASSET_DIR = Path(__file__).parent / "assets/NIST/calibrated"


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


GROUND_CFG = AssetBaseCfg(
    prim_path="/World/ground",
    spawn=sim_utils.GroundPlaneCfg(),
    init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.868)),
)

DOMELIGHT_CFG = AssetBaseCfg(
    prim_path="/World/DomeLight",
    spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=1500.0),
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
# Measured board top height above the table.
NIST_BOARD_TOP_HEIGHT = 0.0305
NISTBOARD_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/NistBoard",
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(Path(__file__).parent / "assets/NIST/Taskboard/nistboard_real2sim.usda"),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
        mesh_collision_props={"/collisions/plate": [NewtonSDFCollisionCfg(sdf_max_resolution=1024)]},
        scale=(1.0, 1.0, 1.0),
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
        make_uninstanceable=True,
    ),
    init_state=RigidObjectCfg.InitialStateCfg(
        pos=(0.65 - x, 0.0 - y, NIST_BOARD_TOP_HEIGHT - z), rot=(0.0, 1.0, 0.0, 0.0)
    ),
)

##
# Assembly Tools
##


BOLT_M16_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/BOLT_M16",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{NIST_ASSET_DIR}/bolt_m16.usd",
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
        usd_path=f"{NIST_ASSET_DIR}/nut_m16.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.029),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


BOLT_M12_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/BOLT_M12",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{NIST_ASSET_DIR}/bolt_m12.usd",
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
        usd_path=f"{NIST_ASSET_DIR}/nut_m12.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.015),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


BOLT_M8_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/BOLT_M8",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{NIST_ASSET_DIR}/bolt_m8.usd",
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
        usd_path=f"{NIST_ASSET_DIR}/nut_m8.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.004),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


BOLT_M4_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/BOLT_M4",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{NIST_ASSET_DIR}/bolt_m4.usd",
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
        usd_path=f"{NIST_ASSET_DIR}/nut_m4.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.0005),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)

HOLE_16MM_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/HOLE_16MM",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{NIST_ASSET_DIR}/round_hole_16mm.usd",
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
        usd_path=f"{NIST_ASSET_DIR}/round_peg_16mm.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.078),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


HOLE_12MM_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/HOLE_12MM",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{NIST_ASSET_DIR}/round_hole_12mm.usd",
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
        usd_path=f"{NIST_ASSET_DIR}/round_peg_12mm.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.044),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


HOLE_8MM_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/HOLE_8MM",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{NIST_ASSET_DIR}/round_hole_8mm.usd",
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
        usd_path=f"{NIST_ASSET_DIR}/round_peg_8mm.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.02),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


HOLE_4MM_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/HOLE_4MM",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{NIST_ASSET_DIR}/round_hole_4mm.usd",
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
        usd_path=f"{NIST_ASSET_DIR}/round_peg_4mm.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.005),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


RECTANGULAR_HOLE_16MM_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/RECTANGULAR_HOLE_16MM",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{NIST_ASSET_DIR}/rectangular_hole_16mm.usd",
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
        usd_path=f"{NIST_ASSET_DIR}/rectangular_peg_16mm.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.063),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


RECTANGULAR_HOLE_12MM_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/RECTANGULAR_HOLE_12MM",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{NIST_ASSET_DIR}/rectangular_hole_12mm.usd",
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
        usd_path=f"{NIST_ASSET_DIR}/rectangular_peg_12mm.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.037),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


RECTANGULAR_HOLE_8MM_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/RECTANGULAR_HOLE_8MM",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{NIST_ASSET_DIR}/rectangular_hole_8mm.usd",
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
        usd_path=f"{NIST_ASSET_DIR}/rectangular_peg_8mm.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.022),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


RECTANGULAR_HOLE_4MM_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/RECTANGULAR_HOLE_4MM",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{NIST_ASSET_DIR}/rectangular_hole_4mm.usd",
        rigid_props=ASSEMBLY_SOCKET_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
        collision_props=ASSEMBLY_SOCKET_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)

# The board plate renders the holes.
for _hole_cfg in (
    HOLE_4MM_CFG,
    HOLE_8MM_CFG,
    HOLE_12MM_CFG,
    HOLE_16MM_CFG,
    RECTANGULAR_HOLE_4MM_CFG,
    RECTANGULAR_HOLE_8MM_CFG,
    RECTANGULAR_HOLE_12MM_CFG,
    RECTANGULAR_HOLE_16MM_CFG,
):
    _hole_cfg.spawn.visible = False


RECTANGULAR_PEG_4MM_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/RECTANGULAR_PEG_4MM",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{NIST_ASSET_DIR}/rectangular_peg_4mm.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.006),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


LARGE_GEAR_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/LARGE_GEAR",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{NIST_ASSET_DIR}/gear_large.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.051),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


MEDIUM_GEAR_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/MEDIUM_GEAR",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{NIST_ASSET_DIR}/gear_medium.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.025),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


SMALL_GEAR_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/SMALL_GEAR",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{NIST_ASSET_DIR}/gear_small.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.005),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)

GEAR_BASE_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/GEAR_BASE",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{NIST_ASSET_DIR}/gear_base.usd",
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
        usd_path=f"{NIST_ASSET_DIR}/usb_a_plug.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.015),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)

USBA_SOCKET_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/USB_A_Socket",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{NIST_ASSET_DIR}/usb_a_socket.usd",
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
        usd_path=f"{NIST_ASSET_DIR}/waterproof_socket.usd",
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
        usd_path=f"{NIST_ASSET_DIR}/waterproof_plug.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.047),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


DSUB_SOCKET_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/D_SUB_SOCKET",
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(NIST_ASSET_DIR / "dsub_socket_real2sim.usd"),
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
        usd_path=str(NIST_ASSET_DIR / "dsub_plug_real2sim.usd"),
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.028),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


BNC_SOCKET_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/BNC_SOCKET",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{NIST_ASSET_DIR}/bnc_socket.usd",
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
        usd_path=f"{NIST_ASSET_DIR}/bnc_plug.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.008),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)


RJ45_SOCKET_CFG: RigidObjectCfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/RJ45_SOCKET",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{NIST_ASSET_DIR}/rj45_socket.usd",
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
        usd_path=f"{NIST_ASSET_DIR}/rj45_plug.usd",
        rigid_props=ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.006),
        collision_props=ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
        physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
    ),
)
