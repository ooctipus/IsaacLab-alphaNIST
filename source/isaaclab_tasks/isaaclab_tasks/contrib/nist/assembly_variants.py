# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Assembly pairs and their reset geometry."""

from __future__ import annotations

from dataclasses import dataclass

from isaaclab.assets import RigidObjectCfg

from . import assembly_keypoints as keypoints
from . import factory_assets_cfg as assets
from .assembly_keypoints import NIST_BOARD_CFG, KeyPointCfg, Offset, SymmetryOffsets
from .assembly_profile_cfg import AssemblyProfileCfg
from .factory_presets import (
    GRASPED_POSE_RANGE,
    GRASPED_POSE_RANGE_CENTERED,
    FactoryAssemblyProfileCfg,
    FixedAssetTipCfg,
    HeldAssetAlignOffsetCfg,
    HeldAssetGraspDiameterCfg,
    HeldAssetGraspMiddleCfg,
    HeldAssetGraspPointCfg,
)


@dataclass(frozen=True, slots=True)
class AssemblyVariant:
    """One fixed/held asset pair and all geometry coupled to it."""

    name: str
    fixed_asset: RigidObjectCfg
    held_asset: RigidObjectCfg
    board_offset: Offset
    fixed_tip: Offset
    held_align: Offset
    insertion_keypoint: KeyPointCfg
    seating_face_height: float | None
    held_grasp_point: Offset
    held_grasp_middle: Offset
    held_grasp_diameter: float
    profile: AssemblyProfileCfg
    grasped_pose_range: dict[str, tuple[float, float]]
    grasped_pose_range_centered: dict[str, tuple[float, float]]
    success_axes: tuple[str, ...]
    """Coordinates checked for success, declared explicitly by each fixed/held asset pair."""

    keyed_entry: bool = False
    """Whether insertion requires one of the authored entry yaws."""

    def __post_init__(self) -> None:
        if not set(self.success_axes) <= {"x", "y", "z", "roll", "pitch", "yaw"}:
            raise ValueError(f"Unknown success axes for {self.name}: {self.success_axes}")


_FIXED_TIPS = FixedAssetTipCfg()
_HELD_ALIGN_OFFSETS = HeldAssetAlignOffsetCfg()
_HELD_GRASP_POINTS = HeldAssetGraspPointCfg()
_HELD_GRASP_MIDDLES = HeldAssetGraspMiddleCfg()
_HELD_GRASP_DIAMETERS = HeldAssetGraspDiameterCfg()
_PROFILES = FactoryAssemblyProfileCfg()


def _make_variant(
    name: str,
    fixed_asset: RigidObjectCfg,
    held_asset: RigidObjectCfg,
    board_offset: Offset,
    symmetry: KeyPointCfg | SymmetryOffsets | None = None,
    face_height: float | None = None,
    *,
    success_axes: tuple[str, ...],
    keyed_entry: bool = False,
) -> AssemblyVariant:
    alignment = getattr(_HELD_ALIGN_OFFSETS, name)
    insertion = alignment if face_height is None else alignment.replace(pos=(*alignment.pos[:2], face_height))
    grasp = getattr(_HELD_GRASP_POINTS, name)
    grasp_diameter = getattr(_HELD_GRASP_DIAMETERS, name)
    if isinstance(symmetry, KeyPointCfg):
        keypoint = symmetry.replace(frame_radius=grasp_diameter / 2)
    else:
        keypoint = KeyPointCfg(
            offsets=(insertion if symmetry is None else symmetry.replace(offset=insertion),),
            frame_radius=grasp_diameter / 2,
        )
    return AssemblyVariant(
        name=name,
        fixed_asset=fixed_asset,
        held_asset=held_asset,
        board_offset=board_offset,
        fixed_tip=getattr(_FIXED_TIPS, name),
        held_align=alignment,
        insertion_keypoint=keypoint,
        seating_face_height=face_height,
        held_grasp_point=grasp,
        held_grasp_middle=getattr(_HELD_GRASP_MIDDLES, name),
        held_grasp_diameter=grasp_diameter,
        profile=getattr(_PROFILES, name),
        grasped_pose_range=getattr(GRASPED_POSE_RANGE, name),
        grasped_pose_range_centered=getattr(GRASPED_POSE_RANGE_CENTERED, name),
        success_axes=success_axes,
        keyed_entry=keyed_entry,
    )


ASSEMBLY_VARIANTS = (
    # M4 is disabled while its contact tunneling remains unresolved.
    # _make_variant(
    #     "nut_thread_m4",
    #     assets.BOLT_M4_CFG,
    #     assets.NUT_M4_CFG,
    #     NIST_BOARD_CFG.bolt_m4,
    #     keypoints.NUT_M4.symmetry,
    #     keypoints.NUT_M4.collision_face_heights[0],
    #     success_axes=("x", "y", "z", "roll", "pitch"),
    # ),
    _make_variant(
        "nut_thread_m8",
        assets.BOLT_M8_CFG,
        assets.NUT_M8_CFG,
        NIST_BOARD_CFG.bolt_m8,
        keypoints.NUT_M8.symmetry,
        keypoints.NUT_M8.collision_face_heights[0],
        success_axes=("x", "y", "z", "roll", "pitch"),
    ),
    _make_variant(
        "nut_thread_m12",
        assets.BOLT_M12_CFG,
        assets.NUT_M12_CFG,
        NIST_BOARD_CFG.bolt_m12,
        keypoints.NUT_M12.symmetry,
        keypoints.NUT_M12.collision_face_heights[0],
        success_axes=("x", "y", "z", "roll", "pitch"),
    ),
    _make_variant(
        "nut_thread_m16",
        assets.BOLT_M16_CFG,
        assets.NUT_M16_CFG,
        NIST_BOARD_CFG.bolt_m16,
        keypoints.NUT_M16.symmetry,
        keypoints.NUT_M16.collision_face_heights[0],
        success_axes=("x", "y", "z", "roll", "pitch"),
    ),
    _make_variant(
        "gear_mesh_small",
        assets.GEAR_BASE_CFG,
        assets.SMALL_GEAR_CFG,
        NIST_BOARD_CFG.gear_base,
        keypoints.SMALL_GEAR.symmetry,
        success_axes=("x", "y", "z", "roll", "pitch", "yaw"),
    ),
    _make_variant(
        "gear_mesh_medium",
        assets.GEAR_BASE_CFG,
        assets.MEDIUM_GEAR_CFG,
        NIST_BOARD_CFG.gear_base,
        keypoints.MEDIUM_GEAR.symmetry,
        success_axes=("x", "y", "z", "roll", "pitch", "yaw"),
    ),
    _make_variant(
        "gear_mesh_large",
        assets.GEAR_BASE_CFG,
        assets.LARGE_GEAR_CFG,
        NIST_BOARD_CFG.gear_base,
        keypoints.LARGE_GEAR.symmetry,
        success_axes=("x", "y", "z", "roll", "pitch", "yaw"),
    ),
    _make_variant(
        "rod_insert_4mm",
        assets.HOLE_4MM_CFG,
        assets.ROD_4MM_CFG,
        NIST_BOARD_CFG.hole_4mm,
        keypoints.ROD_4MM.symmetry,
        success_axes=("x", "y", "z", "roll", "pitch", "yaw"),
    ),
    _make_variant(
        "rod_insert_8mm",
        assets.HOLE_8MM_CFG,
        assets.ROD_8MM_CFG,
        NIST_BOARD_CFG.hole_8mm,
        keypoints.ROD_8MM.symmetry,
        success_axes=("x", "y", "z", "roll", "pitch", "yaw"),
    ),
    _make_variant(
        "rod_insert_12mm",
        assets.HOLE_12MM_CFG,
        assets.ROD_12MM_CFG,
        NIST_BOARD_CFG.hole_12mm,
        keypoints.ROD_12MM.symmetry,
        success_axes=("x", "y", "z", "roll", "pitch", "yaw"),
    ),
    _make_variant(
        "rod_insert_16mm",
        assets.HOLE_16MM_CFG,
        assets.ROD_16MM_CFG,
        NIST_BOARD_CFG.hole_16mm,
        keypoints.ROD_16MM.symmetry,
        success_axes=("x", "y", "z", "roll", "pitch", "yaw"),
    ),
    _make_variant(
        "peg_insert_4mm",
        assets.RECTANGULAR_HOLE_4MM_CFG,
        assets.RECTANGULAR_PEG_4MM_CFG,
        NIST_BOARD_CFG.rectangular_hole_4mm,
        keypoints.RECTANGULAR_PEG_4MM.symmetry,
        success_axes=("x", "y", "z", "roll", "pitch", "yaw"),
        keyed_entry=True,
    ),
    _make_variant(
        "peg_insert_8mm",
        assets.RECTANGULAR_HOLE_8MM_CFG,
        assets.RECTANGULAR_PEG_8MM_CFG,
        NIST_BOARD_CFG.rectangular_hole_8mm,
        keypoints.RECTANGULAR_PEG_8MM.symmetry,
        success_axes=("x", "y", "z", "roll", "pitch", "yaw"),
        keyed_entry=True,
    ),
    _make_variant(
        "peg_insert_12mm",
        assets.RECTANGULAR_HOLE_12MM_CFG,
        assets.RECTANGULAR_PEG_12MM_CFG,
        NIST_BOARD_CFG.rectangular_hole_12mm,
        keypoints.RECTANGULAR_PEG_12MM.symmetry,
        success_axes=("x", "y", "z", "roll", "pitch", "yaw"),
        keyed_entry=True,
    ),
    _make_variant(
        "peg_insert_16mm",
        assets.RECTANGULAR_HOLE_16MM_CFG,
        assets.RECTANGULAR_PEG_16MM_CFG,
        NIST_BOARD_CFG.rectangular_hole_16mm,
        keypoints.RECTANGULAR_PEG_16MM.symmetry,
        success_axes=("x", "y", "z", "roll", "pitch", "yaw"),
        keyed_entry=True,
    ),
    _make_variant(
        "usba",
        assets.USBA_SOCKET_CFG,
        assets.USBA_PLUG_CFG,
        NIST_BOARD_CFG.usba_socket,
        success_axes=("x", "y", "z", "roll", "pitch", "yaw"),
        keyed_entry=True,
    ),
    _make_variant(
        "waterproof",
        assets.WATERPROOF_SOCKET_CFG,
        assets.WATERPROOF_PLUG_CFG,
        NIST_BOARD_CFG.waterproof_socket,
        success_axes=("x", "y", "z", "roll", "pitch", "yaw"),
        keyed_entry=True,
    ),
    _make_variant(
        "bnc",
        assets.BNC_SOCKET_CFG,
        assets.BNC_PLUG_CFG,
        NIST_BOARD_CFG.bnc_socket,
        keypoints.BNC_PLUG.symmetry,
        success_axes=("x", "y", "z", "roll", "pitch", "yaw"),
        keyed_entry=True,
    ),
    _make_variant(
        "dsub",
        assets.DSUB_SOCKET_CFG,
        assets.DSUB_PLUG_CFG,
        NIST_BOARD_CFG.dsub_socket,
        success_axes=("x", "y", "z", "roll", "pitch", "yaw"),
        keyed_entry=True,
    ),
    _make_variant(
        "rj45",
        assets.RJ45_SOCKET_CFG,
        assets.RJ45_PLUG_CFG,
        NIST_BOARD_CFG.rj45_socket,
        success_axes=("x", "y", "z", "roll", "pitch", "yaw"),
        keyed_entry=True,
    ),
)
"""Ordered assembly variants. This order is also the Newton mesh-variant index."""

ASSEMBLY_VARIANT_NAMES = tuple(variant.name for variant in ASSEMBLY_VARIANTS)
"""Assembly names in mesh-variant index order."""
