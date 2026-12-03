# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Runtime state for reset-selectable assembly variants."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
import warp as wp

import isaaclab.utils.math as math_utils
from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg

from ..assembly_keypoints import KeyPointCfg, SymmetryOffsets
from ..assembly_profile import AssemblyProfile
from ..assembly_profile_cfg import DiscreteYawCfg
from ..assembly_variants import ASSEMBLY_VARIANT_NAMES, ASSEMBLY_VARIANTS
from ..factory_presets import HeldAssetTipCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedRLEnv


_OFFSET_NAMES = ("board", "fixed_tip", "held_align", "held_grasp_point", "held_grasp_middle", "assembled", "entry")
_RANGE_NAMES = ("grasped", "grasped_centered")
_AXES = ("x", "y", "z", "roll", "pitch", "yaw")


@wp.func
def _success_rotation_score(q: wp.quatf, axis: wp.vec3f, free_twist: bool, included: wp.vec3f) -> float:
    """Squared error of the selected roll/pitch/yaw coordinates after removing free axial twist."""
    q = wp.normalize(q)
    vector = wp.vec3f(q[0], q[1], q[2])
    if free_twist:
        axial = wp.dot(vector, axis)
        twist_length = wp.sqrt(q[3] * q[3] + axial * axial)
        if twist_length > 0.0:
            vector = (q[3] * (vector - axial * axis) - axial * wp.cross(vector, axis)) / twist_length
            q = wp.quatf(vector[0], vector[1], vector[2], twist_length)
    x, y, z, w = q[0], q[1], q[2], q[3]
    roll, pitch, yaw = float(0.0), float(0.0), float(0.0)
    if included[0] != 0.0:
        roll = wp.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    if included[1] != 0.0:
        pitch = wp.asin(wp.clamp(2.0 * (w * y - z * x), -1.0, 1.0))
    if included[2] != 0.0:
        yaw = wp.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll * roll + pitch * pitch + yaw * yaw


@wp.kernel
def _evaluate_insertion(
    variant_ids: wp.array(dtype=wp.int32),
    fixed: wp.array2d(dtype=wp.transformf),
    held: wp.array2d(dtype=wp.transformf),
    body_ids: wp.vec2i,
    assembled: wp.array(dtype=wp.transformf),
    assembled_in_tip: wp.array(dtype=wp.transformf),
    candidates: wp.array2d(dtype=wp.transformf),
    counts: wp.array(dtype=wp.int32),
    axes: wp.array(dtype=wp.vec3f),
    modes: wp.array(dtype=wp.int32),
    frame_radii: wp.array(dtype=float),
    success_axes: wp.array(dtype=wp.spatial_vectorf),
    seating_planes: wp.array(dtype=float),
    observe: bool,
    observations: wp.array(dtype=wp.transformf),
    progress: wp.array(dtype=wp.vec4f),
):
    env_id = wp.tid()
    variant = variant_ids[env_id] if variant_ids.shape[0] else 0
    mode = modes[variant]
    fixed_pose = fixed[env_id, body_ids[0]]
    held_pose = held[env_id, body_ids[1]]
    goal = assembled[variant]
    fixed_q = wp.transform_get_rotation(fixed_pose)
    goal_q = fixed_q * wp.transform_get_rotation(goal)
    delta = wp.transform_get_translation(held_pose) - wp.transform_get_translation(fixed_pose)
    delta -= wp.quat_rotate(fixed_q, wp.transform_get_translation(goal))
    local_p = wp.quat_rotate_inv(goal_q, delta)
    local_q = wp.quat_inverse(goal_q) * wp.transform_get_rotation(held_pose)

    axis = axes[variant]
    position_axes = wp.vec3f(1.0)
    rotation_axes = wp.vec3f(1.0)
    seating = wp.vec3f(0.0)
    if not observe:
        included = success_axes[variant]
        position_axes = wp.vec3f(included[0], included[1], included[2])
        rotation_axes = wp.vec3f(included[3], included[4], included[5])
        seating = wp.vec3f(0.0, 0.0, seating_planes[variant])
    partial_rotation = wp.dot(rotation_axes, rotation_axes) < 3.0
    best = candidates[variant, 0]
    best_q = local_q * wp.transform_get_rotation(best)
    if mode > 0:
        best_score = float(-1.0e30)
        for j in range(counts[variant]):
            candidate = candidates[variant, j]
            q = local_q * wp.transform_get_rotation(candidate)
            score = float(0.0)
            if observe:
                # Mean squared displacement of +/- radius along each frame axis, relative to the goal.
                position = local_p + wp.quat_rotate(local_q, wp.transform_get_translation(candidate))
                unit_q = wp.normalize(q)
                rotation_distance = (8.0 / 3.0) * wp.max(0.0, 1.0 - unit_q[3] * unit_q[3])
                if mode >= 2:
                    cosine = wp.clamp(wp.dot(wp.quat_rotate(unit_q, axis), axis), -1.0, 1.0)
                    rotation_distance = (4.0 / 3.0) * (1.0 - cosine)
                radius = frame_radii[variant]
                score = -wp.dot(position, position) - radius * radius * rotation_distance
            elif partial_rotation:
                score = -_success_rotation_score(q, axis, mode >= 2, rotation_axes)
            else:
                score = wp.abs(q[3])
                if mode >= 2:
                    score = wp.dot(wp.quat_rotate(q, axis), axis)
            better = score > best_score
            if not observe and wp.abs(score - best_score) <= 1.0e-12:
                position = local_p + wp.quat_rotate(local_q, wp.transform_get_translation(candidate))
                previous = local_p + wp.quat_rotate(local_q, wp.transform_get_translation(best))
                position = wp.cw_mul(position - seating, position_axes)
                previous = wp.cw_mul(previous - seating, position_axes)
                better = wp.dot(position, position) < wp.dot(previous, previous)
            if better:
                best_score = score
                best = candidate
                best_q = q
    pos = local_p + wp.quat_rotate(local_q, wp.transform_get_translation(best))

    if observe:
        if mode == 2:
            # A declared continuous axis removes unobservable twist.
            axial = axis * wp.dot(wp.vec3f(best_q[0], best_q[1], best_q[2]), axis)
            twist = wp.normalize(wp.quatf(axial[0], axial[1], axial[2], best_q[3]))
            best_q = best_q * wp.quat_inverse(twist)
        pose = assembled_in_tip[variant] * wp.transformf(pos, best_q)
        q = wp.transform_get_rotation(pose)
        if mode >= 0 and q[3] < 0.0:
            q = -q
        observations[env_id] = wp.transformf(wp.transform_get_translation(pose), q)
    else:
        error = float(0.0)
        x, y, z, w = best_q[0], best_q[1], best_q[2], best_q[3]
        if partial_rotation:
            error = wp.sqrt(_success_rotation_score(best_q, axis, mode >= 2, rotation_axes))
        elif mode <= 1:
            error = 2.0 * wp.atan2(wp.length(wp.vec3f(x, y, z)), wp.abs(w))
        else:
            rotated = wp.quat_rotate(best_q, axis)
            error = wp.atan2(wp.length(wp.cross(rotated, axis)), wp.dot(rotated, axis))
        # Apply each pair's selected coordinates here; termination consumes the resulting errors directly.
        pos = wp.cw_mul(pos - seating, position_axes)
        progress[env_id] = wp.vec4f(pos[0], pos[1], pos[2], error)


def pack_insertion_geometry(
    groups: list[torch.Tensor],
    assembled: torch.Tensor,
    tip: torch.Tensor,
    axes: list[tuple[float, float, float]],
    modes: list[int],
    frame_radii: list[float],
    device: str,
) -> tuple:
    tip_pos, tip_quat = math_utils.subtract_frame_transforms(tip[:, :3], tip[:, 3:], assembled[:, :3], assembled[:, 3:])
    width = max(map(len, groups))
    poses = torch.stack([torch.cat((group, group[:1].expand(width - len(group), -1))) for group in groups])
    return (
        wp.from_torch(assembled.contiguous().to(device), dtype=wp.transformf),
        wp.from_torch(torch.cat((tip_pos, tip_quat), dim=-1).to(device), dtype=wp.transformf),
        wp.from_torch(poses.to(device), dtype=wp.transformf),
        wp.array([len(group) for group in groups], dtype=wp.int32, device=device),
        wp.array(axes, dtype=wp.vec3f, device=device),
        wp.array(modes, dtype=wp.int32, device=device),
        wp.array(frame_radii, dtype=float, device=device),
    )


def insertion_axis_and_mode(keypoint: KeyPointCfg, count: int) -> tuple[tuple[float, float, float], int]:
    axis = next(
        (
            axis
            for entry in keypoint.offsets
            if isinstance(entry, SymmetryOffsets)
            for axis, angles in entry.axis_angles
            if not angles
        ),
        None,
    )
    # Fixed frame, discrete equivalents, or a continuous axial equivalence.
    mode = 2 if axis else int(count > 1)
    return axis or (0.0, 0.0, 1.0), mode


class AssemblyVariantContext(ManagerTermBase):
    """Own the per-environment assembly index and its packed task geometry."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        names: tuple[str, ...] = cfg.params["variant_names"]
        if names != ASSEMBLY_VARIANT_NAMES:
            raise ValueError("Scene and assembly variant order differ.")

        self.variant_names = names
        self.fixed_asset: RigidObject = env.scene[cfg.params["fixed_asset_cfg"].name]
        self.held_asset: RigidObject = env.scene[cfg.params["held_asset_cfg"].name]
        self.board = env.scene["nistboard"] if "nistboard" in env.scene.keys() else None
        if self.board is not None and self.board.num_mesh_variants != len(ASSEMBLY_VARIANTS):
            raise ValueError("Board fixture variants do not match the assembly catalog.")
        self.num_variants = len(ASSEMBLY_VARIANTS)
        for name, asset in (("fixed", self.fixed_asset), ("held", self.held_asset)):
            if asset.num_mesh_variants != self.num_variants:
                raise ValueError(f"{name!s} mesh bank does not match the assembly catalog.")

        offsets = []
        # The BNC profile enters at a different yaw from the seated fixed tip.
        entry_frames = HeldAssetTipCfg()
        for variant in ASSEMBLY_VARIANTS:
            offsets.append(
                [
                    variant.board_offset.pose,
                    variant.fixed_tip.pose,
                    variant.held_align.pose,
                    variant.held_grasp_point.pose,
                    variant.held_grasp_middle.pose,
                    AssemblyProfile(variant.profile).assembled_offset.pose,
                    getattr(entry_frames, variant.name).pose,
                ]
            )
        self._offsets = torch.tensor(offsets, device=env.device)
        pos, quat = self._offsets[..., :3], self._offsets[..., 3:]
        inv_quat = math_utils.quat_inv(quat.reshape(-1, 4)).view_as(quat)
        inv_pos = -math_utils.quat_apply(inv_quat.reshape(-1, 4), pos.reshape(-1, 3)).view_as(pos)
        self._inverse_offsets = torch.cat((inv_pos, inv_quat), dim=-1)

        self._ranges = (
            torch.tensor(
                [
                    [[variant.grasped_pose_range[axis], variant.grasped_pose_range_centered[axis]] for axis in _AXES]
                    for variant in ASSEMBLY_VARIANTS
                ],
                device=env.device,
            )
            .permute(0, 2, 1, 3)
            .contiguous()
        )
        self._grasp_diameters = torch.tensor(
            [variant.held_grasp_diameter for variant in ASSEMBLY_VARIANTS], device=env.device
        )
        self.keyed_entry = torch.tensor([variant.keyed_entry for variant in ASSEMBLY_VARIANTS], device=env.device)
        self._profiles = tuple(
            AssemblyProfile(
                variant.profile.replace(
                    segments=[
                        segment.replace(start_sampler=None)
                        if isinstance(segment.start_sampler, DiscreteYawCfg)
                        else segment
                        for segment in variant.profile.segments
                    ]
                )
            )
            for variant in ASSEMBLY_VARIANTS
        )
        self._prepare_symmetry(env.device)
        self.success_axes = wp.array(
            [[float(axis in v.success_axes) for axis in _AXES] for v in ASSEMBLY_VARIANTS],
            dtype=wp.spatial_vectorf,
            device=env.device,
        )
        self.seating_planes = wp.array(
            [
                0.0 if v.seating_face_height is None else v.seating_face_height - v.held_align.pos[2]
                for v in ASSEMBLY_VARIANTS
            ],
            dtype=float,
            device=env.device,
        )
        self.insertion_progress = wp.empty(env.num_envs, dtype=wp.vec4f, device=env.device)
        self.insertion_progress_torch = wp.to_torch(self.insertion_progress)
        self._next_variant_ids = torch.zeros(env.num_envs, dtype=torch.int32, device=env.device)

    @property
    def variant_ids(self) -> torch.Tensor:
        """Current assembly index for every environment."""
        return self.fixed_asset.mesh_variant_ids.torch

    @property
    def variant_ids_warp(self) -> wp.array(dtype=wp.int32):
        """Current assembly indices in Newton-native storage."""
        return self.fixed_asset.mesh_variant_ids.warp

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor | None,
        fixed_asset_cfg: SceneEntityCfg,
        held_asset_cfg: SceneEntityCfg,
        variant_names: tuple[str, ...],
    ) -> None:
        self.select(env_ids)

    def select(self, env_ids: torch.Tensor | None) -> None:
        """Select one coherent fixed/held pair for each requested environment."""
        device = self.fixed_asset.device
        if env_ids is None:
            env_ids = torch.arange(self.fixed_asset.num_instances, device=device)
        variant_ids = self._next_variant_ids[env_ids]
        if self.board is not None:
            self.board.write_mesh_variant_to_sim(variant_ids, env_ids)
        self.fixed_asset.write_mesh_variant_to_sim(variant_ids, env_ids)
        self.held_asset.write_mesh_variant_to_sim(variant_ids, env_ids)

    def prepare(self, variant_ids: torch.Tensor) -> None:
        """Set the assembly indices used by selection."""
        self._next_variant_ids.copy_(variant_ids)

    def _rows(self, env_ids: torch.Tensor | None) -> torch.Tensor:
        ids = self.variant_ids if env_ids is None else self.variant_ids[env_ids]
        return ids.long()

    def combine(
        self, name: str, pos: torch.Tensor, quat: torch.Tensor, env_ids: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compose a variant offset onto parent frames."""
        offset = self._offsets[self._rows(env_ids), _OFFSET_NAMES.index(name)]
        return math_utils.combine_frame_transforms(pos, quat, offset[:, :3], offset[:, 3:])

    def subtract(
        self, name: str, pos: torch.Tensor, quat: torch.Tensor, env_ids: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Remove a variant offset from target frames."""
        offset = self._inverse_offsets[self._rows(env_ids), _OFFSET_NAMES.index(name)]
        return math_utils.combine_frame_transforms(pos, quat, offset[:, :3], offset[:, 3:])

    def apply(
        self, name: str, asset: RigidObject | Articulation, env_ids: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Transform a variant offset through an asset root pose."""
        pos, quat = asset.data.root_pos_w.torch, asset.data.root_quat_w.torch
        if env_ids is not None:
            pos, quat = pos[env_ids], quat[env_ids]
        return self.combine(name, pos, quat, env_ids)

    def _prepare_symmetry(self, device: str) -> None:
        """Derive reset and grasp frames from every complete insertion candidate, never only the first offset."""
        insertion = []
        keypoints = {name: [] for name in ("held_align", "held_grasp_point", "held_grasp_middle")}
        axes, modes = [], []
        for variant in ASSEMBLY_VARIANTS:
            poses = variant.insertion_keypoint.offsets_group()
            insertion.append(poses)
            reference = variant.held_align
            if variant.seating_face_height is not None:
                reference = reference.replace(pos=(*reference.pos[:2], variant.seating_face_height))
            # Each candidate defines a full rigid transform C_i * inverse(reference).
            transforms = reference.subtract(poses[:, :3], poses[:, 3:])
            for name, offset in (
                ("held_align", variant.held_align),
                ("held_grasp_point", variant.held_grasp_point),
                ("held_grasp_middle", variant.held_grasp_middle),
            ):
                pos, quat = offset.combine(*transforms)
                keypoints[name].append(torch.cat((pos, quat), dim=-1))
            axis, mode = insertion_axis_and_mode(variant.insertion_keypoint, len(poses))
            axes.append(axis)
            modes.append(mode)

        tip = self._offsets[:, _OFFSET_NAMES.index("fixed_tip")]
        assembled = self._offsets[:, _OFFSET_NAMES.index("assembled")]
        radii = [variant.insertion_keypoint.frame_radius for variant in ASSEMBLY_VARIANTS]
        self.insertion_geometry = pack_insertion_geometry(insertion, assembled, tip, axes, modes, radii, device)
        self._free_grasp_yaw = torch.tensor(
            [mode == 2 and axis == (0.0, 0.0, 1.0) for mode, axis in zip(modes, axes, strict=True)], device=device
        )
        self._keypoint_tables = {}
        for name, groups in keypoints.items():
            width = max(len(group) for group in groups)
            poses = torch.stack([torch.cat((group, group[:1].expand(width - len(group), -1))) for group in groups])
            counts = torch.tensor([len(group) for group in groups], device=device)
            self._keypoint_tables[name] = poses.to(device), counts

    def insertion_errors(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return seating-relative position and angular errors over each pair's selected success coordinates."""
        wp.launch(
            _evaluate_insertion,
            dim=self.num_envs,
            inputs=[
                self.variant_ids_warp,
                self.fixed_asset.data.body_link_pose_w.warp,
                self.held_asset.data.body_link_pose_w.warp,
                wp.vec2i(0, 0),
                *self.insertion_geometry,
                self.success_axes,
                self.seating_planes,
                False,
            ],
            outputs=[None, self.insertion_progress],
            device=self.device,
        )
        return self.insertion_progress_torch[:, :3], self.insertion_progress_torch[:, 3]

    def held_alignment_point_near_entry(self, env_ids: torch.Tensor) -> torch.Tensor:
        """Return the local insertion point on the held part nearest the fixture entry."""
        candidates = self._keypoint_tables["held_align"][0][self._rows(env_ids), :, :3]
        tip, _ = self.apply("fixed_tip", self.fixed_asset, env_ids)
        tip_local = math_utils.quat_apply_inverse(
            self.held_asset.data.root_quat_w.torch[env_ids], tip - self.held_asset.data.root_pos_w.torch[env_ids]
        )
        nearest = (candidates - tip_local[:, None]).square().sum(dim=-1).argmin(dim=1)
        return candidates[torch.arange(len(env_ids), device=env_ids.device), nearest]

    def held_entry_yaw_error(self, env_ids: torch.Tensor) -> torch.Tensor:
        """Return the smallest yaw error [rad] across equivalent keyed insertion frames."""
        keypoint_quat = self._keypoint_tables["held_align"][0][self._rows(env_ids), :, 3:]
        held_quat = self.held_asset.data.root_quat_w.torch[env_ids]
        _, entry_quat = self.apply("entry", self.fixed_asset, env_ids)
        in_entry = math_utils.quat_mul(math_utils.quat_inv(entry_quat), held_quat)
        relative = math_utils.quat_mul(in_entry[:, None].expand_as(keypoint_quat), keypoint_quat)
        yaw = math_utils.euler_xyz_from_quat(relative.reshape(-1, 4))[2]
        return yaw.abs().reshape(relative.shape[:2]).amin(dim=1)

    def closest_grasp_middle(
        self, reference_quat: torch.Tensor, env_ids: torch.Tensor, *, match_free_yaw: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Choose the grasp frame requiring the least rotation from the current gripper."""
        variants = self._rows(env_ids)
        candidates = self._keypoint_tables["held_grasp_middle"][0][variants]
        pos, quat = self.held_asset.data.root_pos_w.torch[env_ids], self.held_asset.data.root_quat_w.torch[env_ids]
        pos, quat = math_utils.combine_frame_transforms(
            pos[:, None].expand_as(candidates[..., :3]),
            quat[:, None].expand_as(candidates[..., 3:]),
            candidates[..., :3],
            candidates[..., 3:],
        )
        if match_free_yaw:
            # The projected twist about a round part's axis aligns the jaws
            # without changing the part or the approach direction.
            relative = math_utils.quat_mul(math_utils.quat_inv(quat), reference_quat[:, None].expand_as(quat))
            twist = torch.cat((torch.zeros_like(relative[..., :2]), relative[..., 2:]), dim=-1)
            norm = twist.norm(dim=-1, keepdim=True)
            aligned = math_utils.quat_mul(quat, twist / norm.clamp_min(1e-6))
            use_twist = self._free_grasp_yaw[variants, None, None] & (norm > 1e-6)
            quat = torch.where(use_twist, aligned, quat)
        rows = torch.arange(len(env_ids), device=pos.device)
        best = (quat * reference_quat[:, None]).sum(dim=-1).abs().argmax(dim=1)
        return pos[rows, best], quat[rows, best]

    def subtract_sampled_keypoint(
        self, name: str, pos: torch.Tensor, quat: torch.Tensor, env_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Solve a root pose using one valid equivalent keypoint per reset environment."""
        ids = self._rows(env_ids)
        poses, counts = self._keypoint_tables[name]
        choices = (torch.rand(len(env_ids), device=pos.device) * counts[ids]).long()
        selected = poses[ids, choices]
        inverse = math_utils.quat_inv(selected[:, 3:])
        return math_utils.combine_frame_transforms(pos, quat, -math_utils.quat_apply(inverse, selected[:, :3]), inverse)

    def pose_range(self, name: str, env_ids: torch.Tensor) -> torch.Tensor:
        """Return per-environment pose ranges in xyz/rpy order."""
        return self._ranges[self._rows(env_ids), _RANGE_NAMES.index(name)]

    def grasp_diameter(self, env_ids: torch.Tensor) -> torch.Tensor:
        """Return held-asset grasp diameters [m]."""
        return self._grasp_diameters[self._rows(env_ids)]

    def sample_profile(
        self, fraction_range: tuple[float, float], env_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample every selected environment from its assembly profile."""
        ids = self._rows(env_ids)
        pos = torch.empty((len(env_ids), 3), device=env_ids.device)
        quat = torch.empty((len(env_ids), 4), device=env_ids.device)
        for index, profile in enumerate(self._profiles):
            rows = (ids == index).nonzero().flatten()
            if rows.numel() == 0:
                continue
            pos[rows], quat[rows] = profile.sample(fraction_range, rows.numel(), env_ids.device)
        return pos, quat

    def one_hot(self) -> torch.Tensor:
        """Return the current assembly identity as a one-hot tensor."""
        return F.one_hot(self.variant_ids.long(), num_classes=self.num_variants).float()


def assembly_variant_context(env: ManagerBasedRLEnv, name: str = "assembly_variants") -> AssemblyVariantContext:
    """Return the configured assembly context."""
    return env.event_manager.get_term_cfg(name).func


def select_assembly_variant(env: ManagerBasedRLEnv, env_ids: torch.Tensor, context: str = "assembly_variants") -> None:
    """Select matching fixed and held mesh variants."""
    assembly_variant_context(env, context).select(env_ids)


def assembly_variant_one_hot(env: ManagerBasedRLEnv, context: str = "assembly_variants") -> torch.Tensor:
    """Observe the active assembly pair."""
    return assembly_variant_context(env, context).one_hot()
