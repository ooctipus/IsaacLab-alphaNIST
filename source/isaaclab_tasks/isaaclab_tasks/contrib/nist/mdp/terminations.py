# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Domain-agnostic termination terms shared across terrain and factory tasks.

The generic watchdog here:

- :func:`out_of_bound` — env-origin-relative AABB containment check on a rigid
  asset's root position. Replaces the absolute-z ``root_height_below_minimum``
  used by terrain (which doesn't generalize to non-zero spawn heights) and
  generalizes the manipulation-side held-asset bounds check. :func:`in_bound`
  is its reset-acceptance counterpart, shaped for the acceptance-condition
  contract of :class:`~isaaclab_tasks.contrib.nist.utils.reset_accumulator`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import warp as wp

import isaaclab.utils.math as math_utils
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTermCfg

from ..assembly_keypoints import Offset
from ..assembly_profile import AssemblyProfile
from ..assembly_profile_cfg import AssemblyProfileCfg
from ..assembly_variants import ASSEMBLY_VARIANTS
from .assembly_variants import assembly_variant_context

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedRLEnv


def out_of_bound(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    in_bound_range: dict[str, tuple[float, float]] = {},
) -> torch.Tensor:
    """Fire when the asset's env-relative root position leaves the AABB.

    Args:
        env: The environment.
        asset_cfg: The asset to track. Defaults to the ``"robot"`` scene entity.
        in_bound_range: Per-axis ``(min, max)`` bounds in env-local frame. Axes
            absent from the dict default to ``(0.0, 0.0)`` — i.e. nothing
            allowed — so callers should specify every axis they care about.

    Note: env-origin-relative, not absolute-world. For terrain envs whose
    spawn z varies with the terrain mesh, this remains correct because the
    env origin tracks the spawn cell.
    """
    object: RigidObject = env.scene[asset_cfg.name]
    object_pos_local = wp.to_torch(object.data.root_pos_w) - env.scene.env_origins
    outside = ~torch.isfinite(object_pos_local).all(dim=1)
    for column, axis in enumerate(("x", "y", "z")):
        low, high = in_bound_range.get(axis, (0.0, 0.0))
        outside |= (object_pos_local[:, column] < low) | (object_pos_local[:, column] > high)
    return outside


def in_bound(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    in_bound_range: dict[str, tuple[float, float]] = {},
) -> torch.Tensor:
    """Negation of :func:`out_of_bound` over ``env_ids``, shaped for reset acceptance."""
    return ~out_of_bound(env, asset_cfg, in_bound_range)[env_ids]


class _ProgressContextBase(ManagerTermBase):
    def __init__(self, cfg: DoneTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.held_asset: Articulation | RigidObject = env.scene[cfg.params.get("held_asset_cfg").name]  # type: ignore
        self.fixed_asset: Articulation | RigidObject = env.scene[cfg.params.get("fixed_asset_cfg").name]  # type: ignore
        self.success_threshold: float = cfg.params.get("success_threshold")  # type: ignore
        self.orientation_aligned = torch.zeros((env.num_envs), dtype=torch.bool, device=env.device)
        self.position_centered = torch.zeros((env.num_envs), dtype=torch.bool, device=env.device)
        self.z_distance_reached = torch.zeros((env.num_envs), dtype=torch.bool, device=env.device)
        self.is_success = torch.zeros((env.num_envs), dtype=torch.bool, device=env.device)
        self.euler_xy_diff = torch.zeros((env.num_envs), device=env.device)
        self.xy_distance = torch.zeros((env.num_envs), device=env.device)
        self.z_distance = torch.zeros((env.num_envs), device=env.device)
        self.dummy_false_tensor = torch.zeros((env.num_envs), dtype=torch.bool, device=env.device)

    def _update(
        self,
        env: ManagerBasedRLEnv,
        held_pose: tuple[torch.Tensor, torch.Tensor],
        fixed_pose: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        position, quat = math_utils.subtract_frame_transforms(*fixed_pose, *held_pose)
        e_x, e_y, _ = math_utils.euler_xyz_from_quat(quat)
        self.euler_xy_diff[:] = math_utils.wrap_to_pi(e_x).abs() + math_utils.wrap_to_pi(e_y).abs()
        self.xy_distance[:] = torch.norm(position[:, :2], dim=1)
        self.z_distance[:] = position[:, 2]
        self.orientation_aligned[:] = self.euler_xy_diff < 0.025
        self.position_centered[:] = self.xy_distance < 0.0025
        self.z_distance_reached[:] = self.z_distance < self.success_threshold
        self.is_success[:] = self.orientation_aligned & self.position_centered & self.z_distance_reached
        env.extras["successes"] = self.is_success
        return self.dummy_false_tensor


class progress_context(_ProgressContextBase):
    """Track assembly progress for a static Factory asset pair."""

    def __init__(self, cfg: DoneTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.held_asset_offset: Offset = cfg.params.get("held_asset_offset")  # type: ignore
        profile_cfg: AssemblyProfileCfg = cfg.params.get("assembly_profile")  # type: ignore
        self.profile: AssemblyProfile = profile_cfg.class_type(profile_cfg)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        success_threshold: float,
        held_asset_cfg: SceneEntityCfg,
        fixed_asset_cfg: SceneEntityCfg,
        held_asset_offset: Offset,
        assembly_profile: AssemblyProfileCfg,
    ) -> torch.Tensor:
        held_pose = self.held_asset_offset.apply(self.held_asset)
        fixed_pose = self.profile.assembled_offset.apply(self.fixed_asset)
        return self._update(env, held_pose, fixed_pose)


class variant_progress_context(_ProgressContextBase):
    """Evaluate symmetry-aware seating using asset bounds or a configured 3D distance tolerance."""

    def __init__(self, cfg: DoneTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self.variants = assembly_variant_context(env, cfg.params.get("variant_context", "assembly_variants"))
        self.position_tolerance = cfg.params.get("position_tolerance")
        if self.position_tolerance is not None and self.position_tolerance <= 0:
            raise ValueError("position_tolerance must be positive.")
        self.geometry = torch.tensor(
            [
                (0.0025, -float("inf")) if v.seating_face_height is None else (0.0005, -0.0005)
                for v in ASSEMBLY_VARIANTS
            ],
            device=env.device,
        )

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        success_threshold: float,
        held_asset_cfg: SceneEntityCfg,
        fixed_asset_cfg: SceneEntityCfg,
        variant_context: str = "assembly_variants",
        position_tolerance: float | None = None,
    ) -> torch.Tensor:
        position_error, error = self.variants.insertion_errors()
        lateral_limit, minimum_depth = self.geometry[self.variants.variant_ids.long()].unbind(-1)
        self.euler_xy_diff.copy_(error)
        self.xy_distance.copy_(position_error[:, :2].norm(dim=-1))
        self.z_distance.copy_(position_error[:, 2])
        bounded = minimum_depth.isfinite()
        self.orientation_aligned.copy_(torch.where(bounded, self.euler_xy_diff <= 0.025, self.euler_xy_diff < 0.025))
        self.position_centered.copy_(
            torch.where(bounded, self.xy_distance <= lateral_limit, self.xy_distance < lateral_limit)
        )
        self.z_distance_reached.copy_(
            (self.z_distance >= minimum_depth)
            & torch.where(bounded, self.z_distance <= success_threshold, self.z_distance < success_threshold)
        )
        position_success = self.position_centered & self.z_distance_reached
        if self.position_tolerance is not None:
            position_success = position_error.square().sum(dim=-1) <= self.position_tolerance**2
        self.is_success.copy_(self.orientation_aligned & position_success)
        env.extras["successes"] = self.is_success
        return self.dummy_false_tensor


def success_termination(env: ManagerBasedRLEnv, context: str = "progress_context") -> torch.Tensor:
    return env.termination_manager.get_term_cfg(context).func.is_success


class assembly_contact_force(ManagerTermBase):
    """Terminate when a held asset exceeds its assembly's fixture or board force limit.

    Filtered pair forces exclude gripper squeeze. A scalar threshold applies to a
    static assembly; a tuple follows the fixed asset's mesh variant order and is
    indexed by the currently active assembly, including after resets.

    A force limit cannot detect tunneling that generates no contact.
    """

    def __init__(self, cfg: DoneTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.sensor = env.scene[cfg.params["sensor_cfg"].name]
        self.fixed_asset = env.scene[cfg.params["fixed_asset_cfg"].name]
        self.threshold = cfg.params["threshold"]
        if isinstance(self.threshold, tuple):
            if len(self.threshold) != self.fixed_asset.num_mesh_variants:
                raise ValueError("Contact force thresholds must match the fixed asset's mesh variants.")
            self.threshold = torch.tensor(self.threshold, device=env.device)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        threshold: float | tuple[float, ...],
        sensor_cfg: SceneEntityCfg = SceneEntityCfg("assembly_contact"),
        fixed_asset_cfg: SceneEntityCfg = SceneEntityCfg("fixed_asset"),
    ) -> torch.Tensor:
        limit = self.threshold
        if isinstance(limit, torch.Tensor):
            limit = limit[self.fixed_asset.mesh_variant_ids.torch.long()]
        # (N, sensors, filters, 3) -> largest pair force per environment.
        forces = self.sensor.data.force_matrix_w.torch
        return torch.linalg.norm(forces, dim=-1).flatten(start_dim=1).max(dim=1)[0] > limit


def solver_reset_required(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Terminate worlds whose MuJoCo state requires a reset."""
    return wp.to_torch(env.sim.backend_manager.backend.solver_ops.reset_required)
