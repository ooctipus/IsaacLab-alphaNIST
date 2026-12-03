# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reset terms for the homogeneous Factory scene."""

from __future__ import annotations

import math
from collections.abc import Generator
from typing import TYPE_CHECKING, Any, Literal

import torch
import warp as wp
from newton import ModelFlags

from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg
from isaaclab.utils import math as math_utils

from ..assembly_keypoints import ParallelGripperKinematicsCfg
from ..assembly_profile import UniformPoseNoise
from ..assembly_profile_cfg import UniformPoseNoiseCfg
from ..assembly_variants import ASSEMBLY_VARIANT_NAMES
from ..utils import reset_state
from .assembly_variants import assembly_variant_context
from .grasp import bilateral_target_contact
from .terminations import solver_reset_required

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedRLEnv

    from ..assembly_keypoints import Offset
    from ..utils.collision_analyzer_cfg import CollisionAnalyzerCfg


def reset_variant_fixed_asset_uniform(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    pose_range: dict[str, tuple[float, float]],
    variant_context: str = "assembly_variants",
):
    """Randomize the primary fixed asset uniformly about its nominal board pose.

    Samples ``pose_range`` about the pose the fixed asset would occupy on the board at its default
    placement, then writes it directly. Placing the fixed asset first (instead of deriving it from a
    yaw-randomized board) turns its distribution from a ring/donut into a filled uniform patch; the
    board is seated under it afterward by :func:`reset_variant_board_under_fixed_asset`.

    Args:
        pose_range: Per-axis ``(min, max)`` sample ranges, keys ``x``/``y``/``z`` [m] and
            ``roll``/``pitch``/``yaw`` [rad]. Missing axes stay at the nominal value.
    """
    nistboard: RigidObject = env.scene["nistboard"]
    fixed_asset: Articulation | RigidObject = env.scene["fixed_asset"]
    variants = assembly_variant_context(env, variant_context)

    board_default = wp.to_torch(nistboard.data.default_root_state)[env_ids]
    board_pos = board_default[:, 0:3] + env.scene.env_origins[env_ids]
    nominal_pos, nominal_quat = variants.combine("board", board_pos, board_default[:, 3:7], env_ids)

    range_list = [pose_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
    ranges = torch.tensor(range_list, device=env.device)
    samples = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=env.device)
    new_pos = nominal_pos + samples[:, 0:3]
    new_quat = math_utils.quat_mul(
        nominal_quat, math_utils.quat_from_euler_xyz(samples[:, 3], samples[:, 4], samples[:, 5])
    )

    fixed_asset.write_root_pose_to_sim(torch.cat([new_pos, new_quat], dim=1), env_ids=env_ids)
    fixed_asset.write_root_velocity_to_sim(
        torch.zeros_like(wp.to_torch(fixed_asset.data.root_vel_w)[env_ids]), env_ids=env_ids
    )


def reset_variant_board_under_fixed_asset(
    env: ManagerBasedRLEnv, env_ids: torch.Tensor, variant_context: str = "assembly_variants"
):
    """Seat the NIST board under the already-placed fixed asset.

    Inverse of the board-first placement: solves the board root so ``board ∘ keypoint`` matches the
    fixed asset's current pose. Run after :func:`reset_variant_fixed_asset_uniform`.
    """
    nistboard: RigidObject = env.scene["nistboard"]
    fixed_asset: Articulation | RigidObject = env.scene["fixed_asset"]
    variants = assembly_variant_context(env, variant_context)

    fixed_pos = wp.to_torch(fixed_asset.data.root_pos_w)[env_ids]
    fixed_quat = wp.to_torch(fixed_asset.data.root_quat_w)[env_ids]
    board_pos, board_quat = variants.subtract("board", fixed_pos, fixed_quat, env_ids)
    nistboard.write_root_pose_to_sim(torch.cat([board_pos, board_quat], dim=1), env_ids=env_ids)
    nistboard.write_root_velocity_to_sim(
        torch.zeros_like(wp.to_torch(nistboard.data.root_vel_w)[env_ids]), env_ids=env_ids
    )


_POSE_NOISE_CACHE: dict[int, UniformPoseNoise] = {}


def _sweep_assembly_fraction(lo: float, hi: float, step: float = 0.001) -> Generator[tuple[float, float]]:
    """Yield ``(frac, frac)`` pairs that bounce between *lo* and *hi*."""
    frac = lo
    increasing = True
    while True:
        frac += step if increasing else -step
        if frac >= hi or frac <= lo:
            increasing = not increasing
        yield (frac, frac)


def reset_variant_held_asset_on_fixed_asset(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    assembly_fraction_range: tuple[float, float],
    fixed_asset_cfg: SceneEntityCfg,
    held_asset_cfg: SceneEntityCfg,
    pose_noise: UniformPoseNoiseCfg | None = None,
    debug_term: bool = False,
    variant_context: str = "assembly_variants",
    align_entry_yaw: bool = False,
):
    """Seat the held asset somewhere along the assembly path of the fixed asset.

    Samples a fraction of the way along ``assembly_profile`` — ``0`` fully assembled, ``1`` at the
    point where the held asset enters the fixed one — and writes the held asset so its
    ``held_asset_align_offset`` lands on the sampled pose.

    Args:
        assembly_fraction_range: ``(lo, hi)`` fraction range to sample. Values above ``1`` continue
            past the entry along the same direction.
        fixed_asset_cfg: The asset the path is measured against.
        held_asset_cfg: The asset being placed.
        pose_noise: Extra uniform pose noise on top of the sampled path pose, in the fixed asset
            frame — position [m] and euler angles [rad]. ``None`` places exactly on the path. The
            profile's own per-segment ``start_sampler`` still applies; this stacks on top of it.
        align_entry_yaw: Preserve the sampled profile yaw for keyed variants. Their tilt noise
            is applied in the insertion frame so the equivalent entry yaw is retained.
        debug_term: Sweep the fraction range back and forth, rendering each step, instead of
            drawing one sample. Development aid only.
    """
    variants = assembly_variant_context(env, variant_context)
    keyed = variants.keyed_entry[variants.variant_ids[env_ids].long()] if align_entry_yaw else None
    noise = None
    if pose_noise is not None:
        noise = _POSE_NOISE_CACHE.get(id(pose_noise))
        if noise is None:
            noise = pose_noise.class_type(pose_noise)
            _POSE_NOISE_CACHE[id(pose_noise)] = noise

    fixed_asset: RigidObject = env.scene[fixed_asset_cfg.name]
    held_asset: Articulation = env.scene[held_asset_cfg.name]

    fractions = _sweep_assembly_fraction(*assembly_fraction_range) if debug_term else iter([assembly_fraction_range])
    for frac_range in fractions:
        pos_offset, quat_offset = variants.sample_profile(frac_range, env_ids)
        if noise is not None:
            # Same convention as the profile's own start samplers: the align point is displaced in
            # the fixed asset frame and the part is tilted about that displaced point.
            noise_pos, noise_quat = noise(len(env_ids), env.device, preserve_yaw=keyed)
            pos_offset = pos_offset + noise_pos
            noisy_quat = math_utils.quat_mul(noise_quat, quat_offset)
            if keyed is not None:
                noisy_quat = torch.where(keyed[:, None], math_utils.quat_mul(quat_offset, noise_quat), noisy_quat)
            quat_offset = noisy_quat
        fixed_root_pos_w = wp.to_torch(fixed_asset.data.root_pos_w)
        fixed_root_quat_w = wp.to_torch(fixed_asset.data.root_quat_w)
        pos, quat = math_utils.combine_frame_transforms(
            fixed_root_pos_w[env_ids], fixed_root_quat_w[env_ids], pos_offset, quat_offset
        )
        pose = torch.cat(variants.subtract_sampled_keypoint("held_align", pos, quat, env_ids), dim=1)
        vel = wp.to_torch(held_asset.data.default_root_state)[env_ids, 7:]
        held_asset.write_root_pose_to_sim(pose, env_ids=env_ids)
        held_asset.write_root_com_velocity_to_sim(vel, env_ids=env_ids)
        if debug_term:
            env.sim.render()


class sample_settled_asset_pose(ManagerTermBase):
    """Sample held-asset resting poses collected before reset-state generation."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._held_asset: RigidObject = env.scene[cfg.params["held_asset_cfg"].name]
        self._settled_poses: torch.Tensor | None = None

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor,
        held_asset_cfg: SceneEntityCfg,
        drop_term: EventTermCfg,
        scene_assets: list[str],
        num_steps: int = 20,
    ) -> None:
        if env_ids.numel() == 0:
            return
        if self._settled_poses is None:
            self._precollect()

        variant_ids = self._held_asset.mesh_variant_ids.torch[env_ids].long()
        assert self._settled_poses is not None
        pose_ids = torch.randint(self._settled_poses.shape[1], (len(env_ids),), device=env.device)
        pose = self._settled_poses[variant_ids, pose_ids]
        pose[:, :3] += env.scene.env_origins[env_ids]
        self._held_asset.write_root_link_pose_to_sim(pose, env_ids=env_ids)
        self._held_asset.write_root_com_velocity_to_sim(
            torch.zeros_like(self._held_asset.data.root_com_vel_w.torch[env_ids]), env_ids=env_ids
        )

    def _precollect(self) -> None:
        env = self._env
        drop_term: EventTermCfg = self.cfg.params["drop_term"]
        scene_assets: list[str] = self.cfg.params["scene_assets"]
        num_steps: int = self.cfg.params["num_steps"]
        num_variants = self._held_asset.num_mesh_variants
        poses_per_variant = max(env.num_envs // num_variants, 1)
        num_poses = poses_per_variant * num_variants
        all_env_ids = torch.arange(env.num_envs, device=env.device)
        banked = sorted((set(env.scene._articulations) | set(env.scene._rigid_objects)) & set(scene_assets))
        snapshot = reset_state.get_reset_state(env, all_env_ids, banked, is_relative=True)
        settled_poses = torch.empty((num_poses, 7), device=env.device)

        # Park only configured assets so pickup poses can settle on fixed supports that remain in place.
        for name in banked:
            if name == self.cfg.params["held_asset_cfg"].name:
                continue
            asset = env.scene[name]
            pose = asset.data.root_link_pose_w.torch.clone()
            pose[:, 2] = env.scene.env_origins[:, 2] + 5.0
            asset.write_root_link_pose_to_sim(pose, env_ids=all_env_ids)
            asset.write_root_com_velocity_to_sim(torch.zeros_like(asset.data.root_com_vel_w.torch), env_ids=all_env_ids)

        substeps = 1 if env.sim.physics_manager.handles_decimation() else env.cfg.decimation
        for start in range(0, num_poses, env.num_envs):
            variant_ids = (torch.arange(env.num_envs, device=env.device) + start).remainder(num_variants)
            self._held_asset.write_mesh_variant_to_sim(variant_ids.to(torch.int32), all_env_ids)
            apply_variant_asset_properties(env, all_env_ids, held_only=True)
            drop_term.func(env, all_env_ids, **drop_term.params)
            for _ in range(num_steps * substeps):
                env.sim.step(render=False)
            env.scene.update(dt=env.step_dt)

            count = min(env.num_envs, num_poses - start)
            pose = self._held_asset.data.root_link_pose_w.torch[:count].clone()
            pose[:, :3] -= env.scene.env_origins[:count]
            settled_poses[start : start + count] = pose

        reset_state.set_reset_state(env, snapshot, all_env_ids, banked, is_relative=True)
        apply_variant_asset_properties(env, all_env_ids)

        self._settled_poses = settled_poses.view(poses_per_variant, num_variants, 7).transpose(0, 1).contiguous()


def reset_variant_held_asset_in_gripper(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    holding_body_cfg: SceneEntityCfg,
    held_asset_cfg: SceneEntityCfg,
    held_asset_inhand_range: dict[str, tuple[float, float]],
    gripper_grasp_offset: Offset,
    variant_context: str = "assembly_variants",
):
    robot: Articulation = env.scene[holding_body_cfg.name]
    held_asset: Articulation = env.scene[held_asset_cfg.name]

    end_effector_quat_w = wp.to_torch(robot.data.body_link_quat_w)[env_ids, holding_body_cfg.body_ids].view(-1, 4)
    end_effector_pos_w = wp.to_torch(robot.data.body_link_pos_w)[env_ids, holding_body_cfg.body_ids].view(-1, 3)
    grasp_pos_w, grasp_quat_w = gripper_grasp_offset.combine(end_effector_pos_w, end_effector_quat_w)

    # Randomize the grasp target (at the grasp point) BEFORE solving for the asset root, so the
    # pose noise pivots about the grasp point and the graspable frame stays coincident with the
    # gripper. Applying the noise to the root pose afterward rotates about the (offset) root, which
    # swings the graspable point off the gripper — the asset stops being held at the grasp point.
    range_list = [held_asset_inhand_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
    ranges = torch.tensor(range_list, device=env.device)
    samples = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=env.device)
    grasp_pos_w, grasp_quat_w = math_utils.combine_frame_transforms(
        grasp_pos_w,
        grasp_quat_w,
        samples[:, :3],
        math_utils.quat_from_euler_xyz(samples[:, 3], samples[:, 4], samples[:, 5]),
    )

    variants = assembly_variant_context(env, variant_context)
    new_pos_w, new_quat_w = variants.subtract_sampled_keypoint("held_grasp_point", grasp_pos_w, grasp_quat_w, env_ids)

    held_asset.write_root_link_pose_to_sim(torch.cat([new_pos_w, new_quat_w], dim=1), env_ids=env_ids)  # type: ignore
    held_asset.write_root_com_velocity_to_sim(
        wp.to_torch(held_asset.data.default_root_state)[env_ids, 7:], env_ids=env_ids
    )  # type: ignore


def grasp_variant_held_asset(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    robot_cfg: SceneEntityCfg,
    collision_cfg: CollisionAnalyzerCfg,
    gripper_grasp_offset: Offset,
    flexible_angle: bool = True,
    gripper_kinematics: ParallelGripperKinematicsCfg | None = None,
    pad_window_xz: tuple[tuple[float, float], tuple[float, float]] | None = None,
) -> None:
    """Fit the jaws around the sampled part in the gripper frame.

    A pad window supplies x and z bounds [m] of the swept fingers. The symmetric
    opening clears the widest point inside it, including lateral offset.
    """
    robot: Articulation = env.scene[robot_cfg.name]
    collision = collision_cfg.func
    held = collision.asset
    wrist = robot.data.body_link_pose_w.torch[env_ids][:, robot_cfg.body_ids].view(-1, 7)
    grasp_pos, grasp_quat = gripper_grasp_offset.combine(wrist[:, :3], wrist[:, 3:])
    held_pos, held_quat = math_utils.subtract_frame_transforms(
        grasp_pos, grasp_quat, held.data.root_link_pos_w.torch[env_ids], held.data.root_link_quat_w.torch[env_ids]
    )
    points = collision.local_pts[held.mesh_variant_ids.torch[env_ids].long(), 0]
    points = math_utils.transform_points(points, held_pos, held_quat)
    half_widths = points[..., 1].abs()
    aperture = half_widths.amax(dim=1, keepdim=True)
    if pad_window_xz is not None:
        (x_min, x_max), (z_min, z_max) = pad_window_xz
        x, z = points[..., 0], points[..., 2]
        in_window = (x >= x_min) & (x <= x_max) & (z >= z_min) & (z <= z_max)
        pad_aperture = half_widths.masked_fill(~in_window, 0.0).amax(dim=1, keepdim=True)
        aperture = torch.where(in_window.any(dim=1, keepdim=True), pad_aperture, aperture)
    aperture *= 1.05
    limits = robot.data.joint_pos_limits.torch[env_ids][:, robot_cfg.joint_ids]
    if gripper_kinematics is not None and gripper_kinematics.link_length:
        # Convert every linked joint limit into the driven joint's coordinates before fitting the jaws.
        multipliers = limits.new_tensor(gripper_kinematics.joint_multipliers)
        driven_limits = limits / multipliers[None, :, None]
        lower = driven_limits.amin(dim=2).amax(dim=1, keepdim=True)
        upper = driven_limits.amax(dim=2).amin(dim=1, keepdim=True)
        offset, length = gripper_kinematics.half_width_offset, gripper_kinematics.link_length
        minimum = aperture.clamp(min=offset + length * lower.sin(), max=offset + length * upper.sin())
        opening = (
            torch.lerp(minimum, offset + length * upper.sin(), torch.rand_like(minimum)) if flexible_angle else minimum
        )
        joint_pos = torch.asin(((opening - offset) / length).clamp(-1.0, 1.0)).clamp(lower, upper) * multipliers
    else:
        minimum = aperture.clamp(min=limits[:, :, 0], max=limits[:, :, 1])
        joint_pos = (
            torch.lerp(minimum, limits[:, :, 1], torch.rand((len(env_ids), 1), device=env.device))
            if flexible_angle
            else minimum
        )

    robot.write_joint_position_to_sim(joint_pos, robot_cfg.joint_ids, env_ids)  # type: ignore


class settle_variant_grasp(ManagerTermBase):
    """Close the Franka and bank only grasps that hold the insertion point near its sampled start.

    Physics advances every world. Save the scene first, restore it afterwards, and
    retain the settled robot and part state only for accepted candidates.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self.is_valid = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor,
        robot_cfg: SceneEntityCfg,
        reset_assets: list[str],
        collision_cfg: CollisionAnalyzerCfg,
    ) -> None:
        # The pad window estimates the opening. Check the rest of the gripper
        # and scene geometry before closing around the candidate.
        self.is_valid[env_ids] = False
        env_ids = env_ids[collision_cfg.func(env, env_ids)]
        if not env_ids.numel():
            return
        robot: Articulation = env.scene[robot_cfg.name]
        held: RigidObject = env.scene["held_asset"]
        fixture_contact = env.scene["assembly_contact"]
        variants = assembly_variant_context(env)
        all_ids = torch.arange(env.num_envs, device=env.device)
        original = reset_state.get_reset_state(env, all_ids, reset_assets)
        targets = robot.actuators.target_command
        original_target = targets.position.torch[env_ids].clone()
        close_target = robot.data.joint_pos.torch[env_ids].clone()
        close_target[:, robot_cfg.joint_ids] = 0.0
        settled_assets = [robot_cfg.name, "held_asset"]

        point_b = variants.held_alignment_point_near_entry(env_ids)
        start_quat = held.data.root_quat_w.torch[env_ids]
        start_yaw = math_utils.euler_xyz_from_quat(start_quat)[2]
        start_point = held.data.root_pos_w.torch[env_ids] + math_utils.quat_apply(start_quat, point_b)
        keyed = variants.keyed_entry[variants.variant_ids[env_ids].long()]
        keyed_ids = env_ids[keyed]
        valid = torch.ones(len(env_ids), device=env.device, dtype=torch.bool)
        previous_contact = torch.zeros_like(valid)

        # Support the part while the jaws close, then verify the grasp under gravity.
        close_steps = math.ceil(0.5 / env.step_dt)
        settle_steps = close_steps + math.ceil(0.4 / env.step_dt)
        substeps = 1 if env.sim.physics_manager.handles_decimation() else env.cfg.decimation
        targets.set_position_index(value=close_target, env_ids=env_ids)
        try:
            gravity = torch.tensor(env.sim.cfg.gravity, device=env.device)
            support_force = -held.data.body_mass.torch[env_ids, :, None] * gravity
            for step in range(settle_steps):
                for _ in range(substeps):
                    if step < close_steps:
                        # Support the part during closure so it cannot drop before the
                        # jaws arrive. Settling runs under full gravity.
                        held.instantaneous_wrench_composer.add_forces_and_torques_index(
                            forces=support_force, env_ids=env_ids, is_global=True
                        )
                    env.scene.write_data_to_sim()
                    env.sim.step(render=False)
                env.scene.update(dt=env.step_dt)

                quat = held.data.root_quat_w.torch[env_ids]
                tip = held.data.root_pos_w.torch[env_ids] + math_utils.quat_apply(quat, point_b)
                valid &= (tip - start_point).norm(dim=-1) <= 0.005
                valid &= ~solver_reset_required(env)[env_ids]
                yaw = math_utils.euler_xyz_from_quat(quat)[2]
                yaw_drift = math_utils.wrap_to_pi(yaw - start_yaw).abs()
                valid &= ~keyed | (yaw_drift <= math.radians(1.0))
                if step >= close_steps:
                    contact_forces = fixture_contact.data.force_matrix_w.torch[env_ids]
                    supported = contact_forces.norm(dim=-1).flatten(1).amax(dim=1) > 0.05
                    valid &= ~supported
                    contact = bilateral_target_contact(env, 0.05, env_ids)
                    if step == settle_steps - 1:
                        valid &= previous_contact & contact
                        if keyed_ids.numel():
                            # Validate the banked heading against the entry as well as the sampled start.
                            valid[keyed] &= variants.held_entry_yaw_error(keyed_ids) <= math.radians(1.0)
                    previous_contact = contact

            self.is_valid[env_ids] = valid & previous_contact
            accepted_ids = env_ids[self.is_valid[env_ids]]
            settled = reset_state.get_reset_state(env, accepted_ids, settled_assets, is_relative=True)
        finally:
            reset_state.set_reset_state(env, original, all_ids, reset_assets, select_variants=False)
            targets.set_position_index(value=original_target, env_ids=env_ids)
            env.scene.write_data_to_sim()

        if accepted_ids.numel():
            reset_state.set_reset_state(
                env, settled, accepted_ids, settled_assets, is_relative=True, select_variants=False
            )


class reset_variant_end_effector_around_asset(ManagerTermBase):
    """Drive the gripper onto a sampled pose around an asset with a differential IK solve.

    Reports whether each solve actually landed on its target through :attr:`is_valid`, which
    :class:`~isaaclab_tasks.contrib.nist.utils.ChainedResetTerms` collects and the reset
    accumulator uses to reject the state instead of banking a missed grasp.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        fixed_asset_cfg: SceneEntityCfg = cfg.params.get("fixed_asset_cfg")  # type: ignore
        fixed_asset_offset: str = cfg.params.get("fixed_asset_offset")  # type: ignore
        pose_range_b: dict[str, tuple[float, float]] | str = cfg.params.get("pose_range_b")  # type: ignore
        robot_ik_cfg: SceneEntityCfg = cfg.params.get("robot_ik_cfg", SceneEntityCfg("robot"))
        robot_ik_body_offset: Offset = cfg.params.get("robot_ik_body_offset")  # type: ignore

        self.variants = assembly_variant_context(env, cfg.params.get("variant_context", "assembly_variants"))
        range_list = (
            None
            if isinstance(pose_range_b, str)
            else [pose_range_b.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
        )
        self.ranges = pose_range_b if range_list is None else torch.tensor(range_list, device=env.device)
        self.fixed_asset: Articulation | RigidObject = env.scene[fixed_asset_cfg.name]
        self.fixed_asset_offset = fixed_asset_offset
        self.robot: Articulation = env.scene[robot_ik_cfg.name]
        self.robot_ik_body_offset: Offset = robot_ik_body_offset
        self.joint_ids = (
            list(range(self.robot.num_joints))[robot_ik_cfg.joint_ids]
            if isinstance(robot_ik_cfg.joint_ids, slice)
            else robot_ik_cfg.joint_ids
        )
        if len(robot_ik_cfg.body_ids) != 1:
            raise ValueError("Reset IK requires exactly one end-effector body.")
        self.body_id = robot_ik_cfg.body_ids[0]
        self.jacobian_body_id = self.body_id - 1 if self.robot.is_fixed_base else self.body_id
        self.jacobian_joint_ids = [joint + self.robot.num_base_dofs for joint in self.joint_ids]
        self.ik_cfg = DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls")
        self.is_physx = "physx" in type(env.sim.physics_manager).__name__.lower()
        self.is_valid = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        """Whether the last solve for each env reached its target within ``pose_tolerance``."""

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor,
        fixed_asset_cfg: SceneEntityCfg,
        fixed_asset_offset: str,
        pose_range_b: dict[str, tuple[float, float]] | str,
        robot_ik_cfg: SceneEntityCfg,
        robot_ik_body_offset: Offset,
        upright_gripper: bool = False,
        match_free_yaw: bool = False,
        ik_iterations: tuple[int, int] = (5, 10),
        pose_tolerance: tuple[float, float] | None = None,
        variant_context: str = "assembly_variants",
    ) -> None:
        """Solve the gripper onto a pose sampled around ``fixed_asset_offset``.

        Args:
            fixed_asset_cfg: Asset the target pose is sampled around. Not necessarily the fixed
                asset — the strategies that grasp a part already on the board point this at the
                held asset.
            fixed_asset_offset: Keypoint on that asset the sample is centered on.
            pose_range_b: Per-axis ``(min, max)`` sample ranges about the keypoint, keys
                ``x``/``y``/``z`` [m] and ``roll``/``pitch``/``yaw`` [rad].
            robot_ik_cfg: The robot, its IK joints and the body being solved for.
            robot_ik_body_offset: Grasp frame of the gripper relative to that body.
            upright_gripper: Keep only the keypoint's yaw, so the sample is taken about a frame
                that is upright in the robot root frame rather than tilted with the asset.
            match_free_yaw: Use the nearest wrist yaw for round parts with a free axial grasp.
            ik_iterations: ``(lo, hi)`` range the per-env iteration count is drawn from. Each
                iteration takes a quarter step, so the residual shrinks by ~0.75 per iteration.
            pose_tolerance: ``(position [m], orientation [rad])`` residual above which the solve is
                reported through :attr:`is_valid` as having missed. ``None`` reports every solve as
                valid, keeping whatever pose the iteration budget reached.
        """
        fixed_keypoint_pos_w, fixed_keypoint_quat_w = self.variants.apply(
            self.fixed_asset_offset, self.fixed_asset, env_ids
        )
        ranges = self.variants.pose_range(self.ranges, env_ids) if isinstance(self.ranges, str) else self.ranges
        samples = math_utils.sample_uniform(ranges[..., 0], ranges[..., 1], (len(env_ids), 6), device=env.device)
        robot_root_pos_w = wp.to_torch(self.robot.data.root_link_pos_w)[env_ids]
        robot_root_quat_w = wp.to_torch(self.robot.data.root_link_quat_w)[env_ids]
        if self.fixed_asset_offset == "held_grasp_middle" and not upright_gripper:
            gripper_quat_w = math_utils.quat_mul(
                self.robot.data.body_link_quat_w.torch[env_ids, self.body_id],
                self.robot_ik_body_offset.quat_t(env.device).expand(len(env_ids), -1),
            )
            fixed_keypoint_pos_w, fixed_keypoint_quat_w = self.variants.closest_grasp_middle(
                gripper_quat_w, env_ids, match_free_yaw=match_free_yaw
            )
        grasp_reference_quat_w = fixed_keypoint_quat_w
        if upright_gripper:
            grasp_reference_quat_b = math_utils.quat_mul(math_utils.quat_inv(robot_root_quat_w), grasp_reference_quat_w)
            # The jaws close along the reference frame's y, so its x has to lie along the part's
            # long axis -- its local z for every variant here -- flattened into the horizontal
            # plane. Reading the frame's own yaw instead only agrees with that while the part
            # stands upright: once it is lying down the euler split puts the tilt in roll or pitch
            # depending on which way it fell, the yaw comes out zero either way, and the gripper
            # ends up closing along the part as often as across it. A part still standing on end
            # projects to nothing, leaving the yaw free, which is what it should be.
            long_axis_b = math_utils.quat_apply(
                grasp_reference_quat_b, torch.tensor([0.0, 0.0, 1.0], device=env.device).expand(len(env_ids), 3)
            )
            yaw = torch.atan2(long_axis_b[:, 1], long_axis_b[:, 0])
            zero = torch.zeros_like(yaw)
            grasp_reference_quat_w = math_utils.quat_mul(
                robot_root_quat_w, math_utils.quat_from_euler_xyz(zero, zero, yaw)
            )
        # for those non_reset_id, we will let ik solve for its current position
        grasp_pos_w, grasp_quat_w = math_utils.combine_frame_transforms(
            fixed_keypoint_pos_w,
            grasp_reference_quat_w,
            samples[:, :3],
            math_utils.quat_from_euler_xyz(samples[:, 3], samples[:, 4], samples[:, 5]),
        )
        body_pos_w, body_quat_w = self.robot_ik_body_offset.subtract(grasp_pos_w, grasp_quat_w)

        pos_b, quat_b = math_utils.subtract_frame_transforms(
            robot_root_pos_w, robot_root_quat_w, body_pos_w, body_quat_w
        )
        # This term owns a reset target for a subset, rather than an action for every world.
        controller = DifferentialIKController(self.ik_cfg, len(env_ids), env.device)
        controller.set_command(torch.cat([pos_b, quat_b], dim=1))
        root_rotation_inv = math_utils.matrix_from_quat(math_utils.quat_inv(robot_root_quat_w))

        # Error Rate 75% ^ 10 = 0.05 (final error)
        lo, hi = ik_iterations
        k = int(torch.randint(low=lo, high=hi + 1, size=(1,)).item())
        # Clamp every write to the joint limits: unconstrained DLS steps walk joints past
        # their limits near workspace edges, and beyond-limit states written to sim produce
        # huge limit-constraint impulses (NaN on the mjwarp Newton solver at first step).
        limits = wp.to_torch(self.robot.data.joint_pos_limits)[env_ids][:, self.joint_ids]
        for _ in range(k):
            body_pose = self.robot.data.body_link_pose_w.torch[env_ids, self.body_id]
            current_pos_b, current_quat_b = math_utils.subtract_frame_transforms(
                robot_root_pos_w, robot_root_quat_w, body_pose[:, :3], body_pose[:, 3:]
            )
            jacobian = self.robot.data.body_link_jacobian_w.torch[env_ids, self.jacobian_body_id]
            jacobian = jacobian[:, :, self.jacobian_joint_ids]
            jacobian[:, :3] = root_rotation_inv @ jacobian[:, :3]
            jacobian[:, 3:] = root_rotation_inv @ jacobian[:, 3:]
            joint_pos = wp.to_torch(self.robot.data.joint_pos)[env_ids][:, self.joint_ids]
            target = controller.compute(current_pos_b, current_quat_b, jacobian, joint_pos)
            self.robot.write_joint_position_to_sim(
                position=torch.clamp(joint_pos + 0.25 * (target - joint_pos), limits[..., 0], limits[..., 1]),
                joint_ids=self.joint_ids,
                env_ids=env_ids,  # type: ignore
            )

        # A target near a workspace edge, a singularity, or a joint limit is one the DLS steps
        # never reach however long they run, so the iteration budget alone does not guarantee the
        # gripper ended up where it was sent. Measure the residual and let the caller drop the env.
        if pose_tolerance is None:
            self.is_valid[env_ids] = True
        else:
            body_pose = self.robot.data.body_link_pose_w.torch[env_ids, self.body_id]
            reached_pos_b, reached_quat_b = math_utils.subtract_frame_transforms(
                robot_root_pos_w, robot_root_quat_w, body_pose[:, :3], body_pose[:, 3:]
            )
            pos_error = torch.norm(reached_pos_b - pos_b, dim=-1)
            rot_error = math_utils.quat_error_magnitude(reached_quat_b, quat_b)
            self.is_valid[env_ids] = (pos_error < pose_tolerance[0]) & (rot_error < pose_tolerance[1])

        if self.is_physx:
            self.robot.root_physx_view.get_jacobians()


# @torch.jit.script


@wp.struct
class _VariantContact:
    stiffness: wp.array2d(dtype=wp.float32)
    friction: wp.array2d(dtype=wp.float32)
    damping: wp.array2d(dtype=wp.float32)
    restitution: wp.array2d(dtype=wp.float32)
    samples: wp.array2d(dtype=wp.vec3f)


@wp.func
def _write_variant_contact(contact: _VariantContact, env_id: int, shape: int, friction: float):
    contact.friction[env_id, shape] = friction
    contact.damping[env_id, shape] = 2.0 * contact.samples[env_id, shape][1] * wp.sqrt(contact.stiffness[env_id, shape])
    contact.restitution[env_id, shape] = contact.samples[env_id, shape][2]


@wp.kernel
def _apply_variant_properties(
    env_ids: wp.array(dtype=Any),
    fixed_variant_ids: wp.array(dtype=wp.int32),
    held_variant_ids: wp.array(dtype=wp.int32),
    update_fixed: bool,
    fixed: _VariantContact,
    held: _VariantContact,
    acrylic: wp.array(dtype=wp.bool),
    acrylic_friction: wp.array2d(dtype=wp.float32),
    held_bodies: wp.array(dtype=wp.int32),
    mass_samples: wp.array2d(dtype=wp.float32),
    com_samples: wp.array(dtype=wp.vec3f),
    mass: wp.array(dtype=wp.float32),
    inv_mass: wp.array(dtype=wp.float32),
    inertia: wp.array(dtype=wp.mat33f),
    inv_inertia: wp.array(dtype=wp.mat33f),
    com: wp.array(dtype=wp.vec3f),
):
    selection, shape = wp.tid()
    env_id = int(env_ids[selection])
    if update_fixed and shape < fixed.friction.shape[1]:
        friction = fixed.samples[env_id, shape][0]
        if acrylic[fixed_variant_ids[env_id]]:
            friction = acrylic_friction[env_id, shape]
        _write_variant_contact(fixed, env_id, shape, friction)
    if shape < held.friction.shape[1]:
        _write_variant_contact(held, env_id, shape, held.samples[env_id, shape][0])
    if shape == 0:
        body = held_bodies[env_id]
        scale = mass_samples[env_id, held_variant_ids[env_id]]
        inverse_scale = 1.0 / scale
        mass[body] *= scale
        inv_mass[body] *= inverse_scale
        inertia[body] = inertia[body] * scale
        inv_inertia[body] = inv_inertia[body] * inverse_scale
        com[body] += com_samples[env_id]


_PropertyDistribution = tuple[tuple[float, float], Literal["uniform", "log_uniform"]]


class randomize_variant_asset_properties(ManagerTermBase):
    """Sample once during initialization and apply the properties of freshly selected meshes."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        params = cfg.params
        fixed_asset = env.scene[params["fixed_asset_cfg"].name]
        self._held_asset = env.scene[params["held_asset_cfg"].name]
        self._manager = env.sim.backend_manager
        model = self._manager.backend.model
        damping = params["damping_ratio"]
        restitution = params["restitution"]
        fixed = self._contact(fixed_asset, model, params["fixed_friction"], damping, restitution)
        held = self._contact(self._held_asset, model, params["held_friction"], damping, restitution)
        self._held_shapes = max(held.friction.shape[1], 1)
        self._max_shapes = max(fixed.friction.shape[1], self._held_shapes)
        acrylic_variants = params["acrylic_variants"]
        acrylic = wp.array(
            [name in acrylic_variants for name in ASSEMBLY_VARIANT_NAMES], dtype=wp.bool, device=self.device
        )
        acrylic_samples = wp.from_torch(self._sample(params["acrylic_friction"], fixed.friction.shape))
        overrides = params["mass_scale_overrides"] or {}
        mass_samples = torch.stack(
            [
                self._sample(overrides.get(name, params["mass_scale"]), (env.num_envs,))
                for name in ASSEMBLY_VARIANT_NAMES
            ],
            dim=-1,
        )
        com_samples = wp.from_torch(self._sample(params["com_offset"], (env.num_envs, 3)), dtype=wp.vec3f)
        self._fixed_variant_ids = fixed_asset.mesh_variant_ids.warp
        self._held_variant_ids = self._held_asset.mesh_variant_ids.warp
        self._kernel_inputs = (
            fixed,
            held,
            acrylic,
            acrylic_samples,
            self._held_asset._variant_body_indices,
            wp.from_torch(mass_samples),
            com_samples,
            model.body_mass,
            model.body_inv_mass,
            model.body_inertia,
            model.body_inv_inertia,
            model.body_com,
        )
        self._all_env_ids = torch.arange(env.num_envs, device=self.device)

    def _sample(self, cfg: _PropertyDistribution, shape: tuple[int, ...]) -> torch.Tensor:
        (low, high), distribution = cfg
        if distribution == "uniform":
            return math_utils.sample_uniform(low, high, shape, device=self.device)
        if distribution == "log_uniform" and low > 0.0:
            return math_utils.sample_log_uniform(low, high, shape, device=self.device)
        raise ValueError(f"Invalid property distribution {cfg!r}.")

    def _contact(
        self,
        asset: RigidObject,
        model,
        friction: _PropertyDistribution,
        damping: _PropertyDistribution,
        restitution: _PropertyDistribution,
    ) -> _VariantContact:
        view = asset._root_view
        contact = _VariantContact()
        contact.stiffness = view.get_attribute("shape_material_ke", model)[:, 0]
        contact.friction = view.get_attribute("shape_material_mu", model)[:, 0]
        contact.damping = view.get_attribute("shape_material_kd", model)[:, 0]
        contact.restitution = view.get_attribute("shape_material_restitution", model)[:, 0]
        shape = contact.friction.shape
        samples = torch.stack([self._sample(cfg, shape) for cfg in (friction, damping, restitution)], dim=-1)
        contact.samples = wp.from_torch(samples, dtype=wp.vec3f)
        return contact

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor | slice | None,
        fixed_asset_cfg: SceneEntityCfg,
        held_asset_cfg: SceneEntityCfg,
        held_friction: _PropertyDistribution,
        fixed_friction: _PropertyDistribution,
        damping_ratio: _PropertyDistribution,
        restitution: _PropertyDistribution,
        mass_scale: _PropertyDistribution,
        com_offset: _PropertyDistribution,
        acrylic_variants: tuple[str, ...],
        acrylic_friction: _PropertyDistribution,
        mass_scale_overrides: dict[str, _PropertyDistribution] | None = None,
    ) -> None:
        if env_ids is None:
            env_ids = self._all_env_ids
        elif isinstance(env_ids, slice):
            env_ids = self._all_env_ids[env_ids]
        self.apply(env_ids)

    def apply(self, env_ids: torch.Tensor, *, held_only: bool = False) -> None:
        """Apply cached properties once to the meshes just selected for these rows."""
        if not env_ids.numel():
            return
        stream = wp.stream_from_torch(torch.cuda.current_stream(self.device)) if env_ids.is_cuda else None
        wp.launch(
            _apply_variant_properties,
            dim=(env_ids.numel(), self._held_shapes if held_only else self._max_shapes),
            inputs=[
                wp.from_torch(env_ids),
                self._fixed_variant_ids,
                self._held_variant_ids,
                not held_only,
                *self._kernel_inputs,
            ],
            device=self.device,
            stream=stream,
        )
        self._held_asset.data._reset_body_com_pose_b_dependents()
        self._manager.add_model_change(ModelFlags.SHAPE_PROPERTIES | ModelFlags.BODY_INERTIAL_PROPERTIES)


def apply_variant_asset_properties(env: ManagerBasedRLEnv, env_ids: torch.Tensor, held_only: bool = False) -> None:
    """Run the same reset term after an internal swap outside the event-manager reset sequence."""
    env.event_manager.get_term_cfg("variant_properties").func.apply(env_ids, held_only=held_only)
