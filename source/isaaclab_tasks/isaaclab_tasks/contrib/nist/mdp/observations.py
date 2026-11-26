# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Factory observations for static and reset-selectable assemblies."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import warp as wp

from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.sim.utils import resolve_matching_prims_from_source
from isaaclab.utils.math import quat_apply_inverse

from ..assembly_keypoints import KeyPointCfg
from ..utils.pose_offset import Offset
from .assembly_variants import (
    _evaluate_insertion,
    assembly_variant_context,
    insertion_axis_and_mode,
    pack_insertion_geometry,
)

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv
    from isaaclab.managers import ObservationTermCfg


_IDENTITY_OFFSET = Offset()


def visual_auxiliary_targets(env: ManagerBasedRLEnv, robot_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return the movable part's root position in the robot base frame and the current assembly index."""
    variants = assembly_variant_context(env)
    robot = env.scene[robot_cfg.name].data
    offset_w = variants.held_asset.data.root_link_pos_w.torch - robot.root_link_pos_w.torch
    position_b = quat_apply_inverse(robot.root_link_quat_w.torch, offset_w)
    return torch.cat((position_b, variants.variant_ids.reshape(-1, 1).to(position_b.dtype)), dim=-1)


@wp.kernel
def _scene_point_cloud_in_root_frame(
    fixed_points: wp.array2d(dtype=wp.vec3f),
    held_points: wp.array2d(dtype=wp.vec3f),
    robot_points: wp.array(dtype=wp.vec3f),
    robot_body_ids: wp.array(dtype=wp.int32),
    variant_ids: wp.array(dtype=wp.int32),
    fixed_poses: wp.array2d(dtype=wp.transformf),
    held_poses: wp.array2d(dtype=wp.transformf),
    robot_poses: wp.array2d(dtype=wp.transformf),
    root_poses: wp.array(dtype=wp.transformf),
    point_counts: wp.vec3i,
    output: wp.array2d(dtype=wp.vec3f),
):
    env_id, point_id = wp.tid()
    fixed_end = point_counts[0]
    held_end = fixed_end + point_counts[1]

    if point_id < fixed_end:
        local_point = fixed_points[variant_ids[env_id], point_id]
        point_w = wp.transform_point(fixed_poses[env_id, 0], local_point)
    elif point_id < held_end:
        held_point_id = point_id - fixed_end
        local_point = held_points[variant_ids[env_id], held_point_id]
        point_w = wp.transform_point(held_poses[env_id, 0], local_point)
    else:
        robot_point_id = point_id - held_end
        local_point = robot_points[robot_point_id]
        point_w = wp.transform_point(robot_poses[env_id, robot_body_ids[robot_point_id]], local_point)

    root_pose = root_poses[env_id]
    root_pos = wp.transform_get_translation(root_pose)
    root_quat = wp.transform_get_rotation(root_pose)
    output[env_id, point_id] = wp.quat_rotate_inv(root_quat, point_w - root_pos)


@wp.kernel
def _asset_link_velocity_in_root_frame(
    target_velocities: wp.array2d(dtype=wp.spatial_vectorf),
    target_poses: wp.array2d(dtype=wp.transformf),
    root_poses: wp.array(dtype=wp.transformf),
    target_body_idx: int,
    has_offset: bool,
    offset: wp.vec3f,
    output: wp.array(dtype=wp.spatial_vectorf),
):
    env_id = wp.tid()
    velocity = target_velocities[env_id, target_body_idx]
    linear_velocity = wp.spatial_top(velocity)
    angular_velocity = wp.spatial_bottom(velocity)
    if has_offset:
        target_quat = wp.transform_get_rotation(target_poses[env_id, target_body_idx])
        linear_velocity += wp.cross(angular_velocity, wp.quat_rotate(target_quat, offset))

    root_quat = wp.transform_get_rotation(root_poses[env_id])
    output[env_id] = wp.spatial_vector(
        wp.quat_rotate_inv(root_quat, linear_velocity), wp.quat_rotate_inv(root_quat, angular_velocity)
    )


def _body_index(asset_cfg: SceneEntityCfg) -> int:
    body_ids = asset_cfg.body_ids
    if isinstance(body_ids, slice):
        return 0
    if len(body_ids) != 1:
        raise ValueError(f"{asset_cfg.name!r} must select exactly one body.")
    return body_ids[0]


def _sample_variant_points(env: ManagerBasedEnv, asset: RigidObject, num_points: int) -> torch.Tensor:
    from ..utils import mesh_ops
    from ..utils.rigid_object_hasher import RigidObjectHasher

    hasher = RigidObjectHasher(
        env.num_envs,
        asset.cfg.prim_path,
        device=env.device,
        rigid_body_root=True,
        compact_sources=True,
        source_paths=asset.cfg.spawn.spawn_paths,
    )
    if hasher.num_root != asset.num_mesh_variants:
        raise ValueError(
            f"Expected {asset.num_mesh_variants} collision sources below {asset.cfg.prim_path!r}, found"
            f" {hasher.num_root}."
        )
    points = mesh_ops.sample_object_point_cloud(
        asset.num_mesh_variants,
        num_points,
        asset.cfg.prim_path,
        env.device,
        rigid_object_hasher=hasher,
    )
    if points is None:
        raise ValueError(f"No collision geometry found below {asset.cfg.prim_path!r}.")
    return points.contiguous()


def _sample_articulation_points(
    env: ManagerBasedEnv, asset: Articulation, asset_cfg: SceneEntityCfg, num_points: int
) -> tuple[torch.Tensor, torch.Tensor]:
    from pxr import UsdPhysics

    from ..utils import mesh_ops
    from ..utils.rigid_object_hasher import RigidObjectHasher

    if isinstance(asset_cfg.body_ids, slice):
        body_ids = list(range(asset.num_bodies))
    else:
        body_ids = asset_cfg.body_ids
    body_names = [asset.body_names[body_id] for body_id in body_ids]
    points_per_body, remainder = divmod(num_points, len(body_ids))
    body_counts = [points_per_body + (body_index < remainder) for body_index in range(len(body_ids))]

    point_clouds = []
    point_body_ids = []
    for body_id, body_name, body_count in zip(body_ids, body_names, body_counts, strict=True):
        if body_count == 0:
            continue
        _, prim_path = resolve_matching_prims_from_source(
            asset.cfg.prim_path,
            predicate=lambda candidate, name=body_name: (
                candidate.GetName() == name and candidate.HasAPI(UsdPhysics.RigidBodyAPI)
            ),
            expected_num_matches=1,
        )[0]
        hasher = RigidObjectHasher(env.num_envs, prim_path, device=env.device, compact_sources=True)
        if hasher.num_root != 1:
            raise ValueError(f"Robot body {prim_path!r} must have one clone source.")
        points = mesh_ops.sample_object_point_cloud(
            1, body_count, prim_path, env.device, rigid_object_hasher=hasher, seed=42 + body_id
        )
        if points is None:
            raise ValueError(f"No collision geometry found below {prim_path!r}.")
        point_clouds.append(points[0])
        point_body_ids.extend([body_id] * body_count)

    if not point_clouds:
        raise ValueError(f"No collision geometry found below {asset.cfg.prim_path!r}.")
    return (
        torch.cat(point_clouds).contiguous(),
        torch.tensor(point_body_ids, dtype=torch.int32, device=env.device),
    )


class scene_point_cloud_b(ManagerTermBase):
    """Fixed-asset, held-asset, and robot surface points in the robot root frame."""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        fixed_asset_cfg: SceneEntityCfg = cfg.params.get("fixed_asset_cfg", SceneEntityCfg("fixed_asset"))
        held_asset_cfg: SceneEntityCfg = cfg.params.get("held_asset_cfg", SceneEntityCfg("held_asset"))
        robot_asset_cfg: SceneEntityCfg = cfg.params.get("robot_asset_cfg", SceneEntityCfg("robot"))
        fixed_asset: RigidObject = env.scene[fixed_asset_cfg.name]
        held_asset: RigidObject = env.scene[held_asset_cfg.name]
        robot_asset: Articulation = env.scene[robot_asset_cfg.name]
        self._assets = fixed_asset, held_asset, robot_asset

        point_counts = (
            cfg.params.get("fixed_num_points", 256),
            cfg.params.get("held_num_points", 256),
            cfg.params.get("robot_num_points", 256),
        )
        if any(count <= 0 for count in point_counts):
            raise ValueError(f"Point counts must be positive, got {point_counts}.")

        fixed_points = _sample_variant_points(env, fixed_asset, point_counts[0])
        held_points = _sample_variant_points(env, held_asset, point_counts[1])
        robot_points, robot_body_ids = _sample_articulation_points(env, robot_asset, robot_asset_cfg, point_counts[2])
        self._kernel_inputs = (
            wp.from_torch(fixed_points, dtype=wp.vec3f),
            wp.from_torch(held_points, dtype=wp.vec3f),
            wp.from_torch(robot_points, dtype=wp.vec3f),
            wp.from_torch(robot_body_ids, dtype=wp.int32),
            fixed_asset.mesh_variant_ids.warp,
        )
        self._point_counts = wp.vec3i(*point_counts)

        output = wp.empty((env.num_envs, sum(point_counts)), dtype=wp.vec3f, device=env.device)
        self._kernel_outputs = (output,)
        output_torch = wp.to_torch(output)
        self._output_torch = output_torch.flatten(1) if cfg.params.get("flatten", True) else output_torch

    def __call__(
        self,
        env: ManagerBasedEnv,
        fixed_asset_cfg: SceneEntityCfg = SceneEntityCfg("fixed_asset"),
        held_asset_cfg: SceneEntityCfg = SceneEntityCfg("held_asset"),
        robot_asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        fixed_num_points: int = 256,
        held_num_points: int = 256,
        robot_num_points: int = 256,
        flatten: bool = True,
    ) -> torch.Tensor:
        """Return ordered surface points [m], with fixed, held, then robot points."""
        fixed_asset, held_asset, robot_asset = self._assets
        # Reading the properties evaluates pending FK and refreshes lazy buffers after resets.
        poses = (
            fixed_asset.data.body_link_pose_w.warp,
            held_asset.data.body_link_pose_w.warp,
            robot_asset.data.body_link_pose_w.warp,
            robot_asset.data.root_link_pose_w.warp,
        )
        wp.launch(
            _scene_point_cloud_in_root_frame,
            dim=(self.num_envs, fixed_num_points + held_num_points + robot_num_points),
            inputs=(*self._kernel_inputs, *poses, self._point_counts),
            outputs=self._kernel_outputs,
            device=self.device,
        )
        return self._output_torch


class target_asset_pose_in_root_asset_frame(ManagerTermBase):
    """Observe the target frame closest to the reference among its equivalent poses."""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        context = cfg.params.get("context")
        self._variants = assembly_variant_context(env, context) if context is not None else None
        if self._variants is not None:
            self._target_asset = self._variants.held_asset
            self._root_asset = self._variants.fixed_asset
            self._body_ids = wp.vec2i(0, 0)
            self._geometry = self._variants.insertion_geometry
        else:
            target_cfg: SceneEntityCfg = cfg.params["target_asset_cfg"]
            root_cfg: SceneEntityCfg = cfg.params["root_asset_cfg"]
            self._target_asset = env.scene[target_cfg.name]
            self._root_asset = env.scene[root_cfg.name]
            self._body_ids = wp.vec2i(_body_index(root_cfg), _body_index(target_cfg))
            root_offset = cfg.params.get("root_asset_offset", _IDENTITY_OFFSET)
            insertion = cfg.params.get("insertion")
            if insertion is None:
                target_offset = cfg.params.get("target_asset_offset", _IDENTITY_OFFSET)
                group = torch.tensor([target_offset.pose])
                goal, axis, mode = root_offset, (0.0, 0.0, 1.0), -1  # Preserve the directed frame's quaternion.
            else:
                keypoint, goal = insertion
                group = keypoint.offsets_group()
                axis, mode = insertion_axis_and_mode(keypoint, len(group))
            tip = torch.tensor([root_offset.pose])
            assembled = torch.tensor([goal.pose])
            self._geometry = pack_insertion_geometry([group], assembled, tip, [axis], [mode], self.device)
            self._variant_ids = wp.empty(0, dtype=wp.int32, device=self.device)

        output = wp.empty(self.num_envs, dtype=wp.transformf, device=self.device)
        self._kernel_outputs = (output, None)
        self._output_torch = wp.to_torch(output)

    def __call__(
        self,
        env: ManagerBasedEnv,
        target_asset_cfg: SceneEntityCfg | None = None,
        root_asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        target_asset_offset: Offset = _IDENTITY_OFFSET,
        root_asset_offset: Offset = _IDENTITY_OFFSET,
        insertion: tuple[KeyPointCfg, Offset, bool] | None = None,
        context: str | None = None,
    ) -> torch.Tensor:
        """Return position [m] and quaternion (x, y, z, w), shape ``(num_envs, 7)``."""
        target = self._target_asset.data.body_link_pose_w.warp
        root = target if self._target_asset is self._root_asset else self._root_asset.data.body_link_pose_w.warp
        wp.launch(
            _evaluate_insertion,
            dim=self.num_envs,
            inputs=[
                self._variant_ids if self._variants is None else self._variants.variant_ids_warp,
                root,
                target,
                self._body_ids,
                *self._geometry,
                True,
            ],
            outputs=self._kernel_outputs,
            device=self.device,
        )
        return self._output_torch


class asset_link_velocity_in_root_asset_frame(ManagerTermBase):
    """Linear and angular velocity of a target keypoint in an asset root frame."""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        target_asset_cfg: SceneEntityCfg = cfg.params["target_asset_cfg"]
        root_asset_cfg: SceneEntityCfg = cfg.params.get("root_asset_cfg", SceneEntityCfg("robot"))
        self._target_asset: RigidObject | Articulation = env.scene[target_asset_cfg.name]
        self._root_asset: RigidObject | Articulation = env.scene[root_asset_cfg.name]

        self._target_body_idx = _body_index(target_asset_cfg)

        target_asset_offset: Offset | None = cfg.params.get("target_asset_offset")
        self._has_offset = target_asset_offset is not None
        self._offset = wp.vec3f(*(target_asset_offset.pos if target_asset_offset else (0.0, 0.0, 0.0)))
        self._output = wp.empty(env.num_envs, dtype=wp.spatial_vectorf, device=env.device)
        self._output_torch = wp.to_torch(self._output)

    def __call__(
        self,
        env: ManagerBasedEnv,
        target_asset_cfg: SceneEntityCfg,
        root_asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        target_asset_offset: Offset = Offset(),
    ) -> torch.Tensor:
        """Return linear velocity [m/s] and angular velocity [rad/s], shape ``(num_envs, 6)``."""
        wp.launch(
            _asset_link_velocity_in_root_frame,
            dim=self.num_envs,
            inputs=[
                self._target_asset.data.body_com_vel_w.warp,
                self._target_asset.data.body_link_pose_w.warp,
                self._root_asset.data.root_link_pose_w.warp,
                self._target_body_idx,
                self._has_offset,
                self._offset,
            ],
            outputs=[self._output],
            device=self.device,
        )
        return self._output_torch
