# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Deployment observations, held actions, and physical metrics for NIST reaching."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.actions.actions_cfg import RelativeJointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import RelativeJointPositionAction
from isaaclab.managers import ManagerTermBase
from isaaclab.utils.configclass import configclass
from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_mul

from isaaclab_tasks.contrib.reach.precise_mdp import PrecisePoseCommand, PrecisePoseCommandCfg

from .assembly_keypoints import PANDA_HAND

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import ObservationTermCfg


class ReachRelativeJointPositionAction(RelativeJointPositionAction):
    """Apply held or physics-rate relative targets, bounded by joint limits."""

    cfg: ReachRelativeJointPositionActionCfg

    def __init__(self, cfg: ReachRelativeJointPositionActionCfg, env: ManagerBasedRLEnv):
        """Initialize a held command with a positive normalized action bound."""
        if cfg.normalized_action_limit is not None and cfg.normalized_action_limit <= 0.0:
            raise ValueError("normalized_action_limit must be positive or None.")
        super().__init__(cfg, env)
        self._held_target = torch.zeros_like(self.raw_actions)
        self.joint_increment = torch.zeros_like(self.raw_actions)
        self.joint_limit_clipped = torch.zeros_like(self.raw_actions, dtype=torch.bool)
        self.joint_limit_clip_fraction = torch.zeros((), device=self.device)
        self.scales = torch.full_like(self.raw_actions, self._scale) if isinstance(self._scale, float) else self._scale

    def process_actions(self, actions: torch.Tensor) -> None:
        """Optionally bound normalized commands and resolve the initial joint target [rad]."""
        limit = self.cfg.normalized_action_limit
        super().process_actions(actions if limit is None else actions.clamp(-limit, limit))
        self._resolve_bounded_target()

    def apply_actions(self) -> None:
        """Apply a held target or rebase it at the outer physics rate."""
        if not self.cfg.hold_target:
            self._resolve_bounded_target()
        self._asset.set_joint_position_target_index(target=self._held_target, joint_ids=self._joint_ids)

    def _resolve_bounded_target(self) -> None:
        """Resolve and log the joint-limit-clipped target [rad]."""
        self._held_target[:] = self.processed_actions + self._asset.data.joint_pos.torch[:, self._joint_ids]
        limits = self._asset.data.soft_joint_pos_limits.torch[:, self._joint_ids]
        outside = (self._held_target < limits[..., 0]) | (self._held_target > limits[..., 1])
        self.joint_limit_clipped.copy_(outside)
        self.joint_limit_clip_fraction = outside.float().mean()
        self._held_target.clamp_(limits[..., 0], limits[..., 1])
        self.joint_increment = self._held_target - self._asset.data.joint_pos.torch[:, self._joint_ids]


@configclass
class ReachRelativeJointPositionActionCfg(RelativeJointPositionActionCfg):
    """Relative arm commands with optional holding through physics steps."""

    class_type: type = ReachRelativeJointPositionAction
    hold_target: bool = True
    normalized_action_limit: float | None = None
    """Symmetric bound on normalized commands before joint scaling; None leaves them unbounded like AlphaNIST."""


class ReachJointHistory(ManagerTermBase):
    """Pack newest-first arm position [rad] and previous raw-action histories."""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        """Initialize histories from the current arm state and zero actions.

        Args:
            cfg: Observation configuration, including the number of history samples.
            env: Environment owning the arm and action manager.
        """
        super().__init__(cfg, env)
        self.robot = env.scene["robot"]
        self.joint_ids, _ = self.robot.find_joints([f"panda_joint{i}" for i in range(1, 8)], preserve_order=True)
        self.length = cfg.params.get("history_length", 5)
        if self.length < 1:
            raise ValueError("history_length must be positive.")
        self.q = self.robot.data.joint_pos.torch[:, self.joint_ids, None].transpose(1, 2).repeat(1, self.length, 1)
        self.actions = torch.zeros_like(self.q)
        self.last_step = env.common_step_counter

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        """Repeat initial joint samples and clear actions for the selected environments."""
        ids = slice(None) if env_ids is None else env_ids
        self.q[ids] = self.robot.data.joint_pos.torch[ids][:, self.joint_ids, None].transpose(1, 2)
        self.actions[ids] = 0.0

    def __call__(self, env: ManagerBasedRLEnv, history_length: int = 5, include_actions: bool = True) -> torch.Tensor:
        """Return joint samples [rad] and raw actions, shape [N, H * (7 or 14)]."""
        if self.last_step != env.common_step_counter:
            self.q[:, 1:] = self.q[:, :-1].clone()
            self.actions[:, 1:] = self.actions[:, :-1].clone()
            self.q[:, 0] = self.robot.data.joint_pos.torch[:, self.joint_ids]
            self.actions[:, 0] = env.action_manager.get_term("arm_action").raw_actions
            self.last_step = env.common_step_counter
        q = self.q.flatten(1)
        return torch.cat((q, self.actions.flatten(1)), dim=-1) if include_actions else q


class NistReachPoseCommand(PrecisePoseCommand):
    """Track the NIST grasp TCP and capture terminal errors before auto-reset."""

    def __init__(self, cfg: NistReachPoseCommandCfg, env: ManagerBasedRLEnv):
        """Initialize the calibrated TCP and episode error buffers.

        Args:
            cfg: Goal sampling, TCP transform, and strict success configuration.
            env: Environment owning the command.
        """
        super().__init__(cfg, env)
        self.tcp_rotation = torch.tensor(cfg.tcp_rotation, device=self.device).expand(self.num_envs, -1)
        self.previous_keypoint_error = torch.zeros(self.num_envs, device=self.device)
        self.keypoint_progress = torch.zeros(self.num_envs, device=self.device)
        self._keypoint_step = -1

    def tcp_state_w(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        position, rotation, linear, angular = super().tcp_state_w()
        return position, quat_mul(rotation, self.tcp_rotation), linear, angular


@configclass
class NistReachPoseCommandCfg(PrecisePoseCommandCfg):
    """NIST grasp frame: hand offset [m] and quaternion in xyzw order."""

    class_type: type = NistReachPoseCommand
    position_success_threshold: float = 0.0025
    """TCP position tolerance [m]."""
    orientation_success_threshold: float = math.radians(1.0)
    """TCP orientation tolerance [rad]."""
    tcp_offset: tuple[float, float, float] = PANDA_HAND.gripper_center_grasp_point.pos
    tcp_rotation: tuple[float, float, float, float] = PANDA_HAND.gripper_center_grasp_point.quat


def reach_goal_rot_6d(env: ManagerBasedRLEnv, command_name: str = "ee_pose") -> torch.Tensor:
    """Return base-frame TCP goal position [m] and the first two rotation rows, shape [N, 9]."""
    goal = env.command_manager.get_term(command_name).command
    return torch.cat((goal[:, :3], matrix_from_quat(goal[:, 3:])[:, :2].flatten(1)), dim=-1)


def reach_keypoint_error(env: ManagerBasedRLEnv, command_name: str = "ee_pose") -> torch.Tensor:
    """Return mean six-axis TCP keypoint distance [m], shape [N]."""
    command = env.command_manager.get_term(command_name)
    command.pose_error_b()
    p, q, _, _ = command.tcp_state_w()
    points = torch.cat((torch.eye(3, device=env.device), -torch.eye(3, device=env.device))) * 0.1
    points = points.expand(env.num_envs, -1, -1)
    current = p[:, None] + quat_apply(q[:, None].expand(-1, 6, -1), points)
    goal = command.pose_command_w
    target = goal[:, None, :3] + quat_apply(goal[:, None, 3:].expand(-1, 6, -1), points)
    return (current - target).norm(dim=-1).mean(dim=-1)


def reach_keypoint_tracking(env: ManagerBasedRLEnv, scale: float, command_name: str = "ee_pose") -> torch.Tensor:
    """Return exponential pose tracking with distance coefficient [1/m], shape [N]."""
    return torch.exp(-scale * reach_keypoint_error(env, command_name))


def reach_keypoint_progress(env: ManagerBasedRLEnv, command_name: str = "ee_pose") -> torch.Tensor:
    """Return keypoint improvement [m] since the preceding control step, shape [N]."""
    command = env.command_manager.get_term(command_name)
    if command._keypoint_step != env.common_step_counter:
        error = reach_keypoint_error(env, command_name)
        command.keypoint_progress.copy_(
            torch.where(env.episode_length_buf > 1, command.previous_keypoint_error - error, 0.0)
        )
        command.previous_keypoint_error.copy_(error)
        command._keypoint_step = env.common_step_counter
    return command.keypoint_progress
