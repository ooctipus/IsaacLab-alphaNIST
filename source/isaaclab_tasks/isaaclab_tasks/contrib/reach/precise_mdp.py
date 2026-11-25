# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tool-frame tracking, settling, and reset terms for precise reaching."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.commands import UniformPoseCommand, UniformPoseCommandCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.math import combine_frame_transforms, compute_pose_error, quat_apply, quat_apply_inverse

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class PrecisePoseCommand(UniformPoseCommand):
    """Sample tool poses and require continuous, slow settling before success."""

    cfg: PrecisePoseCommandCfg

    def __init__(self, cfg: PrecisePoseCommandCfg, env: ManagerBasedRLEnv):
        """Initialize the tool-frame goal and per-environment hold counters.

        Args:
            cfg: Command and settling configuration.
            env: Environment owning the command.
        """
        if cfg.hold_time <= 0.0 or cfg.linear_speed_threshold <= 0.0 or cfg.angular_speed_threshold <= 0.0:
            raise ValueError("Precise reaching requires positive hold time and speed thresholds.")
        if (
            cfg.position_success_threshold is None
            or cfg.orientation_success_threshold is None
            or cfg.position_success_threshold <= 0.0
            or cfg.orientation_success_threshold <= 0.0
        ):
            raise ValueError("Precise reaching requires positive position and orientation thresholds.")
        super().__init__(cfg, env)
        self._tcp_offset = torch.tensor(cfg.tcp_offset, device=self.device).expand(self.num_envs, -1)
        self._hold_steps = math.ceil(cfg.hold_time / env.step_dt - 1.0e-9)
        self._settled_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._success = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._new_success = torch.zeros_like(self._success)
        self._last_success_step = -1
        self.last_errors = torch.zeros(self.num_envs, 4, device=self.device)
        self._measured = torch.zeros_like(self._success)
        for key in ("linear_speed", "angular_speed", "hold_time"):
            self.metrics[key] = torch.zeros(self.num_envs, device=self.device)

    def tcp_state_w(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return tool position [m], quaternion, linear [m/s] and angular [rad/s] velocity.

        All quantities use the world frame. Shapes are [N, 3], [N, 4], [N, 3], [N, 3].
        """
        pose = self.robot.data.body_link_pose_w.torch[:, self.body_idx]
        velocity = self.robot.data.body_link_vel_w.torch[:, self.body_idx]
        offset_w = quat_apply(pose[:, 3:7], self._tcp_offset)
        return (
            pose[:, :3] + offset_w,
            pose[:, 3:7],
            velocity[:, :3] + torch.cross(velocity[:, 3:], offset_w, dim=-1),
            velocity[:, 3:],
        )

    def pose_error_b(self) -> torch.Tensor:
        """Return tool position [m] and rotation-vector [rad] errors in the root frame, shape [N, 6]."""
        self.pose_command_w[:, :3], self.pose_command_w[:, 3:] = combine_frame_transforms(
            self.robot.data.root_pos_w.torch,
            self.robot.data.root_quat_w.torch,
            self.pose_command_b[:, :3],
            self.pose_command_b[:, 3:],
        )
        position, quaternion, _, _ = self.tcp_state_w()
        position_error, rotation_error = compute_pose_error(
            position, quaternion, self.pose_command_w[:, :3], self.pose_command_w[:, 3:]
        )
        root_quaternion = self.robot.data.root_quat_w.torch
        return torch.cat(
            (quat_apply_inverse(root_quaternion, position_error), quat_apply_inverse(root_quaternion, rotation_error)),
            dim=-1,
        )

    def compute_success(self) -> torch.Tensor:
        """Return sustained pose-and-speed success, advancing counters once per control step."""
        if self._last_success_step != self._env.common_step_counter:
            position_error, orientation_error = self._compute_error()
            _, _, linear_velocity, angular_velocity = self.tcp_state_w()
            settled = self._compute_success(position_error, orientation_error)
            settled &= linear_velocity.norm(dim=-1) < self.cfg.linear_speed_threshold
            settled &= angular_velocity.norm(dim=-1) < self.cfg.angular_speed_threshold
            self._settled_steps.copy_(torch.where(settled, self._settled_steps + 1, 0))
            self._success.copy_(self._settled_steps >= self._hold_steps)
            self._new_success.copy_(self._success & ~self._succeeded)
            self._succeeded |= self._success
            self.metrics["hold_time"].copy_(self._settled_steps * self._env.step_dt)
            self._env.extras["successes"] = self._succeeded.clone()
            self.last_errors.copy_(
                torch.stack(
                    (position_error, orientation_error, linear_velocity.norm(dim=-1), angular_velocity.norm(dim=-1)), -1
                )
            )
            self._measured[:] = True
            self._env.extras.pop("reach_terminal", None)
            self._last_success_step = self._env.common_step_counter
        return self._success.clone()

    def reset(self, env_ids: Sequence[int] | None = None) -> dict:
        """Capture completed episodes before resampling goals and clearing hold counters."""
        if env_ids is None or isinstance(env_ids, slice):
            ids = torch.arange(self.num_envs, device=self.device)[slice(None) if env_ids is None else env_ids]
        else:
            ids = torch.as_tensor(env_ids, device=self.device)
        valid = ids[self._measured[ids]]
        if valid.numel():
            self._env.extras["reach_terminal"] = {
                "env_ids": valid.clone(),
                "errors": self.last_errors[valid].clone(),
                "success": self._succeeded[valid].clone(),
                "settled": self._success[valid].clone(),
                "timeouts": self._env.termination_manager.time_outs[valid].clone(),
                "goals": self.command[valid].clone(),
            }
        return super().reset(env_ids)

    def _compute_error(self) -> tuple[torch.Tensor, torch.Tensor]:
        error = self.pose_error_b()
        return error[:, :3].norm(dim=-1), error[:, 3:].norm(dim=-1)

    def _update_metrics(self):
        # Metrics must not count instantaneous tolerance entry as a completed hold.
        position_error, orientation_error = self._compute_error()
        _, _, linear_velocity, angular_velocity = self.tcp_state_w()
        self.metrics["position_error"].copy_(position_error)
        self.metrics["orientation_error"].copy_(orientation_error)
        self.metrics["linear_speed"].copy_(linear_velocity.norm(dim=-1))
        self.metrics["angular_speed"].copy_(angular_velocity.norm(dim=-1))
        self.metrics["hold_time"].copy_(self._settled_steps * self._env.step_dt)

    def _resample_command(self, env_ids: Sequence[int]):
        super()._resample_command(env_ids)
        self._settled_steps[env_ids] = 0
        self._success[env_ids] = False
        self._new_success[env_ids] = False
        self._measured[env_ids] = False

    def _debug_vis_callback(self, event):
        if not self.robot.is_initialized:
            return
        self.pose_error_b()
        position, quaternion, _, _ = self.tcp_state_w()
        self.goal_pose_visualizer.visualize(self.pose_command_w[:, :3], self.pose_command_w[:, 3:])
        self.current_pose_visualizer.visualize(position, quaternion)


@configclass
class PrecisePoseCommandCfg(UniformPoseCommandCfg):
    """Uniform tool-pose goals with position, orientation, speed, and hold tolerances."""

    class_type: type = PrecisePoseCommand
    tcp_offset: tuple[float, float, float] = (0.0, 0.0, 0.107)
    """Tool-frame translation relative to the hand link [m]. Orientation follows the hand."""
    position_success_threshold: float = 0.0025
    """Maximum tool position-error norm [m]."""
    orientation_success_threshold: float = math.radians(1.0)
    """Maximum tool rotation-error norm [rad]."""
    linear_speed_threshold: float = 0.02
    """Maximum tool linear-speed norm during the hold [m/s]."""
    angular_speed_threshold: float = 0.1
    """Maximum tool angular-speed norm during the hold [rad/s]."""
    hold_time: float = 0.2
    """Continuous duration inside every tolerance required for success [s]."""


def precise_success(env: ManagerBasedRLEnv, command_name: str, terminate: bool = True) -> torch.Tensor:
    """Track held-goal success and optionally terminate the episode.

    Args:
        env: Environment owning the command.
        command_name: Precise pose command name.
        terminate: Whether completing the hold terminates the episode.
    """
    command: PrecisePoseCommand = env.command_manager.get_term(command_name)
    success = command.compute_success()
    return success if terminate else torch.zeros_like(success)


def precise_first_success(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Reward the first completed hold once per episode, excluding timeout steps.

    Args:
        env: Environment owning the command.
        command_name: Precise pose command name.
    """
    command: PrecisePoseCommand = env.command_manager.get_term(command_name)
    return (command._new_success & ~env.termination_manager.time_outs).float()


def precise_pose_error(env: ManagerBasedRLEnv, command_name: str, orientation: bool = False) -> torch.Tensor:
    """Return the tool position [m] or shortest orientation [rad] error norm, shape [N].

    Args:
        env: Environment owning the command.
        command_name: Precise pose command name.
        orientation: Whether to return orientation rather than position error.
    """
    command: PrecisePoseCommand = env.command_manager.get_term(command_name)
    return command._compute_error()[int(orientation)]


def precise_pose_tracking(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
    orientation: bool = False,
    orientation_gate_std: float | None = None,
) -> torch.Tensor:
    """Return a bounded fine-tracking reward, shape [N].

    Args:
        env: Environment owning the command.
        command_name: Precise pose command name.
        std: Error scale [m or rad, depending on orientation].
        orientation: Whether to reward orientation rather than position tracking.
        orientation_gate_std: Optional orientation-error scale [rad] that gates tracking toward aligned poses.
    """
    reward = 1.0 - torch.tanh(precise_pose_error(env, command_name, orientation) / std)
    if orientation_gate_std is not None:
        if orientation_gate_std <= 0.0:
            raise ValueError("orientation_gate_std must be positive.")
        orientation_error = precise_pose_error(env, command_name, orientation=True)
        reward *= torch.exp(-((orientation_error / orientation_gate_std).square()))
    return reward


def precise_settling(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Reward low tool speed near the target pose, shape [N].

    Args:
        env: Environment owning the precise pose command.
        command_name: Precise pose command name.
    """
    command: PrecisePoseCommand = env.command_manager.get_term(command_name)
    position_error, orientation_error = command._compute_error()
    _, _, linear_velocity, angular_velocity = command.tcp_state_w()
    exponent = (position_error / 0.02).square() + (orientation_error / 0.1).square()
    exponent += (linear_velocity.norm(dim=-1) / command.cfg.linear_speed_threshold).square()
    exponent += (angular_velocity.norm(dim=-1) / command.cfg.angular_speed_threshold).square()
    return torch.exp(-exponent)


def precise_tcp_error(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Observe root-frame tool position [m] and rotation-vector [rad] errors, shape [N, 6].

    Args:
        env: Environment owning the command.
        command_name: Precise pose command name.
    """
    command: PrecisePoseCommand = env.command_manager.get_term(command_name)
    return command.pose_error_b()


def precise_tcp_velocity(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Observe root-frame tool linear [m/s] and angular [rad/s] velocity, shape [N, 6].

    Args:
        env: Environment owning the command.
        command_name: Precise pose command name.
    """
    command: PrecisePoseCommand = env.command_manager.get_term(command_name)
    _, _, linear_velocity, angular_velocity = command.tcp_state_w()
    root_quaternion = command.robot.data.root_quat_w.torch
    return torch.cat(
        (quat_apply_inverse(root_quaternion, linear_velocity), quat_apply_inverse(root_quaternion, angular_velocity)),
        dim=-1,
    )


def precise_reset_fingers(env: ManagerBasedRLEnv, env_ids: torch.Tensor | slice, asset_cfg: SceneEntityCfg) -> None:
    """Reset fingers to their nominal open positions and hold those drive targets."""
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    asset = env.scene[asset_cfg.name]
    position = asset.data.default_joint_pos.torch[env_ids[:, None], asset_cfg.joint_ids]
    asset.write_joint_position_to_sim_index(position=position, joint_ids=asset_cfg.joint_ids, env_ids=env_ids)
    asset.write_joint_velocity_to_sim_index(
        velocity=torch.zeros_like(position), joint_ids=asset_cfg.joint_ids, env_ids=env_ids
    )
    asset.set_joint_position_target_index(target=position, joint_ids=asset_cfg.joint_ids, env_ids=env_ids)


def precise_reset_joints(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    position_range: tuple[float, float],
    asset_cfg: SceneEntityCfg,
) -> None:
    """Sample additive joint offsets within limits and reset selected joint velocities to zero.

    Args:
        env: Environment owning the articulation.
        env_ids: Environments to reset.
        position_range: Additive position-offset bounds [m or rad, depending on joint type].
        asset_cfg: Robot and selected joints.
    """
    asset = env.scene[asset_cfg.name]
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    env_index = env_ids if asset_cfg.joint_ids == slice(None) else env_ids[:, None]
    default = asset.data.default_joint_pos.torch[env_index, asset_cfg.joint_ids]
    limits = asset.data.soft_joint_pos_limits.torch[env_index, asset_cfg.joint_ids]
    lower = torch.maximum(default + position_range[0], limits[..., 0])
    upper = torch.minimum(default + position_range[1], limits[..., 1])
    if torch.any(lower > upper):
        raise ValueError("Joint reset offset range does not intersect the joint limits.")
    position = lower + torch.rand_like(default) * (upper - lower)
    asset.write_joint_position_to_sim_index(position=position, joint_ids=asset_cfg.joint_ids, env_ids=env_ids)
    asset.write_joint_velocity_to_sim_index(
        velocity=torch.zeros_like(position), joint_ids=asset_cfg.joint_ids, env_ids=env_ids
    )
