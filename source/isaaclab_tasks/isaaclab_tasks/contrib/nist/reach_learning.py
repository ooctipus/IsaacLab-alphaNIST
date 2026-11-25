# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Teacher labels, replay and portable actor checkpoints for NIST reaching."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from rsl_rl.utils import resolve_callable
from tensordict import TensorDict
from torch import nn

from isaaclab.utils.math import quat_apply


@dataclass
class ReachTeacherCfg:
    """Damped differential IK and a first-order relative-PD command conversion."""

    gain: float = 3.0
    orientation_weight: float = 0.3
    damping: float = 0.02
    joint_limit_margin: float = 0.01


def velocity_to_offset(
    velocity: torch.Tensor, stiffness: torch.Tensor, damping: torch.Tensor, period: float
) -> torch.Tensor:
    """Convert desired rad/s to a relative PD offset for the target's hold period.

    This is a first-order approximation, not an inverse dynamics model. Gravity
    compensation belongs to the configured robot and is not added to these labels.
    """
    if period <= 0 or not math.isfinite(period) or (stiffness <= 0).any() or (damping <= 0).any():
        raise ValueError("Teacher conversion requires positive period, stiffness and damping.")
    return velocity * period / -torch.expm1(-(stiffness / damping) * period)


class ReachTeacher:
    """Produce seven-joint labels in normalized command units, bounded only by joint limits."""

    def __init__(self, env, cfg: ReachTeacherCfg | None = None) -> None:
        self.cfg = cfg or ReachTeacherCfg()
        if min(self.cfg.gain, self.cfg.orientation_weight, self.cfg.damping) <= 0 or self.cfg.joint_limit_margin < 0:
            raise ValueError("Teacher gains/damping must be positive and the limit margin nonnegative.")
        self.command = env.command_manager.get_term("ee_pose")
        self.robot = self.command.robot
        self.action = env.action_manager.get_term("arm_action")
        self.joint_ids, _ = self.robot.find_joints([f"panda_joint{i}" for i in range(1, 8)], preserve_order=True)
        self.jacobian_body = self.command.body_idx - int(self.robot.is_fixed_base)
        self.jacobian_joints = [index + (0 if self.robot.is_fixed_base else 6) for index in self.joint_ids]
        self.period = env.step_dt if self.action.cfg.hold_target else env.physics_dt
        stiffness = self.robot.data.joint_stiffness.torch[:, self.joint_ids]
        damping = self.robot.data.joint_damping.torch[:, self.joint_ids]
        self.conversion = velocity_to_offset(torch.ones_like(stiffness), stiffness, damping, self.period)
        self.eye = torch.eye(6, device=env.device)

    @torch.no_grad()
    def __call__(self) -> torch.Tensor:
        jacobian = self.robot.data.body_link_jacobian_w.torch[:, self.jacobian_body, :, self.jacobian_joints].clone()
        pose = self.robot.data.body_link_pose_w.torch[:, self.command.body_idx]
        offset = quat_apply(pose[:, 3:], self.command._tcp_offset)
        jacobian[:, :3] += torch.cross(jacobian[:, 3:].transpose(1, 2), offset[:, None], dim=-1).transpose(1, 2)
        error = self.command.pose_error_b()
        root_rotation = self.robot.data.root_quat_w.torch
        error = torch.cat((quat_apply(root_rotation, error[:, :3]), quat_apply(root_rotation, error[:, 3:])), -1)
        jacobian[:, 3:] *= self.cfg.orientation_weight
        error[:, 3:] *= self.cfg.orientation_weight

        def solve(jac):
            system = jac @ jac.transpose(1, 2) + self.cfg.damping**2 * self.eye
            return (jac.transpose(1, 2) @ torch.linalg.solve(system, error.unsqueeze(-1))).squeeze(-1) * self.cfg.gain

        velocity = solve(jacobian)
        positions = self.robot.data.joint_pos.torch[:, self.joint_ids]
        bounds = self.robot.data.soft_joint_pos_limits.torch[:, self.joint_ids]
        blocked = ((positions - bounds[..., 0] < self.cfg.joint_limit_margin) & (velocity < 0)) | (
            (bounds[..., 1] - positions < self.cfg.joint_limit_margin) & (velocity > 0)
        )
        offset = solve(jacobian * (~blocked).unsqueeze(1)) * self.conversion
        target = (positions + offset).clamp(bounds[..., 0], bounds[..., 1])
        return (target - positions) / self.action.scales


class ReachReplay:
    """Bounded on-device ring buffer of policy observations and teacher labels."""

    def __init__(self, capacity: int, observation_dim: int, device: str) -> None:
        if capacity < 1 or observation_dim < 1:
            raise ValueError("Replay capacity and observation width must be positive.")
        self.observations = torch.empty(capacity, observation_dim, device=device)
        self.labels = torch.empty(capacity, 7, device=device)
        self.capacity, self.cursor, self.count = capacity, 0, 0

    def add(self, observations: torch.Tensor, labels: torch.Tensor) -> None:
        if len(observations) > self.capacity:
            raise ValueError("Replay capacity must cover one environment batch.")
        ids = (torch.arange(len(observations), device=observations.device) + self.cursor) % self.capacity
        self.observations[ids], self.labels[ids] = observations, labels
        self.cursor = (self.cursor + len(observations)) % self.capacity
        self.count = min(self.count + len(observations), self.capacity)

    def sample(self, batch_size: int) -> tuple[TensorDict, torch.Tensor]:
        if self.count == 0:
            raise ValueError("Cannot sample empty reach replay.")
        ids = torch.randint(self.count, (batch_size,), device=self.observations.device)
        return TensorDict({"policy": self.observations[ids]}, batch_size=[batch_size]), self.labels[ids]


def make_actor(actor_cfg: dict, observation_dim: int, device: str) -> nn.Module:
    """Build the configured actor without constructing a simulator or a critic."""
    cfg = copy.deepcopy(actor_cfg)
    cls = resolve_callable(cfg.pop("class_name"))
    obs = TensorDict({"policy": torch.zeros(1, observation_dim, device=device)}, batch_size=[1])
    return cls(obs, {"actor": ["policy"]}, "actor", 7, **cfg).to(device)


def load_actor_checkpoint(path: str | Path, device: str = "cpu") -> tuple[nn.Module, dict]:
    """Load a reach actor; optimizer, replay and interrupted episodes are not restored."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != "nist_reach_actor_v1":
        raise ValueError("Expected a nist_reach_actor_v1 checkpoint from the reach training entry point.")
    actor = make_actor(checkpoint["actor_cfg"], checkpoint["observation_dim"], device)
    actor.load_state_dict(checkpoint["actor_state_dict"])
    actor.eval()
    return actor, checkpoint


def save_actor_checkpoint(path: str | Path, actor: nn.Module, metadata: dict) -> None:
    """Atomically save deployable weights, normalization and the explicit control contract."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = copy.deepcopy(metadata)
    checkpoint.update(
        format="nist_reach_actor_v1",
        actor_state_dict={name: value.detach().cpu().clone() for name, value in actor.state_dict().items()},
    )
    if not all(torch.isfinite(value).all() for value in checkpoint["actor_state_dict"].values()):
        raise FloatingPointError("Cannot save a reach actor with non-finite weights or normalization")
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


class ReachDeploymentActor(nn.Module):
    """Export unbounded normalized mean actions, matching the task's action contract."""

    def __init__(self, actor: nn.Module) -> None:
        super().__init__()
        self.policy = actor.as_jit()

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.policy(observations)

    @torch.jit.export
    def reset(self) -> None:
        self.policy.reset()


def controller_contract(env) -> dict:
    """Describe the resolved deployment interface and physical success criteria."""
    action = env.action_manager.get_term("arm_action")
    command = env.command_manager.get_term("ee_pose")
    history = env.cfg.observations.policy.joint_history.params
    joint_width = 7 * history["history_length"]
    action_width = joint_width if history["include_actions"] else 0
    ids, names = command.robot.find_joints([f"panda_joint{i}" for i in range(1, 8)], preserve_order=True)
    return {
        "joint_names": names,
        "robot_asset": env.cfg.scene.robot.spawn.usd_path,
        "physics": type(env.cfg.sim.physics).__name__,
        "solver_substeps": getattr(env.cfg.sim.physics, "num_substeps", None),
        "action_scales_rad": action.scales[0].tolist(),
        "normalized_action_range": None,
        "hold_target": action.cfg.hold_target,
        "policy_period_s": env.step_dt,
        "physics_period_s": env.physics_dt,
        "target_period_s": env.step_dt if action.cfg.hold_target else env.physics_dt,
        "target_rule": "clamp(q_measured + scale * action, soft_joint_limits)",
        "soft_joint_limits_rad": command.robot.data.soft_joint_pos_limits.torch[0, ids].tolist(),
        "stiffness": command.robot.data.joint_stiffness.torch[0, ids].tolist(),
        "damping": command.robot.data.joint_damping.torch[0, ids].tolist(),
        "gravity_compensation": "configured NIST robot; no teacher gravity offset",
        "tcp_position_m": list(command.cfg.tcp_offset),
        "tcp_rotation_xyzw": list(command.cfg.tcp_rotation),
        "history_length": history["history_length"],
        "history_includes_actions": history["include_actions"],
        "history_order": "newest first: all joint positions, then all normalized requests",
        "observation_slices": {
            "joint_position_history": [0, joint_width],
            "bounded_action_history": [joint_width, joint_width + action_width],
            "goal": [joint_width + action_width, joint_width + action_width + 9],
        },
        "goal": "root-frame xyz followed by first two rotation-matrix rows",
        "success": {
            "position_m": command.cfg.position_success_threshold,
            "orientation_rad": command.cfg.orientation_success_threshold,
            "linear_speed_m_s": command.cfg.linear_speed_threshold,
            "angular_speed_rad_s": command.cfg.angular_speed_threshold,
            "hold_s": command.cfg.hold_time,
        },
    }


def portable_overrides(env) -> list[str]:
    """Preserve portable controller, observation and goal settings when loading an actor."""
    import json

    cfg = env.cfg
    action = env.action_manager.get_term("arm_action")
    values = {
        "env.sim.dt": cfg.sim.dt,
        "env.decimation": cfg.decimation,
        "env.episode_length_s": cfg.episode_length_s,
        "env.actions.arm_action.hold_target": action.cfg.hold_target,
        "env.actions.arm_action.scale": dict(
            zip(controller_contract(env)["joint_names"], action.scales[0].tolist(), strict=True)
        ),
        "env.events.reset_robot_joints.params.position_range": cfg.events.reset_robot_joints.params["position_range"],
        "env.scene.robot.init_state.joint_pos": cfg.scene.robot.init_state.joint_pos,
    }
    for key, value in cfg.observations.policy.joint_history.params.items():
        values[f"env.observations.policy.joint_history.params.{key}"] = value
    command = cfg.commands.ee_pose
    for key in (
        "tcp_offset",
        "tcp_rotation",
        "position_success_threshold",
        "orientation_success_threshold",
        "linear_speed_threshold",
        "angular_speed_threshold",
        "hold_time",
    ):
        values[f"env.commands.ee_pose.{key}"] = getattr(command, key)
    for key, value in command.ranges.to_dict().items():
        values[f"env.commands.ee_pose.ranges.{key}"] = value
    return [f"{key}={json.dumps(value)}" for key, value in values.items()]
