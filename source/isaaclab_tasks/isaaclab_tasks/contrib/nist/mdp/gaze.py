# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Policy-controlled camera rotation with grasp-gated gaze supervision."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from fovi.sensing.projection import CameraModel
from isaaceye.fixation.oracle import fixation_action_target

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import ActionTerm
from isaaclab.utils.math import quat_apply_inverse

from .grasp import grasp_fixation_context
from .vision import GoalDinoTokens, fixation_position_w

if TYPE_CHECKING:
    from .actions_cfg import NistGazeActionCfg


class NistGazeAction(ActionTerm):
    """Execute incremental tilt/pan, using the approved fixed optical mount."""

    is_graphable = True

    def __init__(self, cfg: NistGazeActionCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self.camera = env.scene["eye"]
        self.calibration = CameraModel(**self.camera.cfg.camera_calibration)
        self._raw = torch.zeros(self.num_envs, 2, device=self.device)
        self._target = torch.zeros_like(self._raw)

    @property
    def action_dim(self) -> int:
        return 2

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._target

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw.copy_(actions)
        self._target.add_(actions.clamp(-1, 1) * self.cfg.max_delta).clamp_(-self.cfg.angle_limit, self.cfg.angle_limit)
        self.camera.set_calibrated_angles(self._target)

    def apply_actions(self) -> None:
        pass

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self._raw[ids] = 0
        self._target[ids] = 0
        self.camera.set_calibrated_angles(self._target)

    def oracle(self, position: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        base = position.new_tensor(self.camera.cfg.offset.rot).expand(self.num_envs, -1)
        direction = quat_apply_inverse(base, position - self.camera.get_world_positions())
        direction = direction * direction.new_tensor((1, -1, -1))
        _, visible = self.calibration.project(direction)
        mount = torch.stack((direction[:, 0], direction[:, 2], -direction[:, 1]), -1)
        return fixation_action_target(
            mount,
            self._target,
            max_delta=self.cfg.max_delta,
            angle_limit=self.cfg.angle_limit,
            visible=visible,
        )

    def fixation_error(self, position: torch.Tensor) -> torch.Tensor:
        base = position.new_tensor(self.camera.cfg.offset.rot).expand(self.num_envs, -1)
        direction = quat_apply_inverse(base, position - self.camera.get_world_positions())
        direction = torch.nn.functional.normalize(direction * direction.new_tensor((1, -1, -1)), dim=-1)
        tilt, pan = self._target.unbind(-1)
        actual = torch.stack((-tilt.cos() * pan.sin(), -tilt.sin(), tilt.cos() * pan.cos()), -1)
        return torch.atan2(torch.cross(actual, direction, dim=-1).norm(dim=-1), (actual * direction).sum(-1))


def commanded_gaze_angles(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Return the camera's executed tilt/pan targets [rad], without oracle geometry."""
    return env.action_manager.get_term("gaze").processed_actions


class LearnedGazeDinoTokens(GoalDinoTokens):
    """Render the camera commanded by the policy; oracle labels never steer it."""

    gaze_angles = staticmethod(commanded_gaze_angles)


def confirmed_grasp(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Report whether the oracle has switched fixation from the part to the receptacle."""
    return grasp_fixation_context(env).grasped[:, None].float()


def grasp_gated_oracle_labels(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Store current-observation gaze labels in a separate training-only group."""
    gaze = env.action_manager.get_term("gaze")
    target = fixation_position_w(env)
    actions, valid = gaze.oracle(target)
    error = gaze.fixation_error(target).rad2deg()
    log = env.extras.setdefault("log", {})
    log["Gaze/target_error_deg"] = torch.where(valid, error, 0).sum() / valid.sum().clamp_min(1)
    log["Gaze/within_1deg"] = (valid & (error <= 1)).float().mean()
    log["Gaze/valid_target_fraction"] = valid.float().mean()
    log["Gaze/goal_target_fraction"] = grasp_fixation_context(env).grasped.float().mean()
    return torch.cat((actions, valid[:, None].float()), dim=-1)


def motor_last_action(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Keep the original eight robot action inputs for actor/critic compatibility."""
    return env.action_manager.action[:, :8]


def motor_action_l2(env: ManagerBasedRLEnv) -> torch.Tensor:
    return env.action_manager.action[:, :8].square().sum(-1).clamp(-5000, 5000)


def motor_action_rate_l2(env: ManagerBasedRLEnv) -> torch.Tensor:
    current = env.action_manager.action[:, :8]
    previous = env.action_manager.prev_action[:, :8]
    return (current - previous).square().sum(-1).clamp(-5000, 5000)
