# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Bilateral grasp state shared by the AlphaNIST training variants."""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import EventTermCfg, ManagerTermBase


class GraspFixationContext(ManagerTermBase):
    """Track bilateral holding with confirmed acquisition and contact loss.

    A startup event owns the state so it exists during observation initialization.
    Only the termination pass advances it, once per control step, independently
    of camera refreshes. Contacts are filtered to the active movable piece.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self.force_threshold = cfg.params["force_threshold"]
        self.confirmation_steps = cfg.params["confirmation_steps"]
        self.grasped = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.grasp_count = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.release_count = torch.zeros_like(self.grasp_count)
        self._never_done = torch.zeros_like(self.grasped)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor | None,
        force_threshold: float,
        confirmation_steps: int,
    ) -> None:
        self.reset(env_ids)

    def reset(self, env_ids=None) -> dict:
        ids = slice(None) if env_ids is None else env_ids
        self.grasped[ids] = False
        self.grasp_count[ids] = 0
        self.release_count[ids] = 0
        return {}

    def update(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        """Confirm both fingers exceed the target-contact threshold [N]."""
        holding = bilateral_target_contact(env, self.force_threshold)
        self.grasp_count.copy_(torch.where(holding, self.grasp_count + 1, 0).clamp_max(self.confirmation_steps))
        self.release_count.copy_(torch.where(holding, 0, self.release_count + 1).clamp_max(self.confirmation_steps))
        self.grasped |= self.grasp_count >= self.confirmation_steps
        self.grasped &= self.release_count < self.confirmation_steps
        return self._never_done


def bilateral_target_contact(
    env: ManagerBasedRLEnv, force_threshold: float, env_ids: torch.Tensor | slice = slice(None)
) -> torch.Tensor:
    """Check whether both fingers contact the active held part above the threshold [N]."""
    left = env.scene["left_finger_target_contact"].data.force_matrix_w.torch[env_ids]
    right = env.scene["right_finger_target_contact"].data.force_matrix_w.torch[env_ids]
    return (left.norm(dim=-1).flatten(1).amax(dim=1) > force_threshold) & (
        right.norm(dim=-1).flatten(1).amax(dim=1) > force_threshold
    )


def grasp_fixation_context(env: ManagerBasedRLEnv) -> GraspFixationContext:
    """Return the shared per-environment holding state."""
    return env.event_manager.get_term_cfg("grasp_fixation").func


def update_grasp_fixation(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Update fixation after physics without terminating any episode."""
    context = grasp_fixation_context(env)
    result = context.update(env)
    env.extras.setdefault("log", {})["Fixation/goal_fraction"] = context.grasped.float().mean()
    return result
