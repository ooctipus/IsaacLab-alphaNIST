# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Domain-agnostic reward terms shared across terrain and factory tasks.

- :func:`action_l2_clamped` / :func:`action_rate_l2_clamped` — generic L2
  action penalties with a saturation clamp.
- :func:`success_reward` — reads the assembly state tracked by the
  ``progress_context`` termination term.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def action_rate_l2_clamped(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Penalize the rate of change of the actions using L2 squared kernel."""
    return torch.sum(torch.square(env.action_manager.action - env.action_manager.prev_action), dim=1).clamp(-5000, 5000)


def action_l2_clamped(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Penalize the actions using L2 squared kernel."""
    return torch.sum(torch.square(env.action_manager.action), dim=1).clamp(-5000, 5000)


def success_reward(env: ManagerBasedRLEnv, context: str = "progress_context") -> torch.Tensor:
    return env.termination_manager.get_term_cfg(context).func.is_success.float()


def unsuccessful_termination(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Count every failed terminal outcome, including a finite-horizon timeout."""
    success = env.termination_manager.get_term_cfg("progress_context").func.is_success
    return (env.termination_manager.dones & ~success).float()


def zero_reward_on_solver_reset(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Replace invalid-world rewards after the additive reward terms."""
    from .terminations import solver_reset_required

    env.reward_manager._reward_buf[solver_reset_required(env)] = 0.0
    return torch.zeros_like(env.reward_manager._reward_buf)
