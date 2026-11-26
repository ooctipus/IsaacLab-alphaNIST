# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Control-step markers for reset-aware controller observations."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


CONTROLLER_STEP_PERIOD = 2**20
"""A float32-exact clock range, independent of episode time-limit offsets."""


def controller_step(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Stamp controller frames with the current control step."""
    return torch.full(
        (env.num_envs, 1),
        env.common_step_counter % CONTROLLER_STEP_PERIOD,
        device=env.device,
        dtype=torch.float32,
    )


def valid_controller_frames(frames: torch.Tensor) -> torch.Tensor:
    """Mark frames with the expected lag, excluding reset backfill."""
    clock = frames[..., -1]
    lag = torch.arange(clock.shape[-1] - 1, -1, -1, device=clock.device)
    return clock == (clock[..., -1:] - lag).remainder(CONTROLLER_STEP_PERIOD)
