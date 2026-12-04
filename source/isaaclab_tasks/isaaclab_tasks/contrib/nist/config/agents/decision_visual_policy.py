# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Controller-aware gripper decisions for depth and recurrent RGB policies."""

import torch
from rsl_rl.modules import HiddenState
from rsl_rl.utils import unpad_trajectories
from tensordict import TensorDict
from torch import nn

from .models import SimBaModel
from .visual_models import SharedDecoderActor, VisualRecurrentModel


class SharedDecoderDecisionActor(SharedDecoderActor):
    """Read raw gripper readiness from deployment proprioception for either branch."""

    def get_latent(
        self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> torch.Tensor:
        controller = obs["proprio"][..., -2:]
        self.distribution.set_controller_state(controller[..., 1:] <= 0.0, 2.0 * controller[..., :1] - 1.0)
        return super().get_latent(obs, masks, hidden_state)

    def as_jit(self) -> nn.Module:
        """Export visual means with the physical gripper holding contract."""
        return _DecisionVisualExport(self)

    def as_onnx(self, verbose: bool = False) -> nn.Module:
        """Provide the same visual policy with ONNX input metadata."""
        return _DecisionVisualExport(self, verbose)


class _DecisionVisualExport(nn.Module):
    """Export visual inference with the same accepted-command holding as training."""

    is_recurrent = False

    def __init__(self, model: SharedDecoderDecisionActor, verbose: bool = False) -> None:
        super().__init__()
        self.desired = SharedDecoderActor.as_jit(model)
        self.state_dim = model.obs_dim
        self.image_groups = list(model.encoded_obs_groups)
        self.image_shapes = [model.encoder_input_shapes[group] for group in self.image_groups]
        self.verbose = verbose

    def forward(self, proprio: torch.Tensor, image_1: torch.Tensor, image_2: torch.Tensor) -> torch.Tensor:
        actions = self.desired(proprio, image_1, image_2)
        gripper = torch.where(proprio[..., -1:] <= 0.0, actions[..., 7:], 2.0 * proprio[..., -2:-1] - 1.0)
        return torch.cat((actions[..., :7], gripper), dim=-1)

    @torch.jit.export
    def reset(self) -> None:
        self.desired.reset()

    def get_dummy_inputs(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        parameter = next(self.desired.parameters())
        return (
            parameter.new_zeros((1, self.state_dim)),
            parameter.new_zeros((1, *self.image_shapes[0])),
            parameter.new_zeros((1, *self.image_shapes[1])),
        )

    @property
    def input_names(self) -> list[str]:
        return ["proprio", self.image_groups[0], self.image_groups[1]]

    @property
    def output_names(self) -> list[str]:
        return ["actions"]


class DepthDecisionActor(SimBaModel):
    """Direct depth policy reading controller state before proprioception normalization."""

    def get_latent(
        self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> torch.Tensor:
        controller = obs["proprio"][..., -2:]
        self.distribution.set_controller_state(controller[..., 1:] <= 0.0, 2.0 * controller[..., :1] - 1.0)
        return super().get_latent(obs, masks, hidden_state)


class VisualRecurrentDecisionModel(VisualRecurrentModel):
    """Apply the controller mask in the same unpadded order as the recurrent action head."""

    def get_latent(
        self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> torch.Tensor:
        controller = obs["proprio"][..., -2:]
        if masks is not None:
            controller = unpad_trajectories(controller, masks)
        self.distribution.set_controller_state(controller[..., 1:] <= 0.0, 2.0 * controller[..., :1] - 1.0)
        return super().get_latent(obs, masks, hidden_state)
