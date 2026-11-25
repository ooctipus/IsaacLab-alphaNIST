# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Flat Beta head and zero-encoder SimBa exports for seven-joint reaching."""

import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules.distribution import BetaDistribution
from torch import nn

from .models import SimBaModel


class ReachBetaDistribution(BetaDistribution):
    """Adapt the pinned Beta distribution's structured head to a flat SimBa output."""

    @property
    def input_dim(self) -> int:
        return 2 * self.output_dim

    def update(self, output: torch.Tensor) -> None:
        super().update(output.unflatten(-1, (2, self.output_dim)))

    def deterministic_output(self, output: torch.Tensor) -> torch.Tensor:
        return super().deterministic_output(output.unflatten(-1, (2, self.output_dim)))

    def as_deterministic_output_module(self) -> nn.Module:
        return _FlatBetaMean(self.output_dim, super().as_deterministic_output_module())

    def init_mlp_weights(self, mlp: nn.Module) -> None:
        projection = next(module for module in reversed(list(mlp.modules())) if isinstance(module, nn.Linear))
        nn.init.zeros_(projection.weight[self.output_dim :])
        nn.init.zeros_(projection.bias[self.output_dim :])


class _FlatBetaMean(nn.Module):
    def __init__(self, output_dim: int, mean: nn.Module) -> None:
        super().__init__()
        self.output_dim = output_dim
        self.mean = mean

    def forward(self, output: torch.Tensor) -> torch.Tensor:
        return self.mean(output.unflatten(-1, (2, self.output_dim)))


class ReachSimBaModel(SimBaModel):
    """Use native flat-observation exports for the encoder-free reach model."""

    def as_jit(self) -> nn.Module:
        if self.encoded_obs_groups:
            raise ValueError("ReachSimBaModel export requires flat observations without encoders.")
        return MLPModel.as_jit(self)

    def as_onnx(self, verbose: bool = False) -> nn.Module:
        if self.encoded_obs_groups:
            raise ValueError("ReachSimBaModel export requires flat observations without encoders.")
        return MLPModel.as_onnx(self, verbose)
