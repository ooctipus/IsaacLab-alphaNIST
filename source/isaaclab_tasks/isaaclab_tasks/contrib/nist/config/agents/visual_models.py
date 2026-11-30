# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Visual policy encoders, fusion and recurrent models for AlphaNIST."""

from __future__ import annotations

import copy
import math
from contextlib import nullcontext

import torch
from isaaceye.learning.fusion import FusionLayer
from rsl_rl.models import RNNModel
from rsl_rl.modules import RNN, HiddenState
from rsl_rl.modules.distribution import HeteroscedasticGaussianDistribution
from rsl_rl.utils import unpad_trajectories
from tensordict import TensorDict
from torch import nn
from torch.distributions import Normal

from isaaclab_tasks.contrib.nist.config.agents.models import SimBaModel, SimBaNetwork


class FoveatedGaussianDistribution(HeteroscedasticGaussianDistribution):
    """Retain the motor noise bounds and allow lower supervised gaze noise."""

    def update(self, mlp_output: torch.Tensor) -> None:
        mean, scale = mlp_output.unbind(dim=-2)
        bounds = self.log_std_range if self.std_type == "log" else self.std_range
        gaze_floor = math.log(1e-4) if self.std_type == "log" else 1e-4
        std = torch.cat((scale[..., :-2].clamp(*bounds), scale[..., -2:].clamp(gaze_floor, bounds[1])), dim=-1)
        if self.std_type == "log":
            std = std.exp()
        self._distribution = Normal(mean, std)


class VisionFusion(nn.Module):
    """Fovi language/vision fusion with text tokens removed.

    CLS attends to every token; spatial queries attend to CLS. A shared spatial
    projection preserves token order before concatenation with the learned CLS.
    """

    def __init__(
        self,
        vision_dim: int,
        vision_tokens: int,
        width: int = 256,
        heads: int = 4,
        blocks: int = 2,
        spatial_channels: int = 4,
        output_dim: int = 128,
        use_mixed_precision: bool = False,
    ) -> None:
        super().__init__()
        if min(vision_dim, vision_tokens, width, heads, blocks, spatial_channels, output_dim) <= 0 or width % heads:
            raise ValueError("Fusion dimensions must be positive and width divisible by heads.")
        self.vision_tokens = vision_tokens
        self.use_mixed_precision = use_mixed_precision
        self.vision_projection = nn.Linear(vision_dim, width)
        self.position_embedding = nn.Parameter(torch.empty(vision_tokens, width))
        nn.init.normal_(self.position_embedding)
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        self.blocks = nn.ModuleList(FusionLayer(width, heads) for _ in range(blocks))
        self.norm = nn.LayerNorm(width)
        allowed = torch.ones(1 + vision_tokens, 1 + vision_tokens, dtype=torch.bool)
        allowed[1:, 1:] = False
        self.register_buffer("allowed", allowed)
        self.spatial_projection = nn.Linear(width, spatial_channels)
        self.readout = nn.Sequential(nn.Linear(width + vision_tokens * spatial_channels, output_dim), nn.GELU())

    def forward(self, vision: torch.Tensor) -> torch.Tensor:
        """Fuse spatial tokens with shape (batch, patches, channels)."""
        if self.use_mixed_precision and vision.is_cuda:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return self._fuse(vision).float()
        return self._fuse(vision)

    def _fuse(self, vision: torch.Tensor) -> torch.Tensor:
        visual = self.vision_projection(vision.float())
        position_embedding, cls = self.position_embedding, self.cls
        if self.use_mixed_precision:
            # Keep FP32 parameters without promoting the entire token sequence.
            position_embedding = position_embedding.to(visual.dtype)
            cls = cls.to(visual.dtype)
        visual = visual + position_embedding
        tokens = torch.cat((cls.expand(len(vision), -1, -1), visual), dim=1)
        for block in self.blocks:
            tokens = block(tokens, self.allowed[None, None])
        tokens = self.norm(tokens)
        spatial = self.spatial_projection(tokens[:, 1:]).flatten(1)
        return self.readout(torch.cat((tokens[:, 0], spatial), dim=-1))


class FoveatedRgbEncoder(VisionFusion):
    """Encode cached DINO tokens using the existing fusion and positional embeddings."""

    def __init__(self, input_shape: tuple[int, ...], output_dim: int = 128, use_mixed_precision: bool = True) -> None:
        if len(input_shape) != 2:
            raise ValueError("Expected foveated RGB tokens with shape (patches, channels).")
        super().__init__(
            vision_dim=input_shape[1],
            vision_tokens=input_shape[0],
            output_dim=output_dim,
            use_mixed_precision=use_mixed_precision,
        )


class VisualRecurrentModel(RNNModel):
    """Frozen DINO tokens, trainable fusion, GRU memory and a SimBa action head.

    Only proprioception is empirically normalized. Privileged state and task
    identity cannot enter this actor. RSL-RL owns rollout and episode memory.
    """

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        *,
        fusion_dim: int = 128,
        fusion_width: int = 256,
        fusion_heads: int = 4,
        fusion_blocks: int = 2,
        spatial_channels: int = 4,
        rnn_type: str = "gru",
        rnn_hidden_dim: int = 256,
        rnn_num_layers: int = 1,
        simba_blocks: int = 2,
        expansion_factor: int = 4,
        obs_normalization: bool = True,
        use_mixed_precision: bool = False,
        compile_vision: bool = True,
        distribution_cfg: dict | None = None,
    ) -> None:
        if rnn_type not in ("gru", "lstm"):
            raise ValueError("rnn_type must be gru or lstm.")
        super().__init__(
            obs,
            obs_groups,
            obs_set,
            output_dim,
            obs_normalization=obs_normalization,
            distribution_cfg=distribution_cfg,
            rnn_type=rnn_type,
            rnn_hidden_dim=rnn_hidden_dim,
            rnn_num_layers=rnn_num_layers,
        )
        self.fusion = VisionFusion(
            obs["vision"].shape[-1],
            obs["vision"].shape[-2],
            fusion_width,
            fusion_heads,
            fusion_blocks,
            spatial_channels,
            fusion_dim,
        )
        if compile_vision and obs["vision"].is_cuda:
            self.fusion.compile(fullgraph=True)
        self.rnn = RNN(self.obs_dim + fusion_dim, rnn_hidden_dim, rnn_num_layers, rnn_type)
        self.use_mixed_precision = use_mixed_precision
        self.output_dim = output_dim
        head_dim = self.distribution.input_dim if self.distribution is not None else output_dim
        self.mlp = SimBaNetwork(rnn_hidden_dim, head_dim, rnn_hidden_dim, simba_blocks, expansion_factor, "swish")
        if self.distribution is not None:
            self.distribution.init_mlp_weights(self.mlp)

    @property
    def output_std(self) -> torch.Tensor:
        """Report zero exploration noise for the deterministic DAgger logger."""
        if self.distribution is None:
            return self.fusion.cls.new_zeros(self.output_dim)
        return self.distribution.std

    def _get_obs_dim(self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str) -> tuple[list[str], int]:
        if set(obs_groups[obs_set]) != {"proprio", "vision"}:
            raise ValueError("The visual actor accepts only proprio and vision observations.")
        if obs["vision"].ndim != 3 or obs["proprio"].ndim != 2:
            raise ValueError("Expected spatial vision tokens and current, unstacked proprioception.")
        return ["proprio"], obs["proprio"].shape[-1]

    def get_latent(
        self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> torch.Tensor:
        """Support both online DAgger steps and padded recurrent PPO sequences."""
        vision = obs["vision"]
        proprio = obs["proprio"]
        if masks is not None:
            # Fuse real frames only; reset-dependent trajectory padding can
            # otherwise multiply the visual activations in a PPO minibatch.
            vision = vision[masks]
            proprio = proprio[masks]
        mixed_precision = self.use_mixed_precision and vision.is_cuda
        with torch.autocast("cuda", dtype=torch.bfloat16) if mixed_precision else nullcontext():
            visual = self.fusion(vision.reshape(-1, *vision.shape[-2:]))
            visual = visual.reshape(*vision.shape[:-2], -1)
            proprio = self.obs_normalizer(proprio)
            latent = torch.cat((proprio, visual), dim=-1)
            if masks is not None:
                padded_latent = latent.new_zeros(*masks.shape, latent.shape[-1])
                padded_latent[masks] = latent
                latent = padded_latent
            result = self.rnn(latent, masks, hidden_state)
            result = result if masks is not None else result.squeeze(0)
        # The parent forward builds the action head and distribution outside autocast.
        return result.float() if mixed_precision else result

    def as_jit(self) -> nn.Module:
        raise NotImplementedError("Use the NIST visual playback script to include fusion and DINO preprocessing.")

    def as_onnx(self, verbose: bool = False) -> nn.Module:
        raise NotImplementedError("Use the NIST visual playback script to include fusion and DINO preprocessing.")


class SpatialSoftmax2d(nn.Module):
    """Spatial pooling retaining the depth checkpoint's parameter and buffer layout."""

    def __init__(self, num_channels: int, height: int, width: int) -> None:
        super().__init__()
        y, x = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height) if height > 1 else torch.zeros(1),
            torch.linspace(-1.0, 1.0, width) if width > 1 else torch.zeros(1),
            indexing="ij",
        )
        self.register_buffer("pos_x", x.reshape(1, 1, -1), persistent=False)
        self.register_buffer("pos_y", y.reshape(1, 1, -1), persistent=False)
        self.log_temperature = nn.Parameter(torch.zeros(1, num_channels, 1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return ``[N, 2*C]`` coordinates from feature maps shaped ``[N, C, H, W]``."""
        temperature = self.log_temperature.exp().clamp_min(1.0e-3).reshape(1, -1, 1)
        weights = (features.flatten(start_dim=2) / temperature).softmax(dim=-1)
        positions = torch.cat((self.pos_x.reshape(1, -1), self.pos_y.reshape(1, -1))).T
        return (weights @ positions).transpose(1, 2).reshape(features.shape[0], -1)


class DepthEncoder(nn.Module):
    """Encode ``[N, H, W, 1]`` normalized depth without a validity-mask channel."""

    def __init__(self, input_shape: tuple[int, ...], output_dim: int = 128, use_mixed_precision: bool = False) -> None:
        super().__init__()
        if len(input_shape) != 3 or input_shape[-1] != 1 or min(input_shape) < 1:
            raise ValueError(f"DepthEncoder expects [H, W, 1], received {input_shape}.")
        self.output_dim = output_dim
        self.use_mixed_precision = use_mixed_precision
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, stride=2, padding=2),
            nn.ELU(),
            nn.Conv2d(16, 32, kernel_size=5, stride=2, padding=2),
            nn.ELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            SpatialSoftmax2d(64, math.ceil(input_shape[0] / 8), math.ceil(input_shape[1] / 8)),
            nn.Linear(128, output_dim),
            nn.ELU(),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if self.use_mixed_precision and image.is_cuda:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return self.cnn(image.permute(0, 3, 1, 2)).float()
        return self.cnn(image.permute(0, 3, 1, 2))


POLICY_BRANCH = "shared_decoder_branch"
"""Training-only observation of shape ``[N, 1]``: zero selects vision, one selects state."""


class SharedDecoderActor(SimBaModel):
    """Encode each modality into a common latent consumed by one action decoder.

    Both branches also receive the visual model's normalized passthrough inputs
    (proprioception). Omitting :data:`POLICY_BRANCH` selects visual-only inference,
    which requires no privileged state observations. The collector owns branch
    selection; this model does not decide when to switch controllers.
    """

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        visual_model_cfg: dict,
        state_model_cfg: dict,
        distribution_cfg: dict,
        latent_dim: int = 64,
        hidden_dim: int = 256,
        num_blocks: int = 2,
        expansion_factor: int = 4,
        activation: str = "swish",
    ) -> None:
        """Build modality encoders, a normalized bottleneck and a distribution head.

        Args:
            obs: Example observations with a leading environment dimension.
            obs_groups: Observation sets including the visual set and ``state_actor``.
            obs_set: Visual observation set, normally ``actor``.
            output_dim: Number of action components.
            visual_model_cfg: SimBa encoder configuration for deployment inputs.
            state_model_cfg: SimBa encoder configuration for privileged state inputs.
            distribution_cfg: RSL-RL action distribution configuration.
            latent_dim: Shared bottleneck dimension.
            hidden_dim: Shared decoder width.
            num_blocks: Number of residual decoder blocks.
            expansion_factor: Decoder residual expansion factor.
            activation: Decoder activation name.
        """
        if latent_dim < 1:
            raise ValueError("latent_dim must be positive.")
        self.latent_dim = latent_dim
        visual_cfg, state_cfg = dict(visual_model_cfg), dict(state_model_cfg)
        visual_cfg.pop("class_name")
        state_cfg.pop("class_name")
        state_cfg["distribution_cfg"] = None
        decoder_cfg = visual_cfg | dict(
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
            expansion_factor=expansion_factor,
            activation=activation,
            norm=True,
            distribution_cfg=distribution_cfg,
        )
        super().__init__(obs, obs_groups, obs_set, output_dim, **decoder_cfg)
        if not self.obs_groups:
            raise ValueError("SharedDecoderActor requires deployment-available proprioception.")
        projection_cfg = {
            key: visual_cfg[key] for key in ("hidden_dim", "num_blocks", "expansion_factor", "activation", "norm")
        }
        self.visual_projection = SimBaNetwork(super()._get_latent_dim(), latent_dim, **projection_cfg)
        self.state_encoder = SimBaModel(obs, obs_groups, "state_actor", latent_dim, **state_cfg)
        self.latent_normalizer = nn.LayerNorm(latent_dim, elementwise_affine=False)
        self.visual_latent: torch.Tensor | None = None
        self.state_latent: torch.Tensor | None = None

    def _get_latent_dim(self) -> int:
        return self.obs_dim + self.latent_dim

    def get_latent(
        self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> torch.Tensor:
        """Select a modality embedding and append deployment proprioception."""
        visual_features = super().get_latent(obs)
        self.visual_latent = self.latent_normalizer(self.visual_projection(visual_features))
        latent = self.visual_latent
        self.state_latent = None
        if POLICY_BRANCH in obs.keys():
            self.state_latent = self.latent_normalizer(self.state_encoder(obs))
            latent = torch.where(obs[POLICY_BRANCH].bool(), self.state_latent, latent)
        return torch.cat((visual_features[..., : self.obs_dim], latent), dim=-1)

    def update_normalization(self, obs: TensorDict) -> None:
        """Update both encoders' input statistics during training."""
        super().update_normalization(obs)
        self.state_encoder.update_normalization(obs)

    def accumulate_normalization(self, obs: TensorDict) -> None:
        """Accumulate input statistics without changing the active rollout frame."""
        super().accumulate_normalization(obs)
        self.state_encoder.accumulate_normalization(obs)

    def as_jit(self) -> nn.Module:
        """Export the visual actor without state inputs or routing metadata."""
        if list(self.encoded_obs_groups) == ["vision"]:
            return _SharedDecoderRgbExport(self)
        return _SharedDecoderDepthExport(self)

    def as_onnx(self, verbose: bool = False) -> nn.Module:
        """Return the visual-only actor with ONNX input metadata."""
        if list(self.encoded_obs_groups) == ["vision"]:
            return _SharedDecoderRgbExport(self, verbose)
        return _SharedDecoderDepthExport(self, verbose)


class SharedDecoderCritic(SimBaModel):
    """Predict each behavior branch's return from privileged observations."""

    def __init__(
        self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str, output_dim: int, **kwargs
    ) -> None:
        if output_dim != 1:
            raise ValueError("SharedDecoderCritic returns one selected value per environment.")
        super().__init__(obs, obs_groups, obs_set, 2, **kwargs)

    def forward(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
        stochastic_output: bool = False,
    ) -> torch.Tensor:
        """Select the value head corresponding to the generating branch."""
        obs = unpad_trajectories(obs, masks) if masks is not None else obs
        values = super().forward(obs, hidden_state=hidden_state)
        if POLICY_BRANCH not in obs.keys():
            return values[..., :1]
        return values.gather(-1, obs[POLICY_BRANCH].long())


class _SharedDecoderVisualExport(nn.Module):
    """Common visual-only decoder and its deployment input metadata."""

    is_recurrent = False

    def __init__(self, model: SharedDecoderActor, verbose: bool = False) -> None:
        super().__init__()
        self.verbose = verbose
        self.state_dim = model.obs_dim
        self.image_groups = list(model.encoded_obs_groups)
        self.image_shapes = [model.encoder_input_shapes[group] for group in self.image_groups]
        self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
        self.visual_head = copy.deepcopy(model.visual_projection)
        self.latent_normalizer = copy.deepcopy(model.latent_normalizer)
        self.decoder = copy.deepcopy(model.mlp)
        self.deterministic_output = model.distribution.as_deterministic_output_module()

    def decode(self, proprio: torch.Tensor, encoded: torch.Tensor) -> torch.Tensor:
        proprio = self.obs_normalizer(proprio)
        latent = self.latent_normalizer(self.visual_head(torch.cat((proprio, encoded), dim=-1)))
        return self.deterministic_output(self.decoder(torch.cat((proprio, latent), dim=-1)))

    @torch.jit.unused
    def get_dummy_inputs(self) -> tuple[torch.Tensor, ...]:
        """Return representative deployment inputs for ONNX tracing."""
        return (torch.zeros(1, self.state_dim), *(torch.zeros(1, *shape) for shape in self.image_shapes))

    @property
    def input_names(self) -> list[str]:
        return ["proprio"] + self.image_groups

    @property
    def output_names(self) -> list[str]:
        return ["actions"]

    @torch.jit.export
    def reset(self) -> None:
        """Reset recurrent state (no-op; histories are explicit observations)."""
        pass


class _SharedDecoderRgbExport(_SharedDecoderVisualExport):
    def __init__(self, model: SharedDecoderActor, verbose: bool = False) -> None:
        super().__init__(model, verbose)
        self.encoder = copy.deepcopy(model.encoders["vision"])
        self.normalizer = copy.deepcopy(model.encoder_normalizers["vision"])

    def forward(self, proprio: torch.Tensor, vision: torch.Tensor) -> torch.Tensor:
        return self.decode(proprio, self.encoder(self.normalizer(vision)))


class _SharedDecoderDepthExport(_SharedDecoderVisualExport):
    def __init__(self, model: SharedDecoderActor, verbose: bool = False) -> None:
        super().__init__(model, verbose)
        if len(self.image_groups) != 2:
            raise ValueError("Shared-decoder depth export requires exactly two wrist-image groups.")
        first, second = self.image_groups
        self.first_normalizer = copy.deepcopy(model.encoder_normalizers[first])
        self.second_normalizer = copy.deepcopy(model.encoder_normalizers[second])
        self.first_encoder = copy.deepcopy(model.encoders[first])
        self.second_encoder = copy.deepcopy(model.encoders[second])

    def forward(self, proprio: torch.Tensor, image_1: torch.Tensor, image_2: torch.Tensor) -> torch.Tensor:
        first = self.first_encoder(self.first_normalizer(image_1))
        second = self.second_encoder(self.second_normalizer(image_2))
        return self.decode(proprio, torch.cat((first, second), dim=-1))
