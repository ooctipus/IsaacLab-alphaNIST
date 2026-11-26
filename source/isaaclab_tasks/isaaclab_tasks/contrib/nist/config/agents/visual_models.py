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
from rsl_rl.utils import unpad_trajectories
from tensordict import TensorDict
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from isaaclab_tasks.contrib.nist.assembly_variants import ASSEMBLY_VARIANT_NAMES
from isaaclab_tasks.contrib.nist.config.agents.models import SimBaModel, SimBaNetwork
from isaaclab_tasks.contrib.nist.mdp.controller_history import CONTROLLER_STEP_PERIOD, valid_controller_frames


def _controller_frame_count(obs: TensorDict, mode: str, fusion_mode: str, width: int) -> int:
    if mode == "legacy":
        return 0
    if mode not in ("gru", "projection") or fusion_mode != "map_tokens" or width < 1:
        raise ValueError("Temporal ablations require map_tokens, a positive hidden width, and gru or projection.")
    if "controller_frames" not in obs or obs["controller_frames"].ndim != 3:
        raise ValueError("Enable the controller_history preset for the temporal actor.")
    count = obs["controller_frames"].shape[1]
    if not 1 <= count < CONTROLLER_STEP_PERIOD or mode == "gru" and count != 1:
        raise ValueError("Use exactly one control frame with a GRU and a positive history length with a projection.")
    return count


def _with_current_proprio(obs: TensorDict, frame_count: int) -> TensorDict:
    """Use the latest control frame for normalization and the privileged decoder bypass."""
    if not frame_count:
        return obs
    current = obs.copy()
    current["proprio"] = obs["controller_frames"][:, -1, :-1]
    return current


def _feedforward_projection(input_dim: int, output_dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(input_dim, output_dim), nn.SiLU())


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
    ) -> None:
        super().__init__()
        if min(vision_dim, vision_tokens, width, heads, blocks, spatial_channels, output_dim) <= 0 or width % heads:
            raise ValueError("Fusion dimensions must be positive and width divisible by heads.")
        self.vision_tokens = vision_tokens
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
        visual = self.vision_projection(vision.float()) + self.position_embedding
        tokens = torch.cat((self.cls.expand(len(vision), -1, -1), visual), dim=1)
        for block in self.blocks:
            tokens = block(tokens, self.allowed[None, None])
        tokens = self.norm(tokens)
        spatial = self.spatial_projection(tokens[:, 1:]).flatten(1)
        return self.readout(torch.cat((tokens[:, 0], spatial), dim=-1))


class AttentivePoolingBlock(nn.Module):
    """Update pooling queries using a read-only context sequence."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(width)
        self.context_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.feedforward = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )

    def forward(
        self, queries: torch.Tensor, context: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        context = self.context_norm(context)
        queries = (
            queries
            + self.attention(
                self.query_norm(queries), context, context, key_padding_mask=padding_mask, need_weights=False
            )[0]
        )
        return queries + self.feedforward(queries)


class AttentivePooling(nn.Module):
    """Pool camera tokens and optional controller tokens into learned queries."""

    def __init__(
        self,
        vision_dim: int,
        vision_tokens: int,
        width: int,
        heads: int,
        blocks: int,
        queries: int,
        output_dim: int,
        controller_sizes: tuple[int, ...] = (),
        frame_count: int = 0,
        frame_dim: int = 0,
    ) -> None:
        super().__init__()
        if min(vision_dim, vision_tokens, width, heads, blocks, queries, output_dim, *controller_sizes) <= 0:
            raise ValueError("Attentive pooling requires positive dimensions.")
        self.vision_projection = nn.Linear(vision_dim, width)
        # RGB keeps its learned retinal patch slots. Depth uses distinct slots per wrist view.
        self.position_embedding = nn.Parameter(torch.empty(vision_tokens, width))
        nn.init.normal_(self.position_embedding)
        self.queries = nn.Parameter(torch.empty(queries, width))
        nn.init.normal_(self.queries, std=0.02)
        self.controller_sizes = controller_sizes
        self.controller_projections = nn.ModuleList(nn.Linear(size, width) for size in controller_sizes)
        self.frame_projection = nn.Linear(frame_dim, width) if frame_count else None
        self.frame_lags = nn.Parameter(torch.zeros(frame_count, width)) if frame_count else None
        self.blocks = nn.ModuleList(AttentivePoolingBlock(width, heads) for _ in range(blocks))
        self.readout = nn.Sequential(
            nn.LayerNorm(width), nn.Flatten(1), nn.Linear(width * queries, output_dim), nn.GELU()
        )

    def forward(
        self, vision: torch.Tensor, controller: torch.Tensor, frame_valid: torch.Tensor | None = None
    ) -> torch.Tensor:
        context = self.vision_projection(vision.float()) + self.position_embedding
        padding_mask = None
        if self.frame_projection is not None:
            assert self.frame_lags is not None and frame_valid is not None
            frames = self.frame_projection(controller) + self.frame_lags
            # A single current frame is always valid. Wider windows may have reset padding.
            if self.frame_lags.shape[0] > 1:
                camera_padding = frame_valid.new_zeros((len(vision), context.shape[1]))
                padding_mask = torch.cat((camera_padding, ~frame_valid), dim=1)
            context = torch.cat((context, frames), dim=1)
        if self.controller_sizes:
            groups = controller.split(self.controller_sizes, dim=-1)
            controller_tokens = torch.stack(
                [projection(groups[index]) for index, projection in enumerate(self.controller_projections)], dim=1
            )
            context = torch.cat((context, controller_tokens), dim=1)
        queries = self.queries.unsqueeze(0).expand(len(vision), -1, -1)
        for block in self.blocks:
            queries = block(queries, context, padding_mask)
        return self.readout(queries)


def _recurrent_latent(
    recurrent: RNN, latent: torch.Tensor, masks: torch.Tensor | None, hidden_state: HiddenState
) -> torch.Tensor:
    """Restore valid frame features to their trajectory slots before the recurrent update."""
    if masks is None:
        return recurrent(latent).squeeze(0)
    padded = latent.new_zeros((masks.shape[0], masks.shape[1], latent.shape[-1]))
    padded[masks] = latent
    return recurrent(padded, masks, hidden_state)


class VisualAuxiliaryHeads(nn.Module):
    """Read position and task identity from the current visual embedding."""

    def __init__(self, dim: int, position_weight: float, task_weight: float) -> None:
        super().__init__()
        self.position_weight = position_weight
        self.task_weight = task_weight
        self.position = nn.Linear(dim, 3) if position_weight else None
        self.task = nn.Linear(dim, len(ASSEMBLY_VARIANT_NAMES)) if task_weight else None

    @classmethod
    def optional(
        cls,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        dim: int,
        position_weight: float,
        task_weight: float,
    ) -> VisualAuxiliaryHeads | None:
        if any("visual_targets" in groups for groups in obs_groups.values()):
            raise ValueError("Visual auxiliary labels must remain excluded from model inputs.")
        if any(not math.isfinite(weight) or weight < 0 for weight in (position_weight, task_weight)):
            raise ValueError("Visual auxiliary loss weights must be finite and nonnegative.")
        if not (position_weight or task_weight):
            return None
        if "visual_targets" not in obs or obs["visual_targets"].shape[-1] != 4:
            raise ValueError("Enable the visual_auxiliary preset to train the visual auxiliary heads.")
        return cls(dim, position_weight, task_weight)

    def loss(
        self, features: torch.Tensor, observations: TensorDict, masks: torch.Tensor | None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Score only real frames, in the same order used by visual fusion."""
        labels = observations["visual_targets"]
        if masks is not None:
            labels = labels[masks]
        labels = labels.detach()
        features = features.float()
        total = features.new_zeros(())
        metrics = {}
        if self.position is not None:
            target = labels[..., :3]
            prediction = self.position(features)
            loss = F.smooth_l1_loss(prediction, target, beta=0.05)
            total = total + self.position_weight * loss
            metrics["object_position"] = loss.detach()
            metrics["object_position_error_m"] = (prediction.detach() - target).norm(dim=-1).mean()
        if self.task is not None:
            target = labels[..., 3].long()
            logits = self.task(features)
            loss = F.cross_entropy(logits, target)
            total = total + self.task_weight * loss
            metrics["task_index"] = loss.detach()
            metrics["task_index_accuracy"] = (logits.detach().argmax(dim=-1) == target).float().mean()
        return total, metrics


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
        fusion_mode: str = "legacy",
        fusion_queries: int = 8,
        temporal_mode: str = "legacy",
        rnn_type: str = "gru",
        rnn_hidden_dim: int = 256,
        rnn_num_layers: int = 1,
        simba_blocks: int = 2,
        expansion_factor: int = 4,
        obs_normalization: bool = True,
        use_mixed_precision: bool = False,
        distribution_cfg: dict | None = None,
        object_position_loss_weight: float = 0.0,
        task_index_loss_weight: float = 0.0,
    ) -> None:
        if rnn_type not in ("gru", "lstm"):
            raise ValueError("rnn_type must be gru or lstm.")
        self.frame_count = _controller_frame_count(obs, temporal_mode, fusion_mode, rnn_hidden_dim)
        self.is_recurrent = temporal_mode != "projection"
        super().__init__(
            _with_current_proprio(obs, self.frame_count),
            obs_groups,
            obs_set,
            output_dim,
            obs_normalization=obs_normalization,
            distribution_cfg=distribution_cfg,
            rnn_type=rnn_type,
            rnn_hidden_dim=rnn_hidden_dim,
            rnn_num_layers=rnn_num_layers,
        )
        if fusion_mode not in ("legacy", "map_late", "map_tokens"):
            raise ValueError(f"Unsupported visual fusion mode: {fusion_mode}")
        self.tokenize_proprio = fusion_mode == "map_tokens"
        controller_sizes = ()
        if self.tokenize_proprio and not self.frame_count:
            # The foveated observation ends in executed gaze after the eight motor commands.
            gaze_dim = output_dim - 8
            controller_sizes = (self.obs_dim - output_dim, 8, gaze_dim) if gaze_dim else (self.obs_dim - 8, 8)
        if fusion_mode == "legacy":
            self.fusion = VisionFusion(
                obs["vision"].shape[-1],
                obs["vision"].shape[-2],
                fusion_width,
                fusion_heads,
                fusion_blocks,
                spatial_channels,
                fusion_dim,
            )
        else:
            self.fusion = AttentivePooling(
                obs["vision"].shape[-1],
                obs["vision"].shape[-2],
                fusion_width,
                fusion_heads,
                fusion_blocks,
                fusion_queries,
                fusion_dim + (self.obs_dim if self.tokenize_proprio else 0),
                controller_sizes,
                self.frame_count,
                self.obs_dim,
            )
        temporal_dim = self.obs_dim + fusion_dim
        self.rnn = RNN(temporal_dim, rnn_hidden_dim, rnn_num_layers, rnn_type) if self.is_recurrent else None
        self.projection = None if self.is_recurrent else _feedforward_projection(temporal_dim, rnn_hidden_dim)
        self.use_mixed_precision = use_mixed_precision
        self.output_dim = output_dim
        head_dim = self.distribution.input_dim if self.distribution is not None else output_dim
        self.mlp = SimBaNetwork(rnn_hidden_dim, head_dim, rnn_hidden_dim, simba_blocks, expansion_factor, "swish")
        if self.distribution is not None:
            self.distribution.init_mlp_weights(self.mlp)
        self.auxiliary_heads = VisualAuxiliaryHeads.optional(
            obs,
            obs_groups,
            temporal_dim if self.tokenize_proprio else fusion_dim,
            object_position_loss_weight,
            task_index_loss_weight,
        )
        self.auxiliary_features: torch.Tensor | None = None

    @property
    def output_std(self) -> torch.Tensor:
        """Report zero exploration noise for the deterministic DAgger logger."""
        if self.distribution is None:
            return next(self.fusion.parameters()).new_zeros(self.output_dim)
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
        if masks is not None and self.is_recurrent:
            # Fuse real frames only; reset-dependent trajectory padding can
            # otherwise multiply the visual activations in a PPO minibatch.
            obs = obs[masks]
        vision = obs["vision"]
        mixed_precision = self.use_mixed_precision and vision.is_cuda
        with torch.autocast("cuda", dtype=torch.bfloat16) if mixed_precision else nullcontext():
            frame_valid = None
            if self.frame_count:
                frames = obs["controller_frames"]
                frame_valid = valid_controller_frames(frames)
                proprio = self.obs_normalizer(frames[..., :-1])
            else:
                proprio = self.obs_normalizer(obs["proprio"])
            if isinstance(self.fusion, AttentivePooling):
                visual = self.fusion(vision, proprio, frame_valid)
            else:
                visual = self.fusion(vision)
            if self.auxiliary_heads is not None and torch.is_grad_enabled():
                self.auxiliary_features = visual
            latent = visual if self.tokenize_proprio else torch.cat((proprio, visual), dim=-1)
            if self.rnn is not None:
                result = _recurrent_latent(self.rnn, latent, masks, hidden_state)
            else:
                result = self.projection(latent)
        # The parent forward builds the action head and distribution outside autocast.
        return result.float() if mixed_precision else result

    def update_normalization(self, obs: TensorDict) -> None:
        super().update_normalization(_with_current_proprio(obs, self.frame_count))

    def accumulate_normalization(self, obs: TensorDict) -> None:
        super().accumulate_normalization(_with_current_proprio(obs, self.frame_count))

    def reset(self, dones: torch.Tensor | None = None, hidden_state: HiddenState = None) -> None:
        if self.rnn is not None:
            self.rnn.reset(dones, hidden_state)

    def get_hidden_state(self) -> HiddenState:
        return self.rnn.hidden_state if self.rnn is not None else None

    def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
        if self.rnn is not None:
            self.rnn.detach_hidden_state(dones)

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

    def __init__(self, input_shape: tuple[int, ...], output_dim: int = 128, spatial_tokens: bool = False) -> None:
        super().__init__()
        if len(input_shape) != 3 or input_shape[-1] != 1 or min(input_shape) < 1:
            raise ValueError(f"DepthEncoder expects [H, W, 1], received {input_shape}.")
        self.output_dim = output_dim
        self.spatial_tokens = spatial_tokens
        layers: list[nn.Module] = [
            nn.Conv2d(1, 16, kernel_size=5, stride=2, padding=2),
            nn.ELU(),
            nn.Conv2d(16, 32, kernel_size=5, stride=2, padding=2),
            nn.ELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
        ]
        if not spatial_tokens:
            layers.extend(
                (
                    SpatialSoftmax2d(64, math.ceil(input_shape[0] / 8), math.ceil(input_shape[1] / 8)),
                    nn.Linear(128, output_dim),
                    nn.ELU(),
                )
            )
        self.cnn = nn.Sequential(*layers)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        features = self.cnn(image.permute(0, 3, 1, 2).contiguous())
        return features.flatten(2).transpose(1, 2) if self.spatial_tokens else features


class DepthVisualFusion(nn.Module):
    """Fuse wrist views through the spatial-softmax readout or shared pooling."""

    def __init__(self, pooling: AttentivePooling | None = None, tokenize_proprio: bool = False) -> None:
        super().__init__()
        self.pooling = pooling
        self.tokenize_proprio = tokenize_proprio

    def forward(
        self, proprio: torch.Tensor, first: torch.Tensor, second: torch.Tensor, frame_valid: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.pooling is None:
            return torch.cat((proprio, first, second), dim=-1)
        pooled = self.pooling(torch.cat((first, second), dim=1), proprio, frame_valid)
        return pooled if self.tokenize_proprio else torch.cat((proprio, pooled), dim=-1)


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
        rnn_hidden_dim: int = 0,
        fusion_mode: str = "legacy",
        fusion_width: int = 256,
        fusion_heads: int = 4,
        fusion_blocks: int = 2,
        fusion_queries: int = 8,
        action_history_length: int = 5,
        temporal_mode: str = "legacy",
        object_position_loss_weight: float = 0.0,
        task_index_loss_weight: float = 0.0,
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
            rnn_hidden_dim: Shared GRU width, or zero for the feed-forward decoder.
            fusion_mode: Wrist fusion and proprioception placement.
            fusion_width: Attention embedding width.
            fusion_heads: Number of attention heads per block.
            fusion_blocks: Number of attention blocks.
            fusion_queries: Number of learned pooling queries.
            action_history_length: Number of previous motor-command frames in proprioception.
            temporal_mode: Use the legacy input, a one-frame GRU, or a projection over controller tokens.
            object_position_loss_weight: Weight of robot-frame object position supervision.
            task_index_loss_weight: Weight of assembly variant classification.
        """
        if latent_dim < 1:
            raise ValueError("latent_dim must be positive.")
        if rnn_hidden_dim < 0 or fusion_mode not in ("legacy", "map_late", "map_tokens"):
            raise ValueError("Invalid shared decoder recurrence or visual fusion mode.")
        self.frame_count = _controller_frame_count(obs, temporal_mode, fusion_mode, rnn_hidden_dim)
        self.latent_dim = latent_dim
        self.rnn_hidden_dim = rnn_hidden_dim
        self.is_recurrent = rnn_hidden_dim > 0 and temporal_mode != "projection"
        self.tokenize_proprio = fusion_mode == "map_tokens"
        visual_cfg, state_cfg = dict(visual_model_cfg), dict(state_model_cfg)
        visual_cfg.pop("class_name")
        state_cfg.pop("class_name")
        state_cfg["distribution_cfg"] = None
        if fusion_mode != "legacy":
            visual_cfg["encoder_cfg"] = {
                group: dict(cfg, spatial_tokens=True) for group, cfg in visual_cfg["encoder_cfg"].items()
            }
        decoder_cfg = visual_cfg | dict(
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
            expansion_factor=expansion_factor,
            activation=activation,
            norm=True,
            distribution_cfg=distribution_cfg,
        )
        super().__init__(_with_current_proprio(obs, self.frame_count), obs_groups, obs_set, output_dim, **decoder_cfg)
        if not self.obs_groups:
            raise ValueError("SharedDecoderActor requires deployment-available proprioception.")
        projection_cfg = {
            key: visual_cfg[key] for key in ("hidden_dim", "num_blocks", "expansion_factor", "activation", "norm")
        }
        visual_projection_dim = super()._get_latent_dim()
        pooling = None
        if fusion_mode != "legacy":
            token_count = sum(
                math.ceil(height / 8) * math.ceil(width / 8) for height, width, _ in self.encoder_input_shapes.values()
            )
            action_width = output_dim * action_history_length
            controller_sizes = (
                (self.obs_dim - action_width, action_width) if self.tokenize_proprio and not self.frame_count else ()
            )
            pooling = AttentivePooling(
                64,
                token_count,
                fusion_width,
                fusion_heads,
                fusion_blocks,
                fusion_queries,
                visual_projection_dim if self.tokenize_proprio else visual_projection_dim - self.obs_dim,
                controller_sizes,
                self.frame_count,
                self.obs_dim,
            )
        self.visual_fusion = DepthVisualFusion(pooling, self.tokenize_proprio)
        self.visual_projection = SimBaNetwork(visual_projection_dim, latent_dim, **projection_cfg)
        self.recurrent = RNN(self.obs_dim + latent_dim, rnn_hidden_dim, 1, "gru") if self.is_recurrent else None
        self.projection = (
            _feedforward_projection(self.obs_dim + latent_dim, rnn_hidden_dim)
            if temporal_mode == "projection"
            else None
        )
        self.state_encoder = SimBaModel(obs, obs_groups, "state_actor", latent_dim, **state_cfg)
        self.latent_normalizer = nn.LayerNorm(latent_dim, elementwise_affine=False)
        self.visual_latent: torch.Tensor | None = None
        self.state_latent: torch.Tensor | None = None
        self.auxiliary_heads = VisualAuxiliaryHeads.optional(
            obs, obs_groups, latent_dim, object_position_loss_weight, task_index_loss_weight
        )

    def _get_latent_dim(self) -> int:
        return self.rnn_hidden_dim or self.obs_dim + self.latent_dim

    def get_latent(
        self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> torch.Tensor:
        """Select a modality embedding and update the shared motor memory."""
        if masks is not None and self.is_recurrent:
            # Encode real frames only. Alignment targets use this same valid-frame order.
            obs = obs[masks]
        frame_valid = None
        if self.frame_count:
            frames = obs["controller_frames"]
            frame_valid = valid_controller_frames(frames)
            controller = self.obs_normalizer(frames[..., :-1])
            proprio = controller[:, -1]
        else:
            proprio = self.obs_normalizer(torch.cat([obs[group] for group in self.obs_groups], dim=-1))
            controller = proprio
        first_group, second_group = self.encoded_obs_groups
        first = self.encoder_normalizers[first_group](obs[first_group])
        second = self.encoder_normalizers[second_group](obs[second_group])
        if (masks is not None or self.projection is not None) and torch.is_grad_enabled():
            # Keep image and attention activations local to one frame chunk during backward.
            controller_chunks = controller.split(256)
            valid_chunks = (None,) * len(controller_chunks) if frame_valid is None else frame_valid.split(256)
            chunks = zip(controller_chunks, first.split(256), second.split(256), valid_chunks, strict=True)
            self.visual_latent = torch.cat(
                [checkpoint(self._encode_visual, *chunk, use_reentrant=False) for chunk in chunks]
            )
        else:
            self.visual_latent = self._encode_visual(controller, first, second, frame_valid)
        latent = self.visual_latent
        self.state_latent = None
        if POLICY_BRANCH in obs.keys():
            self.state_latent = self.latent_normalizer(self.state_encoder(obs))
            branch = obs[POLICY_BRANCH].bool()
            latent = torch.where(branch, self.state_latent, latent)
            if self.tokenize_proprio:
                # Keep controller inputs to the training-only state branch and the shared GRU width.
                proprio = torch.where(branch, proprio, 0.0)
        elif self.tokenize_proprio:
            proprio = torch.zeros_like(proprio)
        features = torch.cat((proprio, latent), dim=-1)
        if self.recurrent is not None:
            return _recurrent_latent(self.recurrent, features, masks, hidden_state)
        if self.projection is not None:
            return self.projection(features)
        return features

    def _encode_visual(
        self, controller: torch.Tensor, first: torch.Tensor, second: torch.Tensor, frame_valid: torch.Tensor | None
    ) -> torch.Tensor:
        first_group, second_group = self.encoded_obs_groups
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.rnn_hidden_dim > 0 and first.is_cuda):
            first_features = self.encoders[first_group](first)
            second_features = self.encoders[second_group](second)
            visual = self.visual_fusion(controller, first_features, second_features, frame_valid)
            latent = self.visual_projection(visual)
        return self.latent_normalizer(latent.float() if self.rnn_hidden_dim > 0 else latent)

    def reset(self, dones: torch.Tensor | None = None, hidden_state: HiddenState = None) -> None:
        if self.recurrent is not None:
            self.recurrent.reset(dones, hidden_state)

    def get_hidden_state(self) -> HiddenState:
        return self.recurrent.hidden_state if self.recurrent is not None else None

    def update_normalization(self, obs: TensorDict) -> None:
        """Update both encoders' input statistics during training."""
        super().update_normalization(_with_current_proprio(obs, self.frame_count))
        self.state_encoder.update_normalization(obs)

    def accumulate_normalization(self, obs: TensorDict) -> None:
        """Accumulate input statistics without changing the active rollout frame."""
        super().accumulate_normalization(_with_current_proprio(obs, self.frame_count))
        self.state_encoder.accumulate_normalization(obs)

    def as_jit(self) -> nn.Module:
        """Export the two-wrist visual actor without state inputs or routing metadata."""
        if self.is_recurrent or self.frame_count:
            raise NotImplementedError("Use native policy playback for the recurrent or temporal depth actor.")
        return _SharedDecoderVisualExport(self)

    def as_onnx(self, verbose: bool = False) -> nn.Module:
        """Return the visual-only actor with ONNX input metadata."""
        if self.is_recurrent or self.frame_count:
            raise NotImplementedError("Use native policy playback for the recurrent or temporal depth actor.")
        return _SharedDecoderVisualOnnx(self, verbose)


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
    """Standalone visual inference with no retained privileged encoder."""

    def __init__(self, model: SharedDecoderActor) -> None:
        super().__init__()
        if len(model.encoded_obs_groups) != 2:
            raise ValueError("Shared-decoder export requires exactly two wrist-image groups.")
        first, second = model.encoded_obs_groups
        self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
        self.first_normalizer = copy.deepcopy(model.encoder_normalizers[first])
        self.second_normalizer = copy.deepcopy(model.encoder_normalizers[second])
        self.first_encoder = copy.deepcopy(model.encoders[first])
        self.second_encoder = copy.deepcopy(model.encoders[second])
        self.visual_fusion = copy.deepcopy(model.visual_fusion)
        self.visual_head = copy.deepcopy(model.visual_projection)
        self.latent_normalizer = copy.deepcopy(model.latent_normalizer)
        self.decoder = copy.deepcopy(model.mlp)
        self.deterministic_output = model.distribution.as_deterministic_output_module()

    def forward(self, proprio: torch.Tensor, image_1: torch.Tensor, image_2: torch.Tensor) -> torch.Tensor:
        """Return requested actions from deployment observations only."""
        proprio = self.obs_normalizer(proprio)
        first = self.first_encoder(self.first_normalizer(image_1))
        second = self.second_encoder(self.second_normalizer(image_2))
        latent = self.latent_normalizer(self.visual_head(self.visual_fusion(proprio, first, second)))
        decoder_proprio = torch.zeros_like(proprio) if self.visual_fusion.tokenize_proprio else proprio
        return self.deterministic_output(self.decoder(torch.cat((decoder_proprio, latent), dim=-1)))

    @torch.jit.export
    def reset(self) -> None:
        """Reset recurrent state (no-op; histories are explicit observations)."""
        pass


class _SharedDecoderVisualOnnx(_SharedDecoderVisualExport):
    is_recurrent = False

    def __init__(self, model: SharedDecoderActor, verbose: bool) -> None:
        super().__init__(model)
        self.verbose = verbose
        self.state_dim = model.obs_dim
        self.image_groups = list(model.encoded_obs_groups)
        self.image_shapes = [model.encoder_input_shapes[group] for group in self.image_groups]

    def get_dummy_inputs(self) -> tuple[torch.Tensor, ...]:
        """Return representative deployment inputs for ONNX tracing."""
        return (torch.zeros(1, self.state_dim), *(torch.zeros(1, *shape) for shape in self.image_shapes))

    @property
    def input_names(self) -> list[str]:
        return ["proprio", *self.image_groups]

    @property
    def output_names(self) -> list[str]:
        return ["actions"]
