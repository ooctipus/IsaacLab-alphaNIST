# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Recurrent PPO with joint gaze supervision on RSL-RL's normalization branch.

The update and construction adapters follow RSL-RL b5eccc6. Keep rollout-frame
normalization, optimizer ordering, and distributed reductions aligned with that
revision. RND, symmetry augmentation, and adaptive learning rates are deliberately
outside the validated AlphaNIST recipe.
"""

from __future__ import annotations

import math

import torch
from isaaceye.learning.oracle_ppo import gaze_loss
from rsl_rl.algorithms import PPO
from rsl_rl.env import VecEnv
from rsl_rl.modules import commit_normalization, distributed_mean_var
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import resolve_callable, resolve_obs_groups, unpad_trajectories
from tensordict import TensorDict

from .storage import RecurrentRolloutStorage
from .visual_models import POLICY_BRANCH, SharedDecoderActor, SharedDecoderCritic


class NistVisualPPO(PPO):
    """Memory-bounded recurrent PPO shared by all AlphaNIST camera variants."""

    def __init__(self, *args, **kwargs):
        if kwargs.get("schedule", "adaptive") != "fixed":
            raise ValueError("Visual PPO requires a fixed learning rate.")
        if kwargs.get("rnd_cfg") is not None or kwargs.get("symmetry_cfg") is not None:
            raise ValueError("AlphaNIST visual PPO does not support RND or symmetry augmentation.")
        super().__init__(*args, **kwargs)

    def compute_auxiliary_loss(self, batch: RolloutStorage.Batch) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return self.actor.output_mean.new_zeros(()), {}

    def update(self) -> dict[str, float]:
        losses = self._update()
        # Recurrent padding varies with episode resets. Release unused training
        # allocations after update-local tensors have gone out of scope, before
        # Warp needs the shared GPU heap for the next rollout. Keep this policy
        # identical for learned-gaze and uniform-camera PPO.
        if torch.device(self.device).type == "cuda":
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()
        return losses

    def _update(self) -> dict[str, float]:
        """Preserve the pinned PPO update while adding the gaze objective."""
        losses = dict(value=0.0, surrogate=0.0, entropy=0.0)
        if self.actor.is_recurrent or self.critic.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        count = 0
        for batch in generator:
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    mean, var = distributed_mean_var(batch.advantages, self.is_multi_gpu, unbiased=True)
                    batch.advantages = (batch.advantages - mean) / (torch.sqrt(var) + 1e-8)
            self.actor(
                batch.observations,
                masks=batch.masks,
                hidden_state=batch.hidden_states[0],
                stochastic_output=True,
            )
            actions_log_prob = self.actor.get_output_log_prob(batch.actions)
            values = self.critic(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1])
            entropy = self.actor.output_entropy
            ratio = torch.exp(actions_log_prob - batch.old_actions_log_prob.squeeze())
            surrogate = -batch.advantages.squeeze() * ratio
            clipped = -batch.advantages.squeeze() * ratio.clamp(1.0 - self.clip_param, 1.0 + self.clip_param)
            surrogate_loss = torch.maximum(surrogate, clipped).mean()
            if self.use_clipped_value_loss:
                value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                value_loss = torch.maximum(
                    (values - batch.returns).square(), (value_clipped - batch.returns).square()
                ).mean()
            else:
                value_loss = (batch.returns - values).square().mean()
            auxiliary, metrics = self.compute_auxiliary_loss(batch)
            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean() + auxiliary
            self.optimizer.zero_grad()
            loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            # Match Python's double-precision accumulation without synchronizing
            # the host after every minibatch. Transfer the final metrics once.
            losses["value"] += value_loss.detach().double()
            losses["surrogate"] += surrogate_loss.detach().double()
            losses["entropy"] += entropy.mean().detach().double()
            for key, value in metrics.items():
                losses[key] = losses.get(key, 0.0) + value.detach().double()
            count += 1
        if not count:
            raise ValueError("PPO requires at least one minibatch.")
        values = torch.stack(list(losses.values())) / count
        if self.is_multi_gpu:
            values = values.float()
            torch.distributed.all_reduce(values)
            values /= self.gpu_world_size
        losses = dict(zip(losses, values.tolist(), strict=True))
        commit_normalization((self.actor, self.critic), self.is_multi_gpu)
        self.storage.clear()
        return losses

    @staticmethod
    def construct_algorithm(obs, env, cfg: dict, device: str) -> NistVisualPPO:
        """Inject bounded storage without patching the RSL-RL runner or factory."""
        alg_class = resolve_callable(cfg["algorithm"].pop("class_name"))
        actor_class = resolve_callable(cfg["actor"].pop("class_name"))
        critic_class = resolve_callable(cfg["critic"].pop("class_name"))
        cfg["obs_groups"] = resolve_obs_groups(obs, cfg["obs_groups"], ["actor", "critic"])
        if any("oracle" in groups for groups in cfg["obs_groups"].values()):
            raise ValueError("Oracle labels must remain excluded from model inputs.")
        if cfg["algorithm"].pop("share_cnn_encoders", False):
            raise ValueError("AlphaNIST uses separate visual actor and privileged critic encoders.")
        actor = actor_class(obs, cfg["obs_groups"], "actor", env.num_actions, **cfg["actor"]).to(device)
        critic = critic_class(obs, cfg["obs_groups"], "critic", 1, **cfg["critic"]).to(device)
        print(f"Actor Model: {actor}")
        print(f"Critic Model: {critic}")
        storage = RecurrentRolloutStorage("rl", env.num_envs, cfg["num_steps_per_env"], obs, [env.num_actions], device)
        algorithm = alg_class(
            actor,
            critic,
            storage,
            device=device,
            **cfg["algorithm"],
            multi_gpu_cfg=cfg["multi_gpu"],
        )
        actor.accumulate_normalization(obs)
        critic.accumulate_normalization(obs)
        commit_normalization((actor, critic), algorithm.is_multi_gpu)
        algorithm.compile(cfg.get("torch_compile_mode"))
        return algorithm


class NistOraclePPO(NistVisualPPO):
    """Add gaze supervision to the shared visual PPO update."""

    def __init__(self, *args, oracle_weight=1.0, oracle_std=1e-4, **kwargs):
        if not math.isfinite(oracle_weight) or oracle_weight < 0:
            raise ValueError("oracle_weight must be finite and nonnegative.")
        if not math.isfinite(oracle_std) or oracle_std <= 0:
            raise ValueError("oracle_std must be finite and positive.")
        super().__init__(*args, **kwargs)
        self.oracle_weight = oracle_weight
        self.oracle_std = oracle_std

    def compute_auxiliary_loss(self, batch: RolloutStorage.Batch) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        labels = batch.observations["oracle"]
        if batch.masks is not None:
            labels = unpad_trajectories(labels, batch.masks)
        labels = labels.reshape(-1, 3)
        loss = gaze_loss(
            self.actor.output_mean[..., -2:].reshape(-1, 2).float(),
            self.actor.output_std[..., -2:].reshape(-1, 2).float(),
            labels,
            self.oracle_std,
        )
        return self.oracle_weight * loss, {
            "oracle": loss.detach(),
            "oracle_valid": (labels[:, 2] > 0.5).float().mean().detach(),
        }


STATE_LATENT_TARGET = "shared_decoder_target"
"""Training-only observation: detached state embedding captured by the behavior policy."""


class SharedDecoderPPO(PPO):
    """Train both paths on their own trajectories, with optional visual alignment.

    Routing and frozen rollout-time state targets are stored as training-only
    observation fields, so the standard RSL-RL storage retains them through shuffling.
    Path selection changes only at episode boundaries. Recurrent models, RND, and
    symmetry augmentation are intentionally unsupported by this initial algorithm.
    """

    def __init__(
        self,
        *args,
        state_rollout_prob: float = 0.5,
        state_rollout_prob_final: float = 0.0,
        schedule_start: int = 5000,
        schedule_end: int = 35000,
        alignment_coef: float = 0.1,
        alignment_decay: bool = True,
        state_rollout_prob_floor: float | None = None,
        oracle_weight: float = 0.0,
        oracle_std: float = 1e-4,
        **kwargs,
    ) -> None:
        """Configure episode mixing and cosine decay to visual-only PPO.

        Args:
            *args: Arguments forwarded to RSL-RL PPO.
            state_rollout_prob: Initial probability of state-controlled episodes.
            state_rollout_prob_final: Final probability of state-controlled episodes.
            schedule_start: Completed updates before decay begins.
            schedule_end: Completed updates at which decay finishes.
            alignment_coef: Initial mean squared latent alignment weight.
            alignment_decay: Whether to decay alignment along with the state rollout schedule.
            state_rollout_prob_floor: Optional lower bound on the scheduled state probability. Unlike
                ``state_rollout_prob_final``, this clamps the original curve without changing its earlier values.
            oracle_weight: Weight of gaze supervision on the generating branch.
            oracle_std: Target standard deviation for the two gaze commands.
            **kwargs: Keyword arguments forwarded to RSL-RL PPO.
        """
        if not 0 <= state_rollout_prob_final <= state_rollout_prob <= 1:
            raise ValueError("State rollout probabilities must satisfy 0 <= final <= initial <= 1.")
        if state_rollout_prob_floor is not None and not 0 <= state_rollout_prob_floor <= state_rollout_prob:
            raise ValueError("State rollout probability floor must lie between zero and the initial probability.")
        if not 0 <= schedule_start < schedule_end or not math.isfinite(alignment_coef) or alignment_coef < 0:
            raise ValueError("Invalid schedule bounds or negative alignment coefficient.")
        super().__init__(*args, **kwargs)
        if self.actor.is_recurrent or self.critic.is_recurrent or self.rnd or self.symmetry:
            raise ValueError("SharedDecoderPPO supports feed-forward models without RND or symmetry augmentation.")
        if not isinstance(self.actor, SharedDecoderActor) or not isinstance(self.critic, SharedDecoderCritic):
            raise TypeError("SharedDecoderPPO requires SharedDecoderActor and SharedDecoderCritic.")
        if not math.isfinite(oracle_weight) or oracle_weight < 0:
            raise ValueError("oracle_weight must be finite and nonnegative.")
        if not math.isfinite(oracle_std) or oracle_std <= 0:
            raise ValueError("oracle_std must be finite and positive.")
        if oracle_weight and self.storage.actions.shape[-1] != 10:
            raise ValueError("Oracle supervision requires eight motor actions followed by two gaze actions.")
        self.oracle_weight = oracle_weight
        self.oracle_std = oracle_std
        self.state_rollout_prob_initial = state_rollout_prob
        self.state_rollout_prob_final = state_rollout_prob_final
        self.schedule_start = schedule_start
        self.schedule_end = schedule_end
        self.alignment_coef = alignment_coef
        self.alignment_decay = alignment_decay
        self.state_rollout_prob_floor = state_rollout_prob_floor
        self.schedule_updates = 0
        self._state_episode_mask: torch.Tensor | None = None
        self._reset_policy_routing = "reset_policy_branch" in self.storage.observations
        self._episode_counts = torch.zeros(2, 3, device=self.device)

    @property
    def schedule_weight(self) -> float:
        """Remaining cosine weight of state guidance."""
        progress = (self.schedule_updates - self.schedule_start) / (self.schedule_end - self.schedule_start)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))

    @property
    def state_rollout_prob(self) -> float:
        """Current probability used when starting new episodes."""
        probability = self.state_rollout_prob_final + self.schedule_weight * (
            self.state_rollout_prob_initial - self.state_rollout_prob_final
        )
        if self.state_rollout_prob_floor is not None:
            return max(probability, self.state_rollout_prob_floor)
        return probability

    def act(self, obs: TensorDict) -> torch.Tensor:
        """Sample from the selected path and retain its actual behavior likelihood."""
        if self._state_episode_mask is None:
            self._state_episode_mask = self._sample_state_episodes(obs)
        routed_obs = self._with_branch(obs)
        actions = super().act(routed_obs)
        # Rollout parameters and normalization are fixed, giving a stable target for all PPO epochs.
        self.transition.observations[STATE_LATENT_TARGET] = self._raw_actor.state_latent.detach()
        return actions

    def process_env_step(self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict) -> None:
        """Record the generating path and resample controllers only for finished episodes."""
        finished = dones.view(-1).bool()
        successes = extras.get("successes", torch.zeros_like(finished)).view(-1).float()
        for branch in range(2):
            selected = finished & (self._state_episode_mask == bool(branch))
            self._episode_counts[branch, 0] += selected.sum()
            self._episode_counts[branch, 1] += (selected * successes).sum()
            self._episode_counts[branch, 2] += (self._state_episode_mask == bool(branch)).sum()
        super().process_env_step(obs, rewards, dones, extras)
        sampled = self._sample_state_episodes(obs)
        self._state_episode_mask = torch.where(finished, sampled, self._state_episode_mask)

    def compute_returns(self, obs: TensorDict) -> None:
        """Compute GAE along each generating policy's trajectories and normalize by path."""
        normalize_per_batch = self.normalize_advantage_per_mini_batch
        self.normalize_advantage_per_mini_batch = True
        try:
            super().compute_returns(self._with_branch(obs))
        finally:
            self.normalize_advantage_per_mini_batch = normalize_per_batch
        if not normalize_per_batch:
            self.storage.advantages = self._normalize_advantages(
                self.storage.advantages, self.storage.observations[POLICY_BRANCH]
            )

    def update(self) -> dict[str, float]:
        """Optimize branch-balanced PPO and optional one-way latent alignment."""
        metrics = torch.zeros(11 if self.oracle_weight else 9, device=self.device)
        alignment_weight = self.alignment_coef * (
            self.schedule_weight if self.alignment_decay and not self._reset_policy_routing else 1.0
        )
        state_weight = (
            1.0 if self._reset_policy_routing else self.state_rollout_prob / max(self.state_rollout_prob_initial, 1e-8)
        )
        branch_weights = torch.tensor([1.0, state_weight], device=self.device)
        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for batch in generator:
            obs = batch.observations
            branch = obs[POLICY_BRANCH]
            advantages = batch.advantages
            if self.normalize_advantage_per_mini_batch:
                advantages = self._normalize_advantages(advantages, branch)
            self.actor(obs, stochastic_output=True)
            log_prob = self.actor.get_output_log_prob(batch.actions)
            values = self.critic(obs)
            entropy = self.actor.output_entropy
            with torch.no_grad():
                kl = self.actor.get_kl_divergence(batch.old_distribution_params, self.actor.output_distribution_params)
                kl_stats = self._branch_statistics(kl, branch)
                kl_means = kl_stats[:, 0] / kl_stats[:, 2].clamp_min(1)
                self._adapt_learning_rate(kl_means.max())

            ratio = (log_prob - batch.old_actions_log_prob.squeeze(-1)).exp()
            surrogate = torch.maximum(
                -advantages.squeeze(-1) * ratio,
                -advantages.squeeze(-1) * ratio.clamp(1 - self.clip_param, 1 + self.clip_param),
            )
            value_errors = (values - batch.returns).square()
            if self.use_clipped_value_loss:
                clipped_values = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                value_errors = torch.maximum(value_errors, (clipped_values - batch.returns).square())

            counts = kl_stats[:, 2]
            weights = branch_weights * (counts > 0)
            weights = weights / weights.sum().clamp_min(1e-8)
            surrogate_by_branch = self._branch_losses(surrogate, branch, counts)
            value_by_branch = self._branch_losses(value_errors, branch, counts)
            entropy_by_branch = self._branch_losses(entropy, branch, counts)
            policy_loss = (weights * surrogate_by_branch).sum()
            value_loss = (weights * value_by_branch).sum()
            entropy_loss = (weights * entropy_by_branch).sum()
            alignment = (self._raw_actor.visual_latent - obs[STATE_LATENT_TARGET]).square().mean()
            loss = policy_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_loss
            if alignment_weight:
                loss = loss + alignment_weight * alignment

            if self.oracle_weight:
                labels = obs["oracle"]
                oracle = gaze_loss(
                    self.actor.output_mean[..., -2:].float(),
                    self.actor.output_std[..., -2:].float(),
                    labels,
                    self.oracle_std,
                )
                loss = loss + self.oracle_weight * oracle
                metrics[9] += oracle.detach()
                metrics[10] += (labels[:, 2] > 0.5).float().mean()

            self.optimizer.zero_grad()
            loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            metrics[:9] += torch.stack(
                (
                    value_loss.detach(),
                    policy_loss.detach(),
                    entropy_loss.detach(),
                    alignment.detach(),
                    kl_means[0],
                    kl_means[1],
                    surrogate_by_branch[0].detach(),
                    surrogate_by_branch[1].detach(),
                    (ratio.detach() - 1).abs().gt(self.clip_param).float().mean(),
                )
            )

        metrics /= self.num_learning_epochs * self.num_mini_batches
        counts = self._episode_counts.clone()
        if self.is_multi_gpu:
            torch.distributed.all_reduce(metrics)
            metrics /= self.gpu_world_size
            torch.distributed.all_reduce(counts)
        names = [
            "value",
            "surrogate",
            "entropy",
            "latent_alignment",
            "visual_kl",
            "state_kl",
            "visual_surrogate",
            "state_surrogate",
            "clip_fraction",
        ]
        if self.oracle_weight:
            names.extend(("oracle", "oracle_valid"))
        result = dict(zip(names, metrics.tolist(), strict=True))
        for branch, name in enumerate(("visual", "state")):
            result[f"{name}_episodes"] = counts[branch, 0].item()
            if counts[branch, 0] > 0:
                result[f"{name}_success_rate"] = (counts[branch, 1] / counts[branch, 0]).item()
        result["state_rollout_fraction"] = (counts[1, 2] / counts[:, 2].sum().clamp_min(1)).item()
        if not self._reset_policy_routing:
            result["state_rollout_probability"] = self.state_rollout_prob
        result["alignment_weight"] = alignment_weight
        result["state_loss_weight"] = state_weight
        commit_normalization((self.actor, self.critic), self.is_multi_gpu)
        self.storage.clear()
        self._episode_counts.zero_()
        self.schedule_updates += 1
        return result

    def save(self) -> dict:
        """Save schedule progress along with model and optimizer state."""
        saved = super().save()
        saved["shared_decoder_schedule_updates"] = self.schedule_updates
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None = None, strict: bool = True) -> bool:
        """Restore schedule progress when resuming training iterations."""
        resume = super().load(loaded_dict, load_cfg, strict)
        if resume:
            self.schedule_updates = int(loaded_dict["shared_decoder_schedule_updates"])
        return resume

    def compile(self, mode: str | None = None) -> None:
        """Keep cached modality embeddings eager in this initial implementation."""
        if mode is not None:
            raise ValueError("SharedDecoderPPO does not yet support torch_compile_mode.")

    @staticmethod
    def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> SharedDecoderPPO:
        """Add route and latent-target fields to the standard PPO rollout storage."""
        auxiliary_groups = {"oracle", "reset_policy_branch"}
        if any(auxiliary_groups.intersection(groups) for groups in cfg["obs_groups"].values()):
            raise ValueError("Oracle labels and reset policy routing must remain excluded from model inputs.")
        if cfg["algorithm"].get("oracle_weight", 0) and "oracle" not in obs:
            raise ValueError("Oracle supervision requires the training-only oracle observation group.")
        obs = obs.copy()
        obs[POLICY_BRANCH] = torch.zeros(env.num_envs, 1, dtype=torch.bool, device=device)
        obs[STATE_LATENT_TARGET] = torch.zeros(env.num_envs, cfg["actor"]["latent_dim"], device=device)
        return PPO.construct_algorithm(obs, env, cfg, device)

    def _sample_state_episodes(self, obs: TensorDict) -> torch.Tensor:
        if self._reset_policy_routing:
            return obs["reset_policy_branch"].view(-1).bool().clone()
        return torch.rand(obs.batch_size[0], device=self.device) < self.state_rollout_prob

    def _with_branch(self, obs: TensorDict) -> TensorDict:
        routed = obs.copy()
        routed[POLICY_BRANCH] = self._state_episode_mask.unsqueeze(-1)
        return routed

    def _branch_statistics(self, values: torch.Tensor, branch: torch.Tensor) -> torch.Tensor:
        values = values.detach().reshape(-1)
        branch = branch.reshape(-1).bool()
        stats = torch.stack(
            [
                torch.stack(
                    (
                        (values * (branch == state)).sum(),
                        (values.square() * (branch == state)).sum(),
                        (branch == state).sum(),
                    )
                )
                for state in (False, True)
            ]
        )
        if self.is_multi_gpu:
            torch.distributed.all_reduce(stats)
        return stats

    def _normalize_advantages(self, advantages: torch.Tensor, branch: torch.Tensor) -> torch.Tensor:
        stats = self._branch_statistics(advantages, branch)
        count = stats[:, 2].clamp_min(1)
        mean = stats[:, 0] / count
        variance = ((stats[:, 1] - stats[:, 0].square() / count) / (count - 1).clamp_min(1)).clamp_min(0)
        indices = branch.long()
        return (advantages - mean[indices]) / (variance[indices].sqrt() + 1e-8)

    def _branch_losses(self, values: torch.Tensor, branch: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        values = values.reshape(-1)
        branch = branch.reshape(-1).bool()
        return torch.stack([(values * (branch == state)).sum() for state in (False, True)]) * (
            self.gpu_world_size / counts.clamp_min(1)
        )

    def _adapt_learning_rate(self, max_kl: torch.Tensor) -> None:
        if self.schedule != "adaptive" or self.desired_kl is None:
            return
        if max_kl > 2 * self.desired_kl:
            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
        elif 0 < max_kl < self.desired_kl / 2:
            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
        for group in self.optimizer.param_groups:
            group["lr"] = self.learning_rate
