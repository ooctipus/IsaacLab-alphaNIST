# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Finite-horizon success prediction and reset-bank curriculum for NIST PPO."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from rsl_rl.algorithms import PPO
from rsl_rl.modules import commit_normalization, distributed_mean_var
from tensordict import TensorDict

from .models import POLICY_BRANCH, SuccessCritic

SUCCESS_TARGET = "success_target"
TIME_REMAINING = "success_time_remaining"


class SuccessPPO(PPO):
    """Train a binary terminal-success critic alongside the shaped-return critic.

    Success returns use gamma=lambda=1, with zero bootstrap at every episode end, including timeout.
    Only a rollout cut inside an ongoing episode bootstraps from the success head. The reset sampler
    owns outcome and prediction histories; this learner owns training and fixed critic inputs.
    """

    def __init__(self, *args, prediction_std_weight: float = 0.0, prediction_history_length: int = 20, **kwargs):
        if not 0 <= prediction_std_weight <= 1 or prediction_history_length < 2:
            raise ValueError("Prediction mixture weight must be in [0, 1], with at least two historical predictions.")
        super().__init__(*args, **kwargs)
        self.prediction_std_weight = prediction_std_weight
        self.prediction_history_length = prediction_history_length
        self.reset_sampler = None
        if prediction_std_weight:
            if not isinstance(self.critic, SuccessCritic) or not self.critic.predict_success:
                raise ValueError("Prediction sampling requires a critic with a success head.")
            if self.gamma != 1.0 or self.actor.is_recurrent or self.critic.is_recurrent or self.rnd or self.symmetry:
                raise ValueError("Success sampling requires gamma=1 and feed-forward PPO without RND/symmetry.")
            self.success_rewards = torch.zeros_like(self.storage.rewards)

    @staticmethod
    def construct_algorithm(obs, env, cfg: dict, device: str):
        enabled = cfg["algorithm"].get("prediction_std_weight", 0) > 0
        if enabled:
            if not env.unwrapped.cfg.is_finite_horizon or cfg["init_at_random_ep_len"]:
                raise ValueError("Success sampling requires finite episodes starting at time zero.")
            obs = obs.copy()
            obs[TIME_REMAINING] = torch.ones(env.num_envs, 1, device=device)
            obs[SUCCESS_TARGET] = torch.zeros(env.num_envs, 1, device=device)
            cfg["obs_groups"]["critic"] = [*cfg["obs_groups"]["critic"], TIME_REMAINING]
        algorithm = PPO.construct_algorithm(obs, env, cfg, device)
        if enabled:
            algorithm.env = env.unwrapped
            sampler = algorithm.env.event_manager.get_term_cfg("reset_strategies").func
            sampler.enable_prediction_sampling(
                algorithm.critic.num_success_heads, algorithm.prediction_std_weight, algorithm.prediction_history_length
            )
            algorithm.reset_sampler = sampler
            count = len(sampler.state_data)
            algorithm.reset_observations = TensorDict(
                {group: obs[group].new_zeros((count, *obs[group].shape[1:])) for group in cfg["obs_groups"]["critic"]},
                batch_size=[count],
                device=device,
            )
            algorithm.reset_observed = torch.zeros(count, dtype=torch.bool, device=device)
        return algorithm

    def _with_success_time(self, obs: TensorDict) -> TensorDict:
        if not self.prediction_std_weight:
            return obs
        obs = obs.copy()
        obs[TIME_REMAINING] = (1 - self.env.episode_length_buf.float() / self.env.max_episode_length).unsqueeze(-1)
        obs[SUCCESS_TARGET] = torch.zeros_like(obs[TIME_REMAINING])
        return obs

    def act(self, obs: TensorDict) -> torch.Tensor:
        obs = self._with_success_time(obs)
        if self.prediction_std_weight:
            # Cache the first genuine reset observation for each slot. Reuse it forever: no camera render,
            # physics replay, evolving trajectory observation, or changing observation history in the STD score.
            ids = (self.env.episode_length_buf == 0).nonzero().flatten()
            slots = self.reset_sampler.sampled_slots[ids]
            order = slots.argsort(stable=True)
            ids, slots = ids[order], slots[order]
            first = torch.ones_like(slots, dtype=torch.bool)
            first[1:] = slots[1:] != slots[:-1]
            first &= ~self.reset_observed[slots]
            ids, slots = ids[first], slots[first]
            for group in self.reset_observations.keys():
                self.reset_observations[group][slots] = obs[group][ids]
            self.reset_observed[slots] = True
        return super().act(obs)

    def process_env_step(self, obs, rewards, dones, extras):
        if self.prediction_std_weight:
            if "time_outs" in extras:
                raise ValueError("Finite episodes must not request timeout bootstrapping.")
            self.success_rewards[self.storage.step, :, 0] = extras["successes"].float() * dones.float()
        super().process_env_step(self._with_success_time(obs), rewards, dones, extras)

    def compute_returns(self, obs):
        obs = self._with_success_time(obs)
        super().compute_returns(obs)
        if self.prediction_std_weight:
            target = self._raw_critic.success_probabilities(obs).detach()
            if POLICY_BRANCH in obs.keys():
                target = target.gather(-1, obs[POLICY_BRANCH].long())
            for step in reversed(range(self.storage.num_transitions_per_env)):
                target = torch.where(self.storage.dones[step].bool(), self.success_rewards[step], target)
                self.storage.observations[SUCCESS_TARGET][step] = target

    @torch.no_grad()
    def refresh_reset_predictions(self) -> dict[str, float]:
        if not self.prediction_std_weight:
            return {}
        slots = self.reset_observed.nonzero().flatten()
        for batch_slots in slots.split(2048):
            predictions = self._raw_critic.success_probabilities(self.reset_observations[batch_slots])
            self.reset_sampler.record_predictions(batch_slots, predictions)
        statistics = torch.stack((self.reset_observed.float().mean(), self.reset_sampler.prediction_std.mean()))
        if self.is_multi_gpu:
            torch.distributed.all_reduce(statistics)
            statistics /= self.gpu_world_size
        return dict(zip(("reset_prediction_coverage", "reset_prediction_std"), statistics.tolist(), strict=True))

    def update(self) -> dict[str, float]:
        """Pinned feed-forward PPO objective plus binary success cross-entropy."""
        losses = torch.zeros(4, device=self.device, dtype=torch.float64)
        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for batch in generator:
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    mean, var = distributed_mean_var(batch.advantages, self.is_multi_gpu, unbiased=True)
                    batch.advantages = (batch.advantages - mean) / (var.sqrt() + 1e-8)
            self.actor(batch.observations, stochastic_output=True)
            log_prob = self.actor.get_output_log_prob(batch.actions)
            values = self.critic(batch.observations)
            entropy = self.actor.output_entropy.mean()
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.no_grad():
                    kl = self.actor.get_kl_divergence(
                        batch.old_distribution_params, self.actor.output_distribution_params
                    ).mean()
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl)
                        kl /= self.gpu_world_size
                    if kl > self.desired_kl * 2:
                        self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                    elif 0 < kl < self.desired_kl / 2:
                        self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                    for group in self.optimizer.param_groups:
                        group["lr"] = self.learning_rate
            ratio = (log_prob - batch.old_actions_log_prob.squeeze(-1)).exp()
            advantage = batch.advantages.squeeze(-1)
            surrogate = torch.maximum(
                -advantage * ratio, -advantage * ratio.clamp(1 - self.clip_param, 1 + self.clip_param)
            ).mean()
            value_error = (values - batch.returns).square()
            if self.use_clipped_value_loss:
                clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                value_error = torch.maximum(value_error, (clipped - batch.returns).square())
            value = value_error.mean()
            success = F.binary_cross_entropy_with_logits(
                self._raw_critic.success_logits, batch.observations[SUCCESS_TARGET]
            )
            loss = surrogate + self.value_loss_coef * value - self.entropy_coef * entropy + success
            self.optimizer.zero_grad()
            loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            losses += torch.stack((value.detach(), surrogate.detach(), entropy.detach(), success.detach()))
        losses /= self.num_learning_epochs * self.num_mini_batches
        if self.is_multi_gpu:
            torch.distributed.all_reduce(losses)
            losses /= self.gpu_world_size
        result = dict(zip(("value", "surrogate", "entropy", "success_prediction"), losses.tolist(), strict=True))
        commit_normalization((self.actor, self.critic), self.is_multi_gpu)
        self.storage.clear()
        result.update(self.refresh_reset_predictions())
        return result
