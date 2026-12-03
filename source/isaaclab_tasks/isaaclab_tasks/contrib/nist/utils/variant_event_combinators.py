# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reset-state collection for homogeneous assembly variants."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from tqdm import tqdm

from isaaclab.managers import EventTermCfg, ManagerTermBase
from isaaclab.utils import instantiate

from isaaclab_tasks.utils.success_monitor import SuccessMonitorCfg

from ..mdp.variant_events import apply_variant_asset_properties
from . import reset_state
from .sampling import Sampler, SamplerCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class variant_reset_accumulator(ManagerTermBase):
    """Accumulate validated reset states into a shared state table and sample from it.

    During the pre-collection phase, reset states are generated and validated
    against acceptance conditions until the table is full. When
    ``state_cell_target_attempts`` is positive, every reset-label and object cell
    gets the same target derived from bank capacity. Spend at most that many
    prioritized proposals per cell collecting distinct states, then fill any
    remaining slots from other valid candidates, favoring sparse cells.
    After pre-collection, every call samples from the finalized table.

    All envs share a single table of validated states stored in
    env-origin-relative coordinates, so any env can be reset to any stored state.
    ``success_metric_name`` selects the single-controller heatmap and its ``_Mean`` scalar.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.acceptance_conditions = cfg.params["acceptance_conditions"]

        reset_assets = list(cfg.params["reset_assets"])
        self._requested_reset_assets = reset_assets
        self.reset_assets = sorted((set(env.scene._articulations) | set(env.scene._rigid_objects)) & set(reset_assets))
        state_dim = sum(
            13 + 2 * asset.num_joints for name, asset in env.scene._articulations.items() if name in self.reset_assets
        ) + sum(
            13 + int(asset.num_mesh_variants > 1)
            for name, asset in env.scene._rigid_objects.items()
            if name in self.reset_assets
        )
        self._state_target_size = int(cfg.params["state_table_size"])
        self._tag_term_name: str = cfg.params.get("state_tag_term", "reset_strategies")
        self._variant_context_name: str = cfg.params.get("variant_context", "assembly_variants")

        self.sampled_slots = torch.full((env.num_envs,), -1, device=env.device, dtype=torch.long)
        self.sampled_cells = torch.full_like(self.sampled_slots, -1)
        self.precollecting_phase = True
        self._sampling_cfg: SamplerCfg = cfg.params["sampling"]

        self.state_tag_names: list[str] = []
        self.variant_names: tuple[str, ...] = ()
        self.state_data = torch.zeros((self._state_target_size, state_dim), device=env.device)
        self.state_cell_indices = torch.full((self._state_target_size,), -1, device=env.device, dtype=torch.long)
        self._num_cells = 1
        self._num_variants = 1
        self._variant_ids = torch.zeros(env.num_envs, dtype=torch.int32, device=env.device)
        self.cell_probabilities = torch.full((1, 1), torch.nan, device=env.device)
        self.success_metric_names = (cfg.params.get("success_metric_name", "Metrics/ResetSuccessRate"),)

        self._success_monitor_cfg: SuccessMonitorCfg = cfg.params["success_monitor_cfg"]
        self.monitor_success_rate: torch.Tensor | None = None
        self.success_monitor = None
        self._sampler: Sampler | None = None
        self.num_modes = 1
        self.sampled_modes = torch.zeros_like(self.sampled_slots)
        self.prediction_std_weight = 0.0
        self.state_probability: float | None = None
        self.policy_std: torch.Tensor | None = None

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor,
        reset_assets: list[str],
        acceptance_conditions: dict,
        state_table_size: int,
        success_monitor_cfg: SuccessMonitorCfg,
        sampling: SamplerCfg,
        reset_term: EventTermCfg | None = None,
        state_tag_term: str = "reset_strategies",
        variant_context: str = "assembly_variants",
        report: bool = False,
        monitor_exclude_terms: list[str] | tuple[str, ...] = (),
        success_metric_name: str = "Metrics/ResetSuccessRate",
        state_cell_target_attempts: int = 0,
    ):
        if env_ids is None or isinstance(env_ids, slice):
            env_ids = torch.arange(env.num_envs, device=env.device)[env_ids if env_ids is not None else slice(None)]
        if reset_assets and list(reset_assets) != self._requested_reset_assets:
            raise ValueError(
                "variant_reset_accumulator reset_assets changed after initialization. "
                f"Expected {self._requested_reset_assets}, got {list(reset_assets)}."
            )
        if self.precollecting_phase:
            if reset_term is None:
                raise RuntimeError("variant_reset_accumulator requires reset_term during precollection.")
            self._precollect(env, reset_term)

        if self.success_monitor is None:
            n_slots = self.state_data.shape[0]
            monitor_cfg = self._success_monitor_cfg
            self.success_monitor = instantiate(monitor_cfg, 1, n_slots, env.device)
            self.monitor_success_rate = self.success_monitor.success_rate

        progress = env.termination_manager.get_term_cfg("progress_context").func
        monitor_ids = env_ids
        if env_ids.numel() > 0 and monitor_exclude_terms:
            exclude_mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
            for term_name in monitor_exclude_terms:
                if term_name in env.termination_manager._term_names:
                    term_idx = env.termination_manager._term_name_to_term_idx[term_name]
                    exclude_mask |= env.termination_manager._last_episode_dones[:, term_idx]
            monitor_ids = env_ids[~exclude_mask[env_ids]]
        if monitor_ids.numel() > 0:
            monitor_ids = monitor_ids[self.sampled_slots[monitor_ids] >= 0]
        if monitor_ids.numel() > 0:
            slots = self.sampled_modes[monitor_ids] * len(self.state_data) + self.sampled_slots[monitor_ids]
            self.success_monitor.success_update(slots, progress.is_success[monitor_ids])

        log: dict[str, float | torch.Tensor] = {}
        if report:
            log["Metrics/success_rate"] = self.success_monitor.get_mean_success_rate()

        if env_ids.numel() > 0:
            if self._sampler is None:
                self._sampler = instantiate(self._sampling_cfg, self.monitor_success_rate)

            probs, samples = self._sample_marginally_balanced(len(env_ids))
            slot_idx = samples % len(self.state_data)
            self.sampled_modes[env_ids] = samples // len(self.state_data)
            self.sampled_slots[env_ids] = slot_idx
            self.sampled_cells[env_ids] = self.state_cell_indices[slot_idx]
            reset_state.set_reset_state(env, self.state_data[slot_idx], env_ids, self.reset_assets, is_relative=True)
            env.extras["diagnostics"] = {
                "factory_reset_slot": self.sampled_slots,
                "factory_reset_cell": self.sampled_cells,
                "factory_reset_labels": tuple(self.state_tag_names),
                "factory_asset_variants": self.variant_names,
            }

        if report:
            env.extras["heatmap"] = {
                "Metrics/ResetProbs": {
                    "values": self.cell_probabilities,
                    "x_labels": self.variant_names,
                    "y_labels": tuple(self.state_tag_names),
                    "color_label": "Reset probability",
                    "value_format": ".2%",
                    "vmax": 1.0 / max(self.cell_probabilities.shape),
                },
            }
            successes = self.success_monitor.success_buf.sum(dim=1).view(self.num_modes, -1)
            episodes = self.success_monitor.success_size.to(successes.dtype).view_as(successes)
            cells = self.state_cell_indices.expand(self.num_modes, -1)
            cell_successes = successes.new_zeros((self.num_modes, self._num_cells)).scatter_add_(1, cells, successes)
            cell_episodes = episodes.new_zeros((self.num_modes, self._num_cells)).scatter_add_(1, cells, episodes)
            rates = cell_successes / cell_episodes.clamp_min(1)
            rates[cell_episodes == 0] = torch.nan
            rates = rates.view(self.num_modes, *self.cell_probabilities.shape)
            # Give each measured bank state equal weight, independent of how often SGS sampled it.
            means = (successes / episodes.clamp_min(1)).sum(-1) / (episodes > 0).sum(-1).clamp_min(1)
            for name, values, mean in zip(self.success_metric_names, rates, means, strict=True):
                env.extras["heatmap"][name] = {
                    "values": values,
                    "x_labels": self.variant_names,
                    "y_labels": tuple(self.state_tag_names),
                    "color_label": "Success rate",
                    "vmax": 1.0,
                }
                log[f"{name}_Mean"] = mean
            if self.policy_std is not None:
                # Latest reset measurements, with each measured bank slot weighted equally.
                observed = self.policy_std.isfinite().all(-1)
                counts = self.state_data.new_zeros((self.num_modes, self._num_cells))
                counts.scatter_add_(1, cells, observed.float())
                for suffix, std in (
                    ("ArmStd", self.policy_std[..., :7].mean(-1)),
                    ("GripperStd", self.policy_std[..., 7]),
                ):
                    sums = torch.zeros_like(counts).scatter_add_(1, cells, std.nan_to_num())
                    values = (sums / counts).view(self.num_modes, *self.cell_probabilities.shape)
                    means = std.nan_to_num().sum(-1) / observed.sum(-1).clamp_min(1)
                    for mode, success_name in enumerate(self.success_metric_names):
                        branch = "Visual" if "Visual_" in success_name else "State"
                        name = f"Policy/{branch}_ResetBank{suffix}"
                        env.extras["heatmap"][name] = {
                            "values": values[mode],
                            "x_labels": self.variant_names,
                            "y_labels": tuple(self.state_tag_names),
                            "color_label": "Std at episode start (policy-action units)",
                            "value_format": ".3f",
                            "vmax": std[mode].nan_to_num().max().clamp_min(1e-3),
                        }
                        log[f"{name}_Mean"] = torch.where(observed[mode].any(), means[mode], torch.nan)
                for mode, success_name in enumerate(self.success_metric_names):
                    branch = "Visual" if "Visual_" in success_name else "State"
                    log[f"Policy/{branch}_ResetBankStd_Coverage"] = observed[mode].float().mean()
            env.extras.setdefault("log", {}).update(log)

    def _precollect(self, env: ManagerBasedRLEnv, reset_term: EventTermCfg) -> None:
        variants = env.event_manager.get_term_cfg(self._variant_context_name).func
        tag_choice = reset_term.func.terms[self._tag_term_name].func
        self.state_tag_names = list(tag_choice.term_partitions)
        self.variant_names = tuple(variants.variant_names)
        self._variant_ids = variants.variant_ids
        self._num_variants = len(self.variant_names)
        self._num_cells = len(self.state_tag_names) * self._num_variants
        if self._state_target_size < self._num_cells:
            raise ValueError("state_table_size must cover every reset-label and assembly-variant cell.")
        self.cell_probabilities = torch.full(
            (len(self.state_tag_names), self._num_variants), torch.nan, device=env.device
        )

        capacity = self.state_data.shape[0]
        target_attempts = self.cfg.params.get("state_cell_target_attempts", 0)
        balance_slots = target_attempts > 0
        cell_target = capacity // self._num_cells if balance_slots else 1
        attempts_left = torch.full((self._num_cells,), target_attempts, device=env.device, dtype=torch.long)
        all_env_ids = torch.arange(env.num_envs, device=env.device)
        all_tag_indices = tag_choice.term_samples
        state_size = 0
        stalled = 0
        pbar = tqdm(total=capacity, desc="reset_accumulator")
        while state_size < capacity:
            counts = torch.bincount(self.state_cell_indices[:state_size], minlength=self._num_cells)
            missing_cells = (counts == 0).nonzero().flatten()
            priority_cells = ((counts < cell_target) & (attempts_left > 0)).nonzero().flatten()
            targeting = missing_cells.numel() == 0 and priority_cells.numel() > 0
            env_ids = all_env_ids
            if missing_cells.numel() or targeting:
                active_cells = priority_cells if targeting else missing_cells
                shuffled = active_cells[torch.randperm(len(active_cells), device=env.device)]
                planned_cells = shuffled[all_env_ids % len(shuffled)]
                if targeting:
                    # Distribute attempts over deficits and stop each cell at its budget.
                    env_ids = all_env_ids[all_env_ids // len(shuffled) < attempts_left[planned_cells]]
                    attempts_left -= torch.bincount(planned_cells[env_ids], minlength=self._num_cells)
            else:
                cell_weights = counts.float().add_(1.0).reciprocal_()
                planned_cells = torch.multinomial(cell_weights, env.num_envs, replacement=True)
            tag_choice.prepare(torch.div(planned_cells, self._num_variants, rounding_mode="floor"))
            variants.prepare(planned_cells % self._num_variants)

            reset_term.func(env, env_ids, **reset_term.params)
            reported = getattr(reset_term.func, "is_valid", None)
            valid_env_ids = env_ids if reported is None else env_ids[reported[env_ids]]
            for condition in self.acceptance_conditions.values():
                if valid_env_ids.numel() == 0:
                    break
                condition_func = condition if callable(condition) else condition.func
                valid_env_ids = valid_env_ids[condition_func(env, valid_env_ids)]
            states = reset_state.get_reset_state(env, valid_env_ids, self.reset_assets, is_relative=True)
            finite = states.isfinite().all(dim=1)
            valid_env_ids, states = valid_env_ids[finite], states[finite]
            tags = all_tag_indices[valid_env_ids].long()
            variant_ids = self._variant_ids[valid_env_ids].long()
            cells = tags * self._num_variants + variant_ids
            if balance_slots and cells.numel():
                # Keep the first exact state per cell across saved and proposed rows.
                values = torch.cat((self.state_data[:state_size], states))
                labels = torch.cat((self.state_cell_indices[:state_size], cells)).to(values.dtype)
                rows = torch.cat((labels[:, None], values), dim=1)
                unique, inverse = torch.unique(rows, dim=0, return_inverse=True)
                indices = torch.arange(len(rows), device=env.device)
                first = torch.full((len(unique),), len(rows), device=env.device, dtype=torch.long)
                first.scatter_reduce_(0, inverse, indices, reduce="amin")
                keep = first[inverse[state_size:]] == indices[state_size:]
                states, cells = states[keep], cells[keep]
            prioritize_leftovers = balance_slots and len(cells) > capacity - state_size
            if missing_cells.numel() or targeting or prioritize_leftovers:
                order = torch.argsort(cells, stable=True)
                sorted_cells = cells[order]
                within_cell = torch.arange(len(cells), device=env.device) - torch.searchsorted(
                    sorted_cells, sorted_cells
                )
                occupancy = counts[sorted_cells] + within_cell
                if missing_cells.numel() or targeting:
                    order = order[occupancy < (cell_target if targeting else 1)]
                else:
                    order = order[torch.argsort(occupancy, stable=True)]
                states, cells = states[order], cells[order]

            if cells.numel() == 0:
                if targeting:
                    continue
                stalled += 1
                if stalled >= max(10, 2000 // env.num_envs):
                    missing = [
                        (self.state_tag_names[i // self._num_variants], self.variant_names[i % self._num_variants])
                        for i in missing_cells.tolist()
                    ]
                    pbar.close()
                    raise RuntimeError(f"Reset-state collection stalled; unfilled cells: {missing}")
                continue
            stalled = 0

            count = min(len(cells), capacity - state_size)
            selected_cells = cells[:count]
            states = states[:count]
            end = state_size + count
            self.state_data[state_size:end] = states
            self.state_cell_indices[state_size:end] = selected_cells
            pbar.update(end - state_size)
            state_size = end
        pbar.close()

        order = torch.argsort(self.state_cell_indices)
        self.state_data = self.state_data[order].contiguous()
        self.state_cell_indices = self.state_cell_indices[order].contiguous()
        counts = torch.bincount(self.state_cell_indices, minlength=self._num_cells)
        if (counts == 0).any():
            raise RuntimeError("Reset-state collection did not populate every reset-label and assembly-variant cell.")
        populated_counts = counts[counts > 0]
        print(
            f"[reset_accumulator] joint cells: {int((counts > 0).sum())}/{self._num_cells}, "
            f"states per populated cell: {int(populated_counts.min())}-{int(populated_counts.max())}"
        )
        if balance_slots:
            print(f"[reset_accumulator] distinct states target: {cell_target} per cell")
            for tag, per_variant in zip(
                self.state_tag_names, counts.view(-1, self._num_variants).tolist(), strict=True
            ):
                shortfall = [
                    f"{name} {count}/{cell_target}"
                    for name, count in zip(self.variant_names, per_variant, strict=True)
                    if count < cell_target
                ]
                if shortfall:
                    print(f"[reset_accumulator] {tag} target shortfalls: {', '.join(shortfall)}")
        del self.cfg.params["reset_term"]
        self.precollecting_phase = False

    def enable_prediction_sampling(
        self, metric_names: tuple[str, ...], weight: float, history_length: int = 20
    ) -> None:
        """Track outcomes and fixed-reset predictions separately for each controller."""
        num_modes = len(metric_names)
        if self.precollecting_phase or num_modes not in (1, 2) or not 0 < weight <= 1 or history_length < 2:
            raise ValueError("Prediction sampling needs a collected bank, 1-2 modes, and valid history/weight.")
        self.num_modes = num_modes
        self.success_metric_names = metric_names
        self.prediction_std_weight = weight
        count = num_modes * len(self.state_data)
        self.success_monitor = instantiate(self._success_monitor_cfg, num_modes, len(self.state_data), self._env.device)
        self.monitor_success_rate = self.success_monitor.success_rate
        self._sampler = instantiate(self._sampling_cfg, self.monitor_success_rate)
        self.prediction_history = self.state_data.new_zeros((count, history_length))
        self.prediction_count = torch.zeros(count, device=self.state_data.device, dtype=torch.long)
        self.prediction_cursor = torch.zeros_like(self.prediction_count)
        self.prediction_std = self.state_data.new_zeros(count)

    def record_predictions(self, slots: torch.Tensor, predictions: torch.Tensor) -> None:
        """Append one prediction per mode and fixed reset; never mix controller histories."""
        rows = (torch.arange(self.num_modes, device=slots.device)[:, None] * len(self.state_data) + slots).flatten()
        values = predictions.T.flatten().clamp(0, 1)
        self.prediction_history[rows, self.prediction_cursor[rows]] = values
        self.prediction_cursor[rows] = (self.prediction_cursor[rows] + 1) % self.prediction_history.shape[1]
        self.prediction_count[rows] = (self.prediction_count[rows] + 1).clamp_max(self.prediction_history.shape[1])
        history = self.prediction_history[rows]
        count = self.prediction_count[rows]
        mean = history.sum(-1) / count
        variance = history.square().sum(-1) / count - mean.square()
        self.prediction_std[rows] = variance.clamp_min(0).sqrt()

    def record_policy_std(self, slots: torch.Tensor, modes: torch.Tensor, std: torch.Tensor) -> None:
        """Record latest reset-action std per bank slot and controller, averaging duplicate starts.

        Values are in normalized policy-action units, before the controller's action scaling.
        Only episode-start observations belong here. Unvisited slots remain NaN, and the
        existing heatmaps report this rank's bank, just like the success measurements.
        """
        if slots.numel() == 0:
            return
        if self.policy_std is None:
            self.policy_std = std.new_full((self.num_modes, len(self.state_data), std.shape[-1]), torch.nan)
        rows, inverse, counts = (modes * len(self.state_data) + slots).unique(return_inverse=True, return_counts=True)
        sums = std.new_zeros((len(rows), std.shape[-1])).index_add_(0, inverse, std)
        self.policy_std.view(-1, std.shape[-1])[rows] = sums / counts[:, None]

    def _sample_marginally_balanced(self, num_samples: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Balance label and asset marginals without flattening their joint curriculum."""
        probabilities = self._sampler.probabilities()
        if self.prediction_std_weight:
            variation = self.prediction_std + self._sampling_cfg.eps
            probabilities = probabilities * (1 - self.prediction_std_weight)
            probabilities = probabilities + self.prediction_std_weight * variation / variation.sum()
        # Scheduled routing fixes each mode's mass. SGS instead balances the shared label/asset marginals,
        # leaving the joint mode/reset distribution adaptive.
        scheduled = self.state_probability is not None
        groups = self.num_modes if scheduled else 1
        cells = self.state_cell_indices.repeat(self.num_modes)
        if scheduled:
            modes = torch.arange(self.num_modes, device=cells.device).repeat_interleave(len(self.state_data))
            cells = cells + modes * self._num_cells
        raw_cell_probabilities = probabilities.new_zeros(groups * self._num_cells)
        raw_cell_probabilities.scatter_add_(0, cells, probabilities)
        cell_probabilities = raw_cell_probabilities.view(groups, *self.cell_probabilities.shape).clone()
        tiny = torch.finfo(cell_probabilities.dtype).tiny
        for _ in range(4):
            cell_probabilities.div_(
                cell_probabilities.sum(dim=-1, keepdim=True).clamp_min(tiny) * cell_probabilities.shape[-2]
            )
            cell_probabilities.div_(
                cell_probabilities.sum(dim=-2, keepdim=True).clamp_min(tiny) * cell_probabilities.shape[-1]
            )
        cell_probabilities.div_(cell_probabilities.sum(dim=(-1, -2), keepdim=True).clamp_min(tiny))
        if scheduled:
            mode_weights = probabilities.new_tensor([1 - self.state_probability, self.state_probability])
            cell_probabilities *= mode_weights[:, None, None]

        self.cell_probabilities.copy_(cell_probabilities.sum(0))
        cell_scale = cell_probabilities.flatten().div_(raw_cell_probabilities.clamp_min(tiny))
        probabilities.mul_(cell_scale[cells])
        probabilities.div_(probabilities.sum())
        return probabilities, self._sampler.sample(probabilities, num_samples)

    def apply_sampled_slots(self, env_ids: torch.Tensor) -> None:
        """Restore the assigned table slots for the requested environments."""
        reset_state.set_reset_state(
            self._env, self.state_data[self.sampled_slots[env_ids]], env_ids, self.reset_assets, is_relative=True
        )
        apply_variant_asset_properties(self._env, env_ids)


class PreparedTermChoice(ManagerTermBase):
    """Dispatch one prepared reset partition per environment."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.term_partitions: dict[str, EventTermCfg] = cfg.params["terms"]  # type: ignore
        if not self.term_partitions:
            raise ValueError("PreparedTermChoice requires at least one reset partition.")
        self.term_samples = torch.zeros((env.num_envs,), dtype=torch.long, device=env.device)
        self.is_valid = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        """Whether the strategy each env drew reported success, per env, for the last call."""
        self._next_samples = torch.zeros_like(self.term_samples)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor,
        terms: dict[str, ManagerTermBase],
    ) -> None:
        self.term_samples[env_ids] = self._next_samples[env_ids]

        self.is_valid[env_ids] = True
        for i, (_, term_cfg) in enumerate(self.term_partitions.items()):
            term_ids = env_ids[self.term_samples[env_ids] == i]
            if term_ids.numel() > 0:
                term_cfg.func(env, term_ids, **term_cfg.params)
                reported = getattr(term_cfg.func, "is_valid", None)
                if reported is not None:
                    self.is_valid[term_ids] = reported[term_ids]

    def prepare(self, samples: torch.Tensor) -> None:
        """Set the partition indices used by the next call."""
        self._next_samples.copy_(samples)
