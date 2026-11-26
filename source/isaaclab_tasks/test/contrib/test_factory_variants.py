# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the homogeneous Factory assembly catalog."""

from __future__ import annotations

import inspect
import re
from dataclasses import MISSING, replace
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
import warp as wp
from rsl_rl.modules import commit_normalization
from tensordict import TensorDict

import isaaclab.utils.math as math_utils
from isaaclab.managers import EventTermCfg, ManagerTermBase, ObservationTermCfg, SceneEntityCfg

import isaaclab_tasks  # noqa: F401
import isaaclab_tasks.contrib.nist.assembly_variants as factory_variants
import isaaclab_tasks.contrib.nist.mdp.observations as factory_observations
import isaaclab_tasks.contrib.nist.mdp.variant_events as factory_events
import isaaclab_tasks.contrib.nist.utils.collision_analyzer as factory_collision_analyzer
import isaaclab_tasks.contrib.nist.utils.rigid_object_hasher as factory_rigid_object_hasher
from isaaclab_tasks.contrib.nist.assembly_profile import AssemblyProfile
from isaaclab_tasks.contrib.nist.assembly_variants import ASSEMBLY_VARIANT_NAMES, ASSEMBLY_VARIANTS
from isaaclab_tasks.contrib.nist.config.agents.models import (
    MLPEncoder,
    SimBaBlock,
    SimBaModel,
    SimBaModelCfg,
    SimBaNetwork,
)
from isaaclab_tasks.contrib.nist.config.agents.rsl_rl_ppo_cfg import FactoryVariantPPORunnerCfg
from isaaclab_tasks.contrib.nist.factory_env_cfg import FactoryBaseEnvCfg as StaticFactoryEnvCfg
from isaaclab_tasks.contrib.nist.factory_presets import FactoryAssemblyProfileCfg
from isaaclab_tasks.contrib.nist.factory_variant_env_cfg import (
    FactoryVariantEnvCfg,
    FactoryVariantObservationsCfg,
)
from isaaclab_tasks.contrib.nist.factory_variant_scene_cfg import FactoryVariantSceneCfg, _paired_clone_strategy
from isaaclab_tasks.contrib.nist.mdp.assembly_variants import AssemblyVariantContext
from isaaclab_tasks.contrib.nist.mdp.observations import (
    _scene_point_cloud_in_root_frame,
    asset_link_velocity_in_root_asset_frame,
    scene_point_cloud_b,
    target_asset_pose_in_root_asset_frame,
)
from isaaclab_tasks.contrib.nist.utils import reset_state
from isaaclab_tasks.contrib.nist.utils.event_combinators import ChainedResetTerms
from isaaclab_tasks.contrib.nist.utils.pose_offset import Offset
from isaaclab_tasks.contrib.nist.utils.sampling import SamplerCfg, UniformSamplingStrategyCfg
from isaaclab_tasks.contrib.nist.utils.variant_event_combinators import (
    PreparedTermChoice,
    variant_reset_accumulator,
)
from isaaclab_tasks.contrib.nist.variant_reset_env_cfg import VARIANT_ACCUMULATOR_RESET
from isaaclab_tasks.utils.success_monitor import SuccessMonitorCfg


class _MeshAsset:
    def __init__(self, variant_ids: torch.Tensor):
        self.device = "cpu"
        self.num_instances = len(variant_ids)
        self.num_mesh_variants = len(ASSEMBLY_VARIANTS)
        ids = variant_ids.clone()
        self.mesh_variant_ids = SimpleNamespace(torch=ids, warp=wp.from_torch(ids))

    def write_mesh_variant_to_sim(self, variant_ids: torch.Tensor, env_ids: torch.Tensor) -> None:
        self.mesh_variant_ids.torch[env_ids] = variant_ids


def _variant_context() -> tuple[AssemblyVariantContext, _MeshAsset, _MeshAsset]:
    ids = torch.arange(len(ASSEMBLY_VARIANTS), dtype=torch.int32)
    fixed, held = _MeshAsset(ids), _MeshAsset(ids)
    env = SimpleNamespace(
        device="cpu",
        num_envs=len(ids),
        scene={
            "fixed_asset": fixed,
            "held_asset": held,
            "nistboard": _MeshAsset(ids),
        },
    )
    cfg = EventTermCfg(
        func=AssemblyVariantContext,
        mode="startup",
        params={
            "fixed_asset_cfg": SceneEntityCfg("fixed_asset"),
            "held_asset_cfg": SceneEntityCfg("held_asset"),
            "variant_names": ASSEMBLY_VARIANT_NAMES,
        },
    )
    return AssemblyVariantContext(cfg, env), fixed, held


@pytest.mark.kitless
def test_symmetric_insertion_uses_equivalent_keypoints_and_shared_success(monkeypatch) -> None:
    """Check both nut faces, seating limits and discrete peg yaw in real variant frames."""
    import isaaclab_tasks.contrib.nist.mdp.assembly_variants as variant_runtime
    from isaaclab_tasks.contrib.nist.mdp.rewards import success_reward
    from isaaclab_tasks.contrib.nist.mdp.terminations import success_termination, variant_progress_context
    from isaaclab_tasks.utils import resolve_task_config

    context, fixed, held = _variant_context()
    count = len(ASSEMBLY_VARIANTS)
    fixed_pos = torch.tensor([[0.4, -0.2, 0.3]]).repeat(count, 1)
    fixed_pos[:, 0] += torch.arange(count) * 0.1
    fixed_quat = math_utils.quat_from_euler_xyz(
        torch.full((count,), 0.3), torch.full((count,), -0.2), torch.full((count,), 0.7)
    )
    fixed_pose = torch.cat((fixed_pos, fixed_quat), dim=-1)
    held_pose = torch.zeros_like(fixed_pose)
    held_pos, held_quat = held_pose[:, :3], held_pose[:, 3:]
    for asset, pose in ((fixed, fixed_pose), (held, held_pose)):
        asset.data = SimpleNamespace(
            root_pos_w=SimpleNamespace(torch=pose[:, :3]),
            root_quat_w=SimpleNamespace(torch=pose[:, 3:]),
            body_link_pose_w=SimpleNamespace(warp=wp.from_torch(pose[:, None], dtype=wp.transformf)),
        )
    env = SimpleNamespace(
        scene={"fixed_asset": fixed, "held_asset": held},
        num_envs=count,
        device="cpu",
        extras={},
        event_manager=SimpleNamespace(get_term_cfg=lambda _: SimpleNamespace(func=context)),
    )
    task = "IsaacContrib-Factory-State-Heteroscedastic-Franka"
    task_cfg, _ = resolve_task_config(task, None, overrides=[])
    obs_cfg = task_cfg.observations.policy.held_asset_in_fixed_asset_frame
    assert obs_cfg.func is factory_observations.target_asset_pose_in_root_asset_frame
    observe = obs_cfg.func(obs_cfg, env)
    cfg = task_cfg.terminations.progress_context
    assert cfg.func is variant_progress_context
    progress = cfg.func(cfg, env)
    env.termination_manager = SimpleNamespace(get_term_cfg=lambda _: SimpleNamespace(func=progress))

    # Independent collision face heights and legacy-depth target planes [m], ordered M4/M8/M12/M16.
    lower = torch.tensor([0.004810, 0.009338, 0.012987, 0.012656])
    upper = torch.tensor([0.008017, 0.015842, 0.023012, 0.025656])
    plane = torch.tensor([0.013190, 0.018038, 0.021787, 0.024656])
    bolt_xy = torch.tensor([[0.0000005, 0.000046], [-0.0000165, 0.000082], [-0.000017, 0.0001135], [0.0, 0.0]])
    nut_xy = torch.tensor([[0.0, 0.0000455], [-0.0000155, 0.0000825], [-0.000014, 0.0001165], [0.0, 0.0]])
    for flipped in (False, True):
        phases = torch.deg2rad(torch.tensor([93.9, 251.5, 82.9, 57.3] if flipped else [-5.2, -19.0, -7.5, -3.0]))
        for gap, lateral, tilt, yaw, expected in (
            (0.0, 0.0, 0.0, 0.0, True),
            (0.00099, 0.00049, 0.024, 0.73, True),
            (-0.00049, 0.0, 0.0, -1.2, True),
            (0.00101, 0.0, 0.0, 0.73, False),
            (-0.00051, 0.0, 0.0, 0.73, False),
            (0.0, 0.00051, 0.0, 0.73, False),
            (0.0, 0.0, 0.026, 0.73, False),
            (0.0, 0.0, 0.0, 0.1, True),
            (0.0005, 0.0, 0.0, np.pi / 2, True),
            (0.0, 0.0, 0.024, np.pi - 0.005, True),
            (0.0, 0.0, 0.024, np.pi, True),
            (0.0, 0.0, 0.024, np.pi + 0.005, True),
            (0.0, 0.0, 0.0, 3 * np.pi / 2, True),
        ):
            local_pos = torch.zeros(count, 3)
            local_quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(count, 1)
            local_quat[:4] = math_utils.quat_from_euler_xyz(
                torch.full((4,), (np.pi if flipped else 0.0) + tilt), torch.zeros(4), phases + yaw
            )
            face = torch.stack((torch.full((4,), lateral), torch.zeros(4), plane + gap), -1)
            face[:, :2] += bolt_xy
            offset = torch.cat((nut_xy, (upper if flipped else lower)[:, None]), dim=-1)
            local_pos[:4] = face - math_utils.quat_apply(local_quat[:4], offset)
            position, rotation = math_utils.combine_frame_transforms(fixed_pos, fixed_quat, local_pos, local_quat)
            held_pos.copy_(position)
            held_quat.copy_(rotation)
            progress(env, **cfg.params)
            torch.testing.assert_close(success_termination(env)[:4], torch.full((4,), expected))
            torch.testing.assert_close(success_reward(env).bool(), progress.is_success)
            torch.testing.assert_close(env.extras["successes"], progress.is_success)
            torch.testing.assert_close(progress.z_distance[:4], torch.full((4,), gap), atol=1e-7, rtol=0.0)
            torch.testing.assert_close(progress.xy_distance[:4], torch.full((4,), lateral), atol=1e-7, rtol=0.0)
            # Completion ignores nut yaw, but the policy must still observe thread phase.
            if yaw == 0.0:
                seated_observation = observe(env, **obs_cfg.params)[:4].clone()
            elif yaw == 0.1:
                observation = observe(env, **obs_cfg.params)[:4]
                angle = math_utils.quat_error_magnitude(observation[:, 3:], seated_observation[:, 3:])
                torch.testing.assert_close(angle, torch.full((4,), yaw), atol=1e-6, rtol=0.0)

    # Success coordinates are independent of seating geometry and apply equally to position and rotation.
    with monkeypatch.context() as patch:

        def progress_with_axes(selected):
            patch.setattr(
                variant_runtime,
                "ASSEMBLY_VARIANTS",
                tuple(
                    replace(v, success_axes=selected[i]) if i < len(selected) else v
                    for i, v in enumerate(ASSEMBLY_VARIANTS)
                ),
            )
            selected_context, selected_fixed, selected_held = _variant_context()
            selected_fixed.data, selected_held.data = fixed.data, held.data
            patch.setattr(env.event_manager, "get_term_cfg", lambda _: SimpleNamespace(func=selected_context))
            return cfg.func(cfg, env)

        selected_progress = progress_with_axes((("x", "roll"), ("y", "pitch"), ("z", "yaw"), ()))
        for flipped in (False, True):
            phases = torch.deg2rad(torch.tensor([93.9, 251.5, 82.9, 57.3] if flipped else [-5.2, -19.0, -7.5, -3.0]))
            for coordinate, expected in enumerate(
                ([False, True, True, True], [True, False, True, True], [True, True, False, True]) * 2
            ):
                delta = torch.zeros(4, 6)
                delta[:, coordinate] = 0.003 if coordinate < 3 else 0.1
                base_quat = math_utils.quat_from_euler_xyz(
                    torch.full((4,), np.pi if flipped else 0.0), torch.zeros(4), phases
                )
                change = math_utils.quat_from_euler_xyz(delta[:, 3], delta[:, 4], delta[:, 5])
                local_quat = math_utils.quat_mul(change, base_quat)
                face = torch.cat((bolt_xy, plane[:, None]), dim=-1) + delta[:, :3]
                offset = torch.cat((nut_xy, (upper if flipped else lower)[:, None]), dim=-1)
                local_pos = face - math_utils.quat_apply(local_quat, offset)
                position, rotation = math_utils.combine_frame_transforms(
                    fixed_pos[:4], fixed_quat[:4], local_pos, local_quat
                )
                held_pos[:4], held_quat[:4] = position, rotation
                selected_progress(env, **cfg.params)
                assert selected_progress.is_success[:4].tolist() == expected, (flipped, coordinate)

        # Tilt the M4 so the nearer face is 0.60 mm below the seat and the other is 0.90 mm above it.
        depth_only = progress_with_axes((("z",),))
        roll = (0.0015 / (upper[:1] - lower[:1])).acos()
        local_quat = math_utils.quat_from_euler_xyz(roll, torch.zeros_like(roll), torch.zeros_like(roll))
        face = torch.cat((bolt_xy[:1], (plane[:1] - 0.0006)[:, None]), dim=-1)
        offset = torch.cat((nut_xy[:1], lower[:1, None]), dim=-1)
        local_pos = face - math_utils.quat_apply(local_quat, offset)
        held_pos[:1], held_quat[:1] = math_utils.combine_frame_transforms(
            fixed_pos[:1], fixed_quat[:1], local_pos, local_quat
        )
        depth_only(env, **cfg.params)
        assert depth_only.is_success[0]
        torch.testing.assert_close(depth_only.z_distance[:1], torch.tensor([0.0009]), atol=1e-7, rtol=0.0)
    with pytest.raises(ValueError, match="Unknown success axes"):
        replace(ASSEMBLY_VARIANTS[0], success_axes=("typo",))

    # The square peg allows quarter turns. The rectangular peg and BNC allow half turns.
    assembled_pos, assembled_quat = context.apply("assembled", fixed)
    offsets = torch.tensor([variant.held_align.pos for variant in ASSEMBLY_VARIANTS])
    ids = [ASSEMBLY_VARIANT_NAMES.index(name) for name in ("peg_insert_4mm", "peg_insert_8mm", "bnc")]
    for roll, yaw, expected in (
        (0.0, np.pi / 2, [True, False, False]),
        (0.0, np.pi, [True, True, True]),
        (np.pi, 0.0, [False]),
    ):
        local_quat = math_utils.quat_from_euler_xyz(
            torch.full((count,), roll), torch.zeros(count), torch.full((count,), yaw)
        )
        local_pos = -math_utils.quat_apply(local_quat, offsets)
        position, rotation = math_utils.combine_frame_transforms(assembled_pos, assembled_quat, local_pos, local_quat)
        held_pos.copy_(position)
        held_quat.copy_(rotation)
        progress(env, **cfg.params)
        assert progress.is_success[ids[-len(expected) :]].tolist() == expected

    # Every equivalent reset keypoint must place the authored endpoint on the same seating plane.
    env_ids = torch.arange(count)
    profile_pos, profile_quat = context.sample_profile((0.0, 0.0), env_ids)
    target_pos, target_quat = math_utils.combine_frame_transforms(fixed_pos, fixed_quat, profile_pos, profile_quat)
    reset_keypoints = context._keypoint_tables["held_align"][0]
    assert context._keypoint_tables["held_align"][1][:4].tolist() == [2, 2, 2, 2]
    reference_observation = None
    for choice in range(reset_keypoints.shape[1]):
        keypoint = reset_keypoints[:, choice]
        inverse_quat = math_utils.quat_inv(keypoint[:, 3:])
        inverse_pos = -math_utils.quat_apply(inverse_quat, keypoint[:, :3])
        root_pos, root_quat = math_utils.combine_frame_transforms(target_pos, target_quat, inverse_pos, inverse_quat)
        held_pos.copy_(root_pos)
        held_quat.copy_(root_quat)
        progress(env, **cfg.params)
        failed = (~progress.is_success).nonzero().flatten().tolist()
        assert not failed, [ASSEMBLY_VARIANT_NAMES[index] for index in failed]
        torch.testing.assert_close(progress.xy_distance, torch.zeros(count), atol=1e-6, rtol=0)
        torch.testing.assert_close(progress.z_distance, torch.zeros(count), atol=1e-6, rtol=0)
        observation = observe(env, **obs_cfg.params)
        if reference_observation is None:
            reference_observation = observation.clone()
        else:
            torch.testing.assert_close(observation, reference_observation, atol=1e-6, rtol=0)

    # Keyed connectors have no axial yaw equivalence; a correct tip position alone is insufficient.
    keyed_ids = [ASSEMBLY_VARIANT_NAMES.index(name) for name in ("usba", "waterproof", "dsub", "rj45")]
    for yaw, expected in ((0.0, True), (np.pi / 2, False), (np.pi, False)):
        local_quat = math_utils.quat_from_euler_xyz(torch.zeros(count), torch.zeros(count), torch.full((count,), yaw))
        local_pos = -math_utils.quat_apply(local_quat, offsets)
        position, rotation = math_utils.combine_frame_transforms(assembled_pos, assembled_quat, local_pos, local_quat)
        held_pos.copy_(position)
        held_quat.copy_(rotation)
        progress(env, **cfg.params)
        torch.testing.assert_close(progress.is_success[keyed_ids], torch.full((len(keyed_ids),), expected))

    # Tooth-period rotations are equivalent; a half-tooth phase or an axial flip is not.
    for gear_id, teeth in zip(range(4, 7), (20, 40, 60), strict=True):
        gear_offset = torch.tensor(ASSEMBLY_VARIANTS[gear_id].held_align.pos).view(1, 3)
        for roll, yaw, expected in ((0.0, 2 * np.pi / teeth, True), (0.0, np.pi / teeth, False), (np.pi, 0.0, False)):
            local_quat = math_utils.quat_from_euler_xyz(torch.tensor([roll]), torch.zeros(1), torch.tensor([yaw]))
            local_pos = -math_utils.quat_apply(local_quat, gear_offset)
            position, rotation = math_utils.combine_frame_transforms(
                assembled_pos[gear_id : gear_id + 1], assembled_quat[gear_id : gear_id + 1], local_pos, local_quat
            )
            held_pos[gear_id : gear_id + 1] = position
            held_quat[gear_id : gear_id + 1] = rotation
            progress(env, **cfg.params)
            assert progress.is_success[gear_id].item() is expected
        assert context._keypoint_tables["held_align"][1][gear_id] == teeth

    # Both axial grasp equivalents translate about the rod's geometry center.
    rod_id = ASSEMBLY_VARIANT_NAMES.index("rod_insert_8mm")
    grasp_poses = context._keypoint_tables["held_grasp_point"][0][rod_id, :2]
    torch.testing.assert_close(grasp_poses[:, 2].sort().values, torch.tensor([0.015, 0.035]))

    # Equivalent poses should produce the same policy observation, including arbitrary yaw on round rods.
    bnc_id, rod_id = [ASSEMBLY_VARIANT_NAMES.index(name) for name in ("bnc", "rod_insert_8mm")]
    sample_ids = torch.tensor([bnc_id, rod_id], dtype=torch.long)
    reference = None
    for yaw in ((0.0, 0.0), (np.pi, 0.73)):
        yaw = torch.tensor(yaw)
        zeros = torch.zeros_like(yaw)
        local_quat = math_utils.quat_from_euler_xyz(zeros, zeros, yaw)
        root_pos, root_quat = math_utils.combine_frame_transforms(
            assembled_pos[sample_ids],
            assembled_quat[sample_ids],
            -math_utils.quat_apply(local_quat, offsets[sample_ids]),
            local_quat,
        )
        held_pos[sample_ids] = root_pos
        held_quat[sample_ids] = root_quat
        observation = observe(env, **obs_cfg.params)[sample_ids]
        if reference is None:
            reference = observation
        else:
            torch.testing.assert_close(observation, reference, atol=1e-6, rtol=0)

    # The reset generator samples both BNC yaw choices at the same assembled tip.
    sample_ids = torch.full((256,), bnc_id, dtype=torch.long)
    target_pos = assembled_pos[bnc_id].expand(256, -1)
    target_quat = assembled_quat[bnc_id].expand(256, -1)
    torch.manual_seed(42)
    reset_pos, reset_quat = context.subtract_sampled_keypoint("held_align", target_pos, target_quat, sample_ids)
    tip, _ = context.combine("held_align", reset_pos, reset_quat, sample_ids)
    torch.testing.assert_close(tip, target_pos, atol=1e-6, rtol=0)
    angles = math_utils.quat_error_magnitude(reset_quat, target_quat)
    assert torch.isclose(angles, torch.zeros_like(angles), atol=1e-6).any()
    assert torch.isclose(angles, torch.full_like(angles, np.pi), atol=1e-6).any()

    # In-hand reset samples the two rod grasp positions while keeping the selected grasp at the gripper.
    sample_ids = torch.full_like(sample_ids, rod_id)
    root_pos, root_quat = context.subtract_sampled_keypoint("held_grasp_point", target_pos, target_quat, sample_ids)
    candidates = context._keypoint_tables["held_grasp_point"][0][rod_id, :2]
    grasp_pos, _ = math_utils.combine_frame_transforms(
        root_pos[:, None].expand(-1, 2, -1),
        root_quat[:, None].expand(-1, 2, -1),
        candidates[None, :, :3].expand(256, -1, -1),
        candidates[None, :, 3:].expand(256, -1, -1),
    )
    nearest = (grasp_pos - target_pos[:, None]).norm(dim=-1)
    torch.testing.assert_close(nearest.amin(dim=-1), torch.zeros(256), atol=1e-6, rtol=0)
    assert nearest.argmin(dim=-1).unique().numel() == 2


def test_factory_variant_uses_the_nist_composition_root() -> None:
    """Register the variant task without preserving the former v2 API."""
    spec = gym.spec("IsaacContrib-Factory-Variant-Franka")
    assert spec.kwargs["env_cfg_entry_point"] == (
        "isaaclab_tasks.contrib.nist.factory_variant_env_cfg:FactoryVariantEnvCfg"
    )
    assert spec.kwargs["rsl_rl_cfg_entry_point"].endswith("rsl_rl_ppo_cfg:FactoryVariantPPORunnerCfg")
    assert not {
        "IsaacContrib-Factory-V2-Franka",
        "IsaacContrib-Factory-V2-Video-Franka",
    }.intersection(gym.registry)


def test_scene_uses_one_ordered_pair_bank() -> None:
    """Build only the fixed and held assets from the same 20-entry catalog."""
    scene = FactoryVariantSceneCfg()
    assert not {"small_gear", "medium_gear", "large_gear"}.intersection(vars(scene))
    assert len(ASSEMBLY_VARIANTS) == 20
    assert len(set(ASSEMBLY_VARIANT_NAMES)) == len(ASSEMBLY_VARIANTS)
    assert set(ASSEMBLY_VARIANT_NAMES).issuperset({"gear_mesh_small", "gear_mesh_medium", "gear_mesh_large"})
    assert not scene.fixed_asset.spawn.static
    assert not scene.held_asset.spawn.static
    assert scene.held_asset.mesh_variant_inertia_diagonal_offset == 1.0e-5

    fixed_paths = [cfg.usd_path for cfg in scene.fixed_asset.spawn.assets_cfg]
    held_paths = [cfg.usd_path for cfg in scene.held_asset.spawn.assets_cfg]
    assert fixed_paths == [variant.fixed_asset.spawn.usd_path for variant in ASSEMBLY_VARIANTS]
    assert held_paths == [variant.held_asset.spawn.usd_path for variant in ASSEMBLY_VARIANTS]


def test_variant_configuration_has_one_owner() -> None:
    """Forbid restoring a package whose only purpose is selecting a config."""
    contrib_root = Path(__file__).parents[2] / "isaaclab_tasks" / "contrib"
    assert not (contrib_root / "nistv2").exists()
    sampling = contrib_root / "nist" / "utils" / "sampling"
    assert not (sampling / "impl").exists()
    assert not (sampling / "state_layout.py").exists()
    assert not {"grasp_keypoint", "success_ignore_yaw", "success_rotation_axes"}.intersection(
        ASSEMBLY_VARIANTS[0].__dataclass_fields__
    )
    assert factory_variants.AssemblyVariant.__dataclass_fields__["success_axes"].default is MISSING
    axes_parameter = inspect.signature(factory_variants._make_variant).parameters["success_axes"]
    assert axes_parameter.default is inspect.Parameter.empty
    source_root = contrib_root.parents[2]
    assert not (source_root / "isaaclab_newton" / "isaaclab_newton" / "physics" / "mjwarp_manager.py").exists()

    assert [path.relative_to(contrib_root).as_posix() for path in contrib_root.rglob("factory_variant_env_cfg.py")] == [
        "nist/factory_variant_env_cfg.py"
    ]


def test_static_and_variant_event_compositions_remain_distinct() -> None:
    """Preserve static inertia setup and initialize variants before dependent terms."""
    static = StaticFactoryEnvCfg()
    variant = FactoryVariantEnvCfg()

    assert static.events.held_asset_inertia.mode == "startup"
    assert not hasattr(variant.events, "held_asset_inertia")
    event_order = list(variant.events.to_dict())
    assert event_order.index("assembly_variants") < event_order.index("reset_strategies")
    assert event_order.index("reset_strategies") < event_order.index("variant_properties")
    assert variant.events.variant_properties.mode == "reset"
    assert static.sim.render_interval == 1
    assert variant.sim.render_interval == variant.decimation

    # The shared profile owns the corrected path; the catalog must not rewrite it by asset name.
    catalog_source = inspect.getsource(factory_variants)
    assert 'name.startswith("gear_mesh_")' not in catalog_source
    assert "strip_insertion_twist" not in catalog_source
    profiles = FactoryAssemblyProfileCfg()
    for name in ("gear_mesh_small", "gear_mesh_medium", "gear_mesh_large"):
        variant = ASSEMBLY_VARIANTS[ASSEMBLY_VARIANT_NAMES.index(name)]
        profile = getattr(profiles, name)
        assert variant.profile.to_dict() == profile.to_dict()
        assert all(segment.fraction == (0.0, 1.0) and segment.start_sampler is None for segment in profile.segments)
        with reset_state.temporary_seed(42):
            _, quat = AssemblyProfile(profile).sample((0.0, 0.0), 32, "cpu")
        torch.testing.assert_close(quat, math_utils.default_orientation(32, "cpu"))


@pytest.mark.parametrize("axes", [2, 3])
def test_clone_strategy_only_emits_matching_pair_indices(axes: int) -> None:
    """Never seed Newton with crossed board/fixed/held geometry, including across catalog wraparound."""
    count = len(ASSEMBLY_VARIANTS)
    chosen = _paired_clone_strategy(np.ones(count**axes), count + 3)
    indices = np.unravel_index(chosen, (count,) * axes)
    for asset_indices in indices:
        np.testing.assert_array_equal(asset_indices, np.arange(count + 3) % count)


def test_context_gathers_all_variant_geometry_from_mesh_ids() -> None:
    """Use the Newton mesh index as the sole task-geometry index."""
    context, fixed, held = _variant_context()
    env_ids = torch.arange(len(ASSEMBLY_VARIANTS))
    zeros = torch.zeros((len(env_ids), 3))
    identity = math_utils.default_orientation(len(env_ids), "cpu")

    offsets = {
        "board": [variant.board_offset for variant in ASSEMBLY_VARIANTS],
        "fixed_tip": [variant.fixed_tip for variant in ASSEMBLY_VARIANTS],
        "held_align": [variant.held_align for variant in ASSEMBLY_VARIANTS],
        "held_grasp_point": [variant.held_grasp_point for variant in ASSEMBLY_VARIANTS],
        "held_grasp_middle": [variant.held_grasp_middle for variant in ASSEMBLY_VARIANTS],
        "assembled": [AssemblyProfile(variant.profile).assembled_offset for variant in ASSEMBLY_VARIANTS],
    }
    for name, expected in offsets.items():
        pos, quat = context.combine(name, zeros, identity, env_ids)
        torch.testing.assert_close(pos, torch.tensor([offset.pos for offset in expected]))
        torch.testing.assert_close(quat, torch.tensor([offset.quat for offset in expected]))

    torch.testing.assert_close(
        context.grasp_diameter(env_ids),
        torch.tensor([variant.held_grasp_diameter for variant in ASSEMBLY_VARIANTS]),
    )
    axes = ("x", "y", "z", "roll", "pitch", "yaw")
    expected_ranges = torch.tensor(
        [[variant.grasped_pose_range[axis] for axis in axes] for variant in ASSEMBLY_VARIANTS]
    )
    torch.testing.assert_close(context.pose_range("grasped", env_ids), expected_ranges)
    torch.manual_seed(7)
    profile_pos, profile_quat = context.sample_profile((0.0, 0.0), env_ids)
    torch.manual_seed(7)
    expected_profile = [AssemblyProfile(variant.profile).sample((0.0, 0.0), 1, "cpu") for variant in ASSEMBLY_VARIANTS]
    torch.testing.assert_close(profile_pos, torch.cat([sample[0] for sample in expected_profile]))
    pegs = torch.tensor([variant.name.startswith("peg_insert_") for variant in ASSEMBLY_VARIANTS])
    torch.testing.assert_close(profile_quat[~pegs], torch.cat([sample[1] for sample in expected_profile])[~pegs])
    torch.testing.assert_close(profile_quat[pegs], identity[pegs])
    # The BNC entry quaternion already includes the bayonet quarter-turn; segment joins must be continuous.
    bnc = AssemblyProfile(ASSEMBLY_VARIANTS[ASSEMBLY_VARIANT_NAMES.index("bnc")].profile)
    _, assembled = bnc.sample((0.0, 0.0), 1, "cpu")
    position, rotation = bnc.sample((0.4, 0.4), 1, "cpu")
    next_position, next_rotation = bnc.sample((0.400001, 0.400001), 1, "cpu")
    torch.testing.assert_close(position, next_position, atol=1e-6, rtol=0)
    assert math_utils.quat_error_magnitude(rotation, next_rotation).item() < 1e-4
    quarter_turn = math_utils.quat_error_magnitude(assembled, rotation)
    torch.testing.assert_close(quarter_turn, torch.tensor([np.pi / 2]), atol=2e-5, rtol=0)
    torch.testing.assert_close(context.one_hot(), torch.eye(len(ASSEMBLY_VARIANTS)))

    prepared = env_ids.flip(0)
    context.prepare(prepared)
    context.select(env_ids)
    torch.testing.assert_close(fixed.mesh_variant_ids.torch, prepared.to(torch.int32))
    torch.testing.assert_close(held.mesh_variant_ids.torch, prepared.to(torch.int32))
    torch.testing.assert_close(context.board.mesh_variant_ids.torch, prepared.to(torch.int32))


def test_context_defaults_selection_to_first_variant() -> None:
    """Keep startup selection valid before the accumulator prepares a batch."""
    context, fixed, held = _variant_context()
    env_ids = torch.arange(len(ASSEMBLY_VARIANTS))

    context.select(env_ids)

    expected = torch.zeros(len(env_ids), dtype=torch.int32)
    torch.testing.assert_close(fixed.mesh_variant_ids.torch, expected)
    torch.testing.assert_close(held.mesh_variant_ids.torch, expected)


def test_reset_partition_defaults_to_first_choice() -> None:
    """Keep the dispatcher valid before the accumulator prepares a batch."""
    selected = torch.full((4,), -1, dtype=torch.long)

    def select_first(_env, env_ids):
        selected[env_ids] = 0

    def select_second(_env, env_ids):
        selected[env_ids] = 1

    terms = {
        "first": EventTermCfg(func=select_first, mode="reset"),
        "second": EventTermCfg(func=select_second, mode="reset"),
    }
    cfg = EventTermCfg(func=PreparedTermChoice, mode="reset", params={"terms": terms})
    env = SimpleNamespace(num_envs=4, device="cpu")
    choice = PreparedTermChoice(cfg, env)
    env_ids = torch.arange(4)

    choice(env, env_ids, terms)
    torch.testing.assert_close(selected, torch.zeros(4, dtype=torch.long))

    choice.prepare(torch.ones(4, dtype=torch.long))
    choice(env, env_ids, terms)
    torch.testing.assert_close(selected, torch.ones(4, dtype=torch.long))


def test_pose_observation_uses_static_assembly_symmetry_and_directed_body_frames() -> None:
    """Run both static mating and directed body poses through the shared observation."""
    from isaaclab_tasks.utils import resolve_task_config

    target_pose = wp.array(
        [[[8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]],
        dtype=wp.transformf,
        device="cpu",
    )
    root_pose = wp.array([[[0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]], dtype=wp.transformf, device="cpu")
    env = SimpleNamespace(
        num_envs=1,
        device="cpu",
        scene={
            "target": SimpleNamespace(data=SimpleNamespace(body_link_pose_w=SimpleNamespace(warp=target_pose))),
            "root": SimpleNamespace(data=SimpleNamespace(body_link_pose_w=SimpleNamespace(warp=root_pose))),
        },
    )
    cfg = ObservationTermCfg(
        func=target_asset_pose_in_root_asset_frame,
        params={
            "target_asset_cfg": SceneEntityCfg("target", body_ids=[1]),
            "root_asset_cfg": SceneEntityCfg("root"),
            "target_asset_offset": Offset(pos=(0.3, 0.0, 0.0)),
            "root_asset_offset": Offset(pos=(0.1, 0.0, 0.0)),
        },
    )

    output = target_asset_pose_in_root_asset_frame(cfg, env)(env, **cfg.params)
    torch.testing.assert_close(output, torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]))

    env.scene.update(fixed_asset=env.scene["root"], held_asset=env.scene["target"])
    task, _ = resolve_task_config("IsaacContrib-Factory-Franka", None, overrides=["presets=bnc"])
    cfg = task.observations.policy.held_asset_in_fixed_asset_frame
    assert cfg.func is target_asset_pose_in_root_asset_frame
    observe = cfg.func(cfg, env)
    target = wp.to_torch(target_pose)
    target[0, 0, 3:] = torch.tensor([0.0, 0.0, 0.0, 1.0])
    canonical = observe(env, **cfg.params).clone()
    target[0, 0, 3:] = torch.tensor([0.0, 0.0, 1.0, 0.0])
    torch.testing.assert_close(observe(env, **cfg.params), canonical, atol=1e-6, rtol=0.0)


def test_policy_observes_scene_geometry_and_symmetric_mating_pose() -> None:
    """Combine scene geometry with one symmetry-aware mating-frame observation."""
    observations = FactoryVariantObservationsCfg()
    policy = observations.policy
    perception = observations.perception

    assert perception.scene_point_cloud.func is scene_point_cloud_b
    assert perception.scene_point_cloud.params == {
        "fixed_asset_cfg": SceneEntityCfg("fixed_asset"),
        "held_asset_cfg": SceneEntityCfg("held_asset"),
        "robot_asset_cfg": SceneEntityCfg("robot"),
        "fixed_num_points": 256,
        "held_num_points": 256,
        "robot_num_points": 256,
        "flatten": True,
    }
    assert perception.scene_point_cloud.history_length == 0
    assert policy.held_asset_in_fixed_asset_frame.func is factory_observations.target_asset_pose_in_root_asset_frame
    assert policy.held_asset_in_fixed_asset_frame.history_length == 5
    assert policy.end_effector_vel_lin_ang_b.history_length == 5
    assert policy.joint_pos.history_length == 5
    assert policy.prev_action.history_length == 5
    assert policy.history_length is None
    assert not hasattr(policy, "end_effector_pose")
    assert not hasattr(policy, "fixed_asset_in_end_effector_frame")
    assert not hasattr(policy, "assembly_variant")


def test_factory_agent_routes_perception_through_point_cloud_encoder() -> None:
    """Keep geometry out of the state MLP and route it through the point-cloud encoder."""
    observations = FactoryVariantObservationsCfg()
    runner = FactoryVariantPPORunnerCfg()

    assert not hasattr(observations.policy, "scene_point_cloud")
    assert observations.perception.scene_point_cloud.func is scene_point_cloud_b
    assert runner.obs_groups.default == {
        "actor": ["policy", "perception"],
        "critic": ["policy", "perception"],
    }
    assert runner.actor.class_name.endswith(":SimBaModel")
    assert runner.critic.class_name.endswith(":SimBaModel")
    assert runner.actor.hidden_dim == 256
    assert runner.actor.num_blocks == 2
    assert runner.actor.expansion_factor == 4
    assert runner.actor.activation == "swish"
    assert set(runner.actor.encoder_cfg) == {"perception"}
    encoder_cfg = runner.actor.encoder_cfg["perception"]
    assert isinstance(encoder_cfg, SimBaModelCfg.MLPEncoderCfg)
    assert encoder_cfg.hidden_dims == [256]
    assert encoder_cfg.output_dim == 128
    assert encoder_cfg.activation == "elu"
    assert encoder_cfg.last_activation == "elu"
    assert not hasattr(runner.actor, "point_cloud_group")
    serialized_encoder = runner.to_dict()["actor"]["encoder_cfg"]["perception"]
    assert serialized_encoder["class_name"].endswith(":MLPEncoder")
    assert runner.algorithm.default.num_mini_batches == 4


def test_simba_model_combines_flattened_scene_mlp_with_residual_head() -> None:
    """Encode ordered scene points once before the SimBa residual head."""
    batch_size, num_clouds, points_per_cloud = 4, 3, 5
    state = torch.randn(batch_size, 7)
    points = torch.randn(batch_size, num_clouds, points_per_cloud, 3)
    observations = TensorDict({"policy": state, "perception": points.flatten(1)}, batch_size=[batch_size])
    model = SimBaModel(
        observations,
        {"actor": ["policy", "perception"]},
        "actor",
        output_dim=2,
        hidden_dim=16,
        num_blocks=2,
        expansion_factor=4,
        activation="swish",
        obs_normalization=False,
        encoder_cfg={
            "perception": {
                "class_name": MLPEncoder,
                "hidden_dims": [16],
                "output_dim": 6,
                "activation": "elu",
                "last_activation": "elu",
            }
        },
    )

    encoder = model.encoders["perception"]
    assert isinstance(encoder, MLPEncoder)
    assert encoder.mlp[0].weight.shape == (16, num_clouds * points_per_cloud * 3)
    assert encoder.mlp[2].weight.shape == (6, 16)
    assert isinstance(model.mlp, SimBaNetwork)
    assert sum(isinstance(module, SimBaBlock) for module in model.mlp) == 2
    torch.testing.assert_close(torch.jit.script(model.as_jit())(state, observations["perception"]), model(observations))


def test_simba_model_accepts_custom_encoder() -> None:
    """Keep the SimBa head independent of the observation encoder implementation."""

    class CustomEncoder(torch.nn.Module):
        def __init__(self, input_shape: tuple[int, ...], output_dim: int) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(int(np.prod(input_shape)), output_dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.linear(x.flatten(start_dim=1))

    batch_size = 4
    observations = TensorDict(
        {"policy": torch.randn(batch_size, 7), "perception": torch.randn(batch_size, 2, 3)},
        batch_size=[batch_size],
    )
    model = SimBaModel(
        observations,
        {"critic": ["policy", "perception"]},
        "critic",
        output_dim=1,
        hidden_dim=16,
        encoder_cfg={"perception": {"class_name": CustomEncoder, "output_dim": 5}},
    )

    assert isinstance(model.encoders["perception"], CustomEncoder)
    assert model(observations).shape == (batch_size, 1)


def test_simba_model_accumulates_all_normalized_groups() -> None:
    """Keep passthrough and encoded observations on one committed rollout frame."""
    observations = TensorDict(
        {"policy": torch.arange(12, dtype=torch.float32).view(4, 3), "perception": torch.ones(4, 6)},
        batch_size=[4],
    )
    model = SimBaModel(
        observations,
        {"actor": ["policy", "perception"]},
        "actor",
        output_dim=2,
        hidden_dim=8,
        obs_normalization=True,
        encoder_normalization=True,
        encoder_cfg={"perception": {"class_name": MLPEncoder, "hidden_dims": [8], "output_dim": 4}},
    )

    model.accumulate_normalization(observations)
    assert model.obs_normalizer.count == 0
    assert model.encoder_normalizers["perception"].count == 0

    commit_normalization((model,))
    torch.testing.assert_close(model.obs_normalizer.mean, observations["policy"].mean(0))
    torch.testing.assert_close(model.encoder_normalizers["perception"].mean, observations["perception"].mean(0))


def test_scene_point_cloud_selects_live_variants_and_tracks_robot_links() -> None:
    """Transform all three ordered point segments into the robot root frame in one launch."""
    fixed_points = wp.array([[[1.0, 0.0, 0.0]], [[2.0, 0.0, 0.0]]], dtype=wp.vec3f, device="cpu")
    held_points = wp.array([[[0.0, 1.0, 0.0]], [[0.0, 2.0, 0.0]]], dtype=wp.vec3f, device="cpu")
    robot_points = wp.array([[0.0, 0.0, 1.0], [0.0, 0.0, 2.0]], dtype=wp.vec3f, device="cpu")
    robot_body_ids = wp.array([0, 1], dtype=wp.int32, device="cpu")
    variant_ids = wp.array([0, 1], dtype=wp.int32, device="cpu")
    fixed_poses = wp.array(
        [[[10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], [[10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]],
        dtype=wp.transformf,
        device="cpu",
    )
    held_poses = wp.array(
        [[[0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 1.0]], [[0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 1.0]]],
        dtype=wp.transformf,
        device="cpu",
    )
    robot_poses = wp.array(
        [
            [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
            [[2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], [0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
        ],
        dtype=wp.transformf,
        device="cpu",
    )
    root_poses = wp.array(
        [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
        dtype=wp.transformf,
        device="cpu",
    )
    output = wp.empty((2, 4), dtype=wp.vec3f, device="cpu")

    wp.launch(
        _scene_point_cloud_in_root_frame,
        dim=(2, 4),
        inputs=[
            fixed_points,
            held_points,
            robot_points,
            robot_body_ids,
            variant_ids,
            fixed_poses,
            held_poses,
            robot_poses,
            root_poses,
            wp.vec3i(1, 1, 2),
        ],
        outputs=[output],
        device="cpu",
    )

    expected = torch.tensor(
        [
            [[11.0, 0.0, 0.0], [0.0, 11.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 2.0]],
            [[11.0, -1.0, 0.0], [-1.0, 11.0, 0.0], [1.0, -1.0, 1.0], [-1.0, 1.0, 2.0]],
        ]
    )
    torch.testing.assert_close(wp.to_torch(output), expected)


def test_articulation_mesh_queries_resolve_clone_sources(monkeypatch) -> None:
    """Pass clone expressions through the source resolver before querying USD."""
    asset_path = "/World/envs/env_[^/]+/Robot"
    body_path = f"{asset_path}/Geometry/panda_link0"
    resolved_paths = []

    def resolve(path_expr, predicate, expected_num_matches):
        assert path_expr == asset_path
        assert expected_num_matches == 1
        return [(object(), body_path)]

    class ResolvedBody(RuntimeError):
        pass

    def stop_after_resolution(num_envs, prim_path_pattern, **kwargs):
        resolved_paths.append(prim_path_pattern)
        raise ResolvedBody

    monkeypatch.setattr(factory_collision_analyzer, "resolve_matching_prims_from_source", resolve)
    monkeypatch.setattr(factory_collision_analyzer, "RigidObjectHasher", stop_after_resolution)
    monkeypatch.setattr(factory_observations, "resolve_matching_prims_from_source", resolve)
    monkeypatch.setattr(factory_rigid_object_hasher, "RigidObjectHasher", stop_after_resolution)

    asset = SimpleNamespace(
        body_names=["panda_link0"],
        cfg=SimpleNamespace(prim_path=asset_path),
    )
    env = SimpleNamespace(num_envs=4, device="cpu", scene={"robot": asset})
    analyzer_cfg = SimpleNamespace(
        asset_cfg=SimpleNamespace(name="robot", body_names=None),
        obstacle_cfgs=(),
    )
    with pytest.raises(ResolvedBody):
        factory_collision_analyzer.CollisionAnalyzer(analyzer_cfg, env)

    asset_cfg = SimpleNamespace(body_ids=[0])
    with pytest.raises(ResolvedBody):
        factory_observations._sample_articulation_points(env, asset, asset_cfg, num_points=1)

    assert resolved_paths == [body_path, body_path]


@pytest.mark.kitless
def test_reset_collision_mesh_preserves_polygon_faces() -> None:
    """Preserve each face when converting a mixed polygon collider for reset distance queries."""
    from pxr import Usd, UsdGeom

    from isaaclab_tasks.contrib.nist.utils.mesh_ops import prim_to_warp_mesh

    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/socket")
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0), (2, 0, 0), (3, 0, 0), (3, 1, 0), (2, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3, 4])
    mesh.CreateFaceVertexIndicesAttr(list(range(7)))

    converted = prim_to_warp_mesh(mesh.GetPrim(), device="cpu")

    np.testing.assert_array_equal(converted.indices.numpy(), [0, 1, 2, 3, 4, 5, 3, 5, 6])


@pytest.mark.kitless
def test_pickup_board_collider_spans_table_surface() -> None:
    """Extend the pickup support to the table while preserving the assembly surface."""
    from pxr import Usd, UsdGeom

    board = FactoryVariantSceneCfg().nistboard
    stage = Usd.Stage.Open(board.spawn.assets_cfg[0].usd_path)
    plate = UsdGeom.Mesh(stage.GetPrimAtPath("/nistboard/collisions/plate"))
    points = torch.as_tensor(np.asarray(plate.GetPointsAttr().Get()).copy())
    points = math_utils.quat_apply(torch.tensor(board.init_state.rot).expand(len(points), -1), points)
    heights = points[:, 2] + board.init_state.pos[2]

    assert heights.max().item() == pytest.approx(0.0303, abs=1e-6)
    assert heights.min().item() <= -0.01 + 1e-6


def test_velocity_observation_caches_resolved_assets() -> None:
    """Resolve velocity observation inputs once without changing its output."""
    half_sqrt_two = 0.5**0.5
    target_pose = np.array(
        [
            [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
            [
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, half_sqrt_two, half_sqrt_two],
            ],
        ],
        dtype=np.float32,
    )
    target_velocity = np.array(
        [
            [[0.0] * 6, [1.0, 2.0, 3.0, 0.0, 0.0, 2.0]],
            [[0.0] * 6, [1.0, 2.0, 3.0, 0.0, 0.0, 2.0]],
        ],
        dtype=np.float32,
    )
    root_pose = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, half_sqrt_two, half_sqrt_two],
        ],
        dtype=np.float32,
    )
    scene_reads: list[str] = []

    class Scene(dict):
        def __getitem__(self, name: str):
            scene_reads.append(name)
            return super().__getitem__(name)

    env = SimpleNamespace(
        num_envs=2,
        device="cpu",
        scene=Scene(
            target=SimpleNamespace(
                data=SimpleNamespace(
                    body_com_vel_w=SimpleNamespace(
                        warp=wp.array(target_velocity, dtype=wp.spatial_vectorf, device="cpu")
                    ),
                    body_link_pose_w=SimpleNamespace(warp=wp.array(target_pose, dtype=wp.transformf, device="cpu")),
                )
            ),
            root=SimpleNamespace(
                data=SimpleNamespace(
                    root_link_pose_w=SimpleNamespace(warp=wp.array(root_pose, dtype=wp.transformf, device="cpu"))
                )
            ),
        ),
    )
    cfg = ObservationTermCfg(
        func=asset_link_velocity_in_root_asset_frame,
        params={
            "target_asset_cfg": SceneEntityCfg("target", body_ids=[1]),
            "root_asset_cfg": SceneEntityCfg("root"),
            "target_asset_offset": Offset(pos=(0.5, 0.0, 0.0)),
        },
    )

    term = asset_link_velocity_in_root_asset_frame(cfg, env)
    assert isinstance(term, ManagerTermBase)
    expected = torch.tensor([[1.0, 3.0, 3.0, 0.0, 0.0, 2.0], [2.0, 0.0, 3.0, 0.0, 0.0, 2.0]])
    for _ in range(2):
        torch.testing.assert_close(term(env, **cfg.params), expected, atol=1.0e-6, rtol=1.0e-6)

    assert scene_reads == ["target", "root"]


class _StateAsset(_MeshAsset):
    def __init__(self):
        super().__init__(torch.tensor([2, 7], dtype=torch.int32))
        self.data = SimpleNamespace(root_state_w=wp.array(np.arange(26, dtype=np.float32).reshape(2, 13), device="cpu"))
        self.calls: list[str] = []

    def write_mesh_variant_to_sim(self, variant_ids: torch.Tensor, env_ids: torch.Tensor) -> None:
        self.calls.append("mesh")
        super().write_mesh_variant_to_sim(variant_ids, env_ids)

    def write_root_state_to_sim(self, root_state: torch.Tensor, env_ids: torch.Tensor) -> None:
        self.calls.append("root")
        self.written_root_state = root_state


def test_reset_state_restores_mesh_before_pose() -> None:
    """Carry mesh identity through the accumulator's flat state table."""
    asset = _StateAsset()
    scene = SimpleNamespace(
        _articulations={},
        _rigid_objects={"object": asset},
        env_origins=torch.zeros((2, 3)),
    )
    env = SimpleNamespace(scene=scene)
    env_ids = torch.arange(2)

    state = reset_state.get_reset_state(env, env_ids, ["object"])
    torch.testing.assert_close(state[:, 0], torch.tensor([2.0, 7.0]))
    state[:, 0] = torch.tensor([4.0, 9.0])
    reset_state.set_reset_state(env, state, env_ids, ["object"])

    assert asset.calls == ["mesh", "root"]
    torch.testing.assert_close(asset.mesh_variant_ids.torch, torch.tensor([4, 9], dtype=torch.int32))


@pytest.mark.kitless
def test_settled_pose_bank_steps_only_during_bootstrap(monkeypatch) -> None:
    """Collect camera pickup poses with the complete fixture layout and reuse the bank without stepping."""
    from isaaclab_tasks.contrib.nist.config.franka_factory_camera_env_cfg import FrankaFactoryStateTeacherEnvCfg

    monkeypatch.setattr(factory_events, "apply_variant_asset_properties", lambda *args, **kwargs: None)
    poses = torch.zeros((4, 7))
    poses[:, 6] = 1.0
    velocities = torch.ones((4, 6))

    class Asset:
        num_mesh_variants = 2
        mesh_variant_ids = SimpleNamespace(torch=torch.zeros(4, dtype=torch.int32))
        data = SimpleNamespace(
            root_link_pose_w=SimpleNamespace(torch=poses),
            root_com_vel_w=SimpleNamespace(torch=velocities),
        )

        def write_mesh_variant_to_sim(self, variant_ids: torch.Tensor, env_ids: torch.Tensor) -> None:
            self.mesh_variant_ids.torch[env_ids] = variant_ids

        def write_root_link_pose_to_sim(self, pose: torch.Tensor, env_ids: torch.Tensor) -> None:
            poses[env_ids] = pose

        def write_root_com_velocity_to_sim(self, velocity: torch.Tensor, env_ids: torch.Tensor) -> None:
            velocities[env_ids] = velocity

    held_asset = Asset()
    board_pose = poses.clone()
    fixture_pose = poses.clone()
    fixture_pose[:, 2] = 0.05

    def fixed_support(pose):
        return SimpleNamespace(
            data=SimpleNamespace(
                root_link_pose_w=SimpleNamespace(torch=pose),
                root_com_vel_w=SimpleNamespace(torch=torch.zeros_like(velocities)),
            ),
            write_root_link_pose_to_sim=lambda updated, env_ids: pose.index_copy_(0, env_ids, updated),
            write_root_com_velocity_to_sim=lambda velocity, env_ids: None,
        )

    board = fixed_support(board_pose)
    fixture = fixed_support(fixture_pose)

    def drop(_env, env_ids: torch.Tensor) -> None:
        ids = held_asset.mesh_variant_ids.torch[env_ids].float()
        poses[env_ids, 0] = _env.scene.env_origins[env_ids, 0] + ids
        poses[env_ids, 2] = 0.05

    class Scene(dict):
        _articulations = {}
        _rigid_objects = {"held_asset": held_asset, "nistboard": board, "fixed_asset": fixture}
        env_origins = torch.zeros((4, 3))
        env_origins[:, 0] = torch.arange(4, dtype=torch.float32)

        def update(self, dt: float) -> None:
            pass

    class Sim:
        physics_manager = SimpleNamespace(handles_decimation=lambda: True)
        steps = 0

        def step(self, render: bool) -> None:
            self.steps += 1
            torch.testing.assert_close(board_pose[:, 2], torch.zeros(4))
            torch.testing.assert_close(fixture_pose[:, 2], torch.full((4,), 0.05))
            poses[:, 2] -= 0.01

    env = SimpleNamespace(
        num_envs=4,
        device="cpu",
        scene=Scene(held_asset=held_asset, nistboard=board, fixed_asset=fixture),
        sim=Sim(),
        cfg=SimpleNamespace(decimation=4),
        step_dt=0.04,
    )
    reset = FrankaFactoryStateTeacherEnvCfg().events.reset_strategies.params["reset_term"]
    start_pick = reset.params["terms"]["reset_strategies"].params["terms"]["start_pick"]
    pickup = start_pick.params["terms"]["reset_held_asset"]
    cfg = pickup.replace(
        params={
            **pickup.params,
            "drop_term": EventTermCfg(func=drop, mode="reset"),
            "num_steps": 2,
        },
    )

    held_asset.mesh_variant_ids.torch[:] = torch.tensor([1, 0, 1, 0])
    original_poses = poses.clone()
    original_velocities = velocities.clone()
    original_variants = held_asset.mesh_variant_ids.torch.clone()
    monkeypatch.setattr(factory_events.reset_state, "get_reset_state", lambda *args, **kwargs: torch.empty(0))

    def restore(*args, **kwargs) -> None:
        poses.copy_(original_poses)
        velocities.copy_(original_velocities)
        held_asset.mesh_variant_ids.torch.copy_(original_variants)

    monkeypatch.setattr(factory_events.reset_state, "set_reset_state", restore)
    term = factory_events.sample_settled_asset_pose(cfg, env)
    term(env, torch.tensor([0, 2]), **cfg.params)

    assert env.sim.steps == 2
    torch.testing.assert_close(held_asset.mesh_variant_ids.torch, original_variants)
    torch.testing.assert_close(poses[[1, 3]], original_poses[[1, 3]])
    torch.testing.assert_close(poses[[0, 2], 0] - env.scene.env_origins[[0, 2], 0], torch.ones(2))
    torch.testing.assert_close(poses[[0, 2], 2], torch.full((2,), 0.03))
    torch.testing.assert_close(velocities[[0, 2]], torch.zeros((2, 6)))
    torch.testing.assert_close(velocities[[1, 3]], original_velocities[[1, 3]])

    held_asset.mesh_variant_ids.torch[:] = torch.tensor([0, 1, 0, 1])
    term(env, torch.arange(4), **cfg.params)
    assert env.sim.steps == 2
    torch.testing.assert_close(poses[:, 0] - env.scene.env_origins[:, 0], torch.tensor([0.0, 1.0, 0.0, 1.0]))
    torch.testing.assert_close(poses[:, 2], torch.full((4,), 0.03))
    torch.testing.assert_close(velocities, torch.zeros_like(velocities))


def test_reset_table_tiles_the_label_asset_grid() -> None:
    """Keep enough production states to cover every reset-label and asset cell."""
    reset_choice = VARIANT_ACCUMULATOR_RESET.params["reset_term"].params["terms"]["reset_strategies"]
    start_pick = reset_choice.params["terms"]["start_pick"]
    num_cells = len(reset_choice.params["terms"]) * len(ASSEMBLY_VARIANTS)
    assert VARIANT_ACCUMULATOR_RESET.params["state_table_size"] >= num_cells
    assert set(reset_choice.params) == {"terms"}
    assert "settling_term" not in VARIANT_ACCUMULATOR_RESET.params
    assert start_pick.params["terms"]["reset_held_asset"].func is factory_events.sample_settled_asset_pose
    assert not {
        "state_tag_names_bind",
        "state_tag_indices_bind",
        "state_tag_weight_bind",
    }.intersection(VARIANT_ACCUMULATOR_RESET.params)


def test_accumulator_starts_without_an_assigned_slot() -> None:
    """Do not record the first reset as a failure against slot zero."""
    cfg = SimpleNamespace(
        params={
            "acceptance_conditions": {},
            "reset_assets": [],
            "state_table_size": 1,
            "sampling": SamplerCfg(strategies=[UniformSamplingStrategyCfg()]),
            "success_monitor_cfg": SuccessMonitorCfg(),
        }
    )
    env = SimpleNamespace(
        num_envs=4,
        device="cpu",
        scene=SimpleNamespace(_articulations={}, _rigid_objects={}),
    )
    accumulator = variant_reset_accumulator(cfg, env)
    assert torch.all(accumulator.sampled_slots == -1)


def test_accumulator_soft_balances_and_removes_precollection_terms(monkeypatch) -> None:
    """Bias collection toward sparse cells, then discard the one-shot term tree."""

    class Variants:
        variant_names = ("asset_a", "asset_b")
        variant_ids = torch.zeros(1, dtype=torch.int32)

        def prepare(self, variant_ids: torch.Tensor) -> None:
            self.variant_ids.copy_(variant_ids)

    class Reset:
        def __init__(self, choice: PreparedTermChoice):
            self.terms = {"reset_strategies": SimpleNamespace(func=choice)}
            self.is_valid = torch.ones(1, dtype=torch.bool)

        def __call__(self, env, env_ids: torch.Tensor) -> None:
            pass

    variants = Variants()
    choice = PreparedTermChoice.__new__(PreparedTermChoice)
    choice.term_samples = torch.zeros(1, dtype=torch.long)
    choice._next_samples = torch.zeros(1, dtype=torch.long)
    choice.term_partitions = {"start_pick": SimpleNamespace()}
    reset_term = SimpleNamespace(func=Reset(choice), params={})
    env = SimpleNamespace(
        num_envs=1,
        device="cpu",
        event_manager=SimpleNamespace(get_term_cfg=lambda name: SimpleNamespace(func=variants)),
    )
    accumulator = variant_reset_accumulator.__new__(variant_reset_accumulator)
    accumulator._variant_context_name = "assembly_variants"
    accumulator._tag_term_name = "reset_strategies"
    accumulator._state_target_size = 3
    accumulator.cfg = SimpleNamespace(params={"reset_term": reset_term})
    accumulator.acceptance_conditions = {}
    accumulator.reset_assets = []
    accumulator.state_tag_names = []
    accumulator.variant_names = ()
    accumulator.state_data = torch.zeros((3, 1))
    accumulator.state_cell_indices = torch.full((3,), -1, dtype=torch.long)
    accumulator.precollecting_phase = True

    planned_cells = iter((0, 1, 0))
    sampling_weights = []

    def sample(weights: torch.Tensor, num_samples: int, replacement: bool) -> torch.Tensor:
        assert num_samples == 1
        assert replacement
        sampling_weights.append(weights.clone())
        return torch.tensor([next(planned_cells)])

    monkeypatch.setattr(torch, "multinomial", sample)
    monkeypatch.setattr(reset_state, "get_reset_state", lambda *args, **kwargs: torch.ones((1, 1)))
    accumulator._precollect(env, reset_term)

    torch.testing.assert_close(sampling_weights[0], torch.ones(2))
    assert 0.0 < sampling_weights[1][0] < sampling_weights[1][1]
    assert "reset_term" not in accumulator.cfg.params
    assert inspect.signature(variant_reset_accumulator.__call__).parameters["reset_term"].default is None
    assert not hasattr(PreparedTermChoice, "release_temporary_state")
    assert not hasattr(ChainedResetTerms, "release_temporary_state")
    assert not hasattr(factory_events.sample_settled_asset_pose, "release_temporary_state")
    assert not accumulator.precollecting_phase


@pytest.mark.parametrize("empty_margin", [False, True])
def test_accumulator_reports_adaptive_cell_probabilities(empty_margin: bool) -> None:
    """Report the effective curriculum distribution instead of flattening every grid cell."""
    accumulator = variant_reset_accumulator.__new__(variant_reset_accumulator)
    accumulator.state_cell_indices = torch.arange(6).repeat_interleave(4)
    if empty_margin:
        accumulator.state_cell_indices %= 3
        accumulator.state_cell_indices[accumulator.state_cell_indices == 2] = 0
    weights = torch.tensor([20.0, 1.0, 1.0, 1.0] * 6)
    weights[4:8] = 1.0
    probabilities = weights / weights.sum()
    sampled: dict[str, torch.Tensor] = {}

    def sample(probs: torch.Tensor, count: int) -> torch.Tensor:
        sampled["probabilities"] = probs.clone()
        return torch.multinomial(probs, count, replacement=True)

    accumulator._sampler = SimpleNamespace(
        probabilities=lambda: probabilities,
        sample=sample,
    )
    accumulator.precollecting_phase = False
    accumulator._requested_reset_assets = []
    accumulator.reset_assets = []
    accumulator.state_data = torch.empty((24, 0))
    accumulator.sampled_slots = torch.full((8,), -1, dtype=torch.long)
    accumulator.sampled_cells = torch.full_like(accumulator.sampled_slots, -1)
    accumulator._num_cells = 6
    accumulator._num_variants = 3
    accumulator.state_tag_names = ["reset_a", "reset_b"]
    accumulator.variant_names = ("asset_a", "asset_b", "asset_c")
    accumulator.cell_success_rate = torch.empty((2, 3))
    accumulator.cell_probabilities = torch.empty((2, 3))
    accumulator.success_monitor = SimpleNamespace(
        success_buf=torch.zeros((24, 1)),
        success_size=torch.zeros(24, dtype=torch.long),
        get_mean_success_rate=lambda: 0.0,
    )
    env = SimpleNamespace(
        num_envs=8,
        device="cpu",
        scene=SimpleNamespace(_articulations={}, _rigid_objects={}),
        termination_manager=SimpleNamespace(
            get_term_cfg=lambda _: SimpleNamespace(func=SimpleNamespace(is_success=torch.zeros(8, dtype=torch.bool)))
        ),
        extras={},
    )

    torch.manual_seed(7)
    accumulator(
        env,
        torch.arange(8),
        None,
        [],
        {},
        24,
        SuccessMonitorCfg(),
        SamplerCfg(),
        report=True,
    )

    expected = torch.zeros(6).scatter_add_(0, accumulator.state_cell_indices, sampled["probabilities"]).view(2, 3)
    actual = env.extras["heatmap"]["Metrics/ResetProbs"]["values"]
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(sampled["probabilities"][0] / sampled["probabilities"][1], torch.tensor(20.0))
    assert not torch.allclose(actual, torch.full_like(actual, 1.0 / 6))
    expected_rows = torch.tensor([1.0, 0.0]) if empty_margin else torch.full((2,), 1.0 / 2)
    expected_columns = torch.tensor([0.5, 0.5, 0.0]) if empty_margin else torch.full((3,), 1.0 / 3)
    torch.testing.assert_close(actual.sum(dim=1), expected_rows, atol=2e-4, rtol=0.0)
    torch.testing.assert_close(actual.sum(dim=0), expected_columns)


def test_accumulator_success_grid_pools_outcomes_by_label_and_asset() -> None:
    """Compute each grid cell from the episodes actually measured in that cell."""
    accumulator = variant_reset_accumulator.__new__(variant_reset_accumulator)
    accumulator.state_cell_indices = torch.tensor([0, 0, 1, 2, 3, 3])
    accumulator._num_cells = 4
    accumulator.cell_success_rate = torch.empty((2, 2))
    accumulator.success_monitor = SimpleNamespace(
        success_buf=torch.tensor(
            [
                [1.0, 1.0, 0.0],
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ]
        ),
        success_size=torch.tensor([3, 1, 1, 0, 2, 2]),
    )

    accumulator._update_cell_success_rate()

    torch.testing.assert_close(accumulator.cell_success_rate[0], torch.tensor([0.5, 1.0]))
    assert torch.isnan(accumulator.cell_success_rate[1, 0])
    torch.testing.assert_close(accumulator.cell_success_rate[1, 1], torch.tensor(0.25))


def test_accumulator_success_monitor_tracks_every_state_slot() -> None:
    """Give every stored pose an independent curriculum history."""

    class Monitor:
        def __init__(self, cfg, num_partitions: int, partition_size: int, device: str):
            self.partition_size = partition_size
            self.success_rate = torch.zeros(num_partitions * partition_size, device=device)

    accumulator = variant_reset_accumulator.__new__(variant_reset_accumulator)
    accumulator.precollecting_phase = False
    accumulator._requested_reset_assets = []
    accumulator.reset_assets = []
    accumulator.state_data = torch.empty((24, 0))
    accumulator.sampled_slots = torch.full((8,), -1, dtype=torch.long)
    accumulator.success_monitor = None
    accumulator._success_monitor_cfg = SimpleNamespace(class_type=Monitor)
    env = SimpleNamespace(
        device="cpu",
        termination_manager=SimpleNamespace(get_term_cfg=lambda _: SimpleNamespace(func=SimpleNamespace())),
    )

    accumulator(env, torch.empty(0, dtype=torch.long), [], {}, 24, SuccessMonitorCfg(), SamplerCfg())

    assert accumulator.success_monitor.partition_size == 24
    assert accumulator.monitor_success_rate is accumulator.success_monitor.success_rate
    assert "synchronize" not in variant_reset_accumulator.__dict__


def test_accumulator_exposes_only_the_requested_metric_schema() -> None:
    """Keep reset reporting to two grids and one scalar curve."""
    source = inspect.getsource(variant_reset_accumulator.__call__)
    metrics = set(re.findall(r"Metrics/[A-Za-z_/]+", source))
    assert metrics == {"Metrics/ResetSuccessRate", "Metrics/ResetProbs", "Metrics/success_rate"}


@pytest.mark.kitless
def test_training_composition_keeps_state_and_backend_independent_of_vision():
    """Controller-aware state recipes stay independent of vision; backends cannot depend on task recipes."""
    import ast
    import subprocess
    import sys
    import textwrap

    import isaaclab_newton

    from pxr import Usd

    from isaaclab.actuators import ActuatorBaseCfg
    from isaaclab.assets import ArticulationCfg

    import isaaclab_tasks.contrib.nist as nist
    from isaaclab_tasks.contrib.nist import factory_assets_cfg, factory_presets
    from isaaclab_tasks.contrib.nist.config import franka_factory_cfg
    from isaaclab_tasks.contrib.nist.robots import (
        flexiv_nominal_cfg,
        flexiv_nov19_calibrated_cfg,
        franka_libfranka_actuator,
        franka_nominal_cfg,
        franka_s002_calibrated_cfg,
    )

    assert not hasattr(franka_libfranka_actuator, "FrankaLibfrankaModelCfg")
    assert not hasattr(franka_nominal_cfg, "FRANKA_NOMINAL_REPLAY_CFG")
    assert not hasattr(franka_s002_calibrated_cfg, "FRANKA_S002_CALIBRATED_CFG")
    assert isinstance(franka_s002_calibrated_cfg.FRANKA_PANDA_CALIBRATED_CFG, ArticulationCfg)
    assert isinstance(franka_s002_calibrated_cfg.FRANKA_CALIBRATED_ACTUATORS_CFG["panda_arm"], ActuatorBaseCfg)
    task_root = Path(nist.__file__).parent
    robot_root = task_root / "robots"
    assert isinstance(flexiv_nominal_cfg.FLEXIV_RIZON4S_GN01_CFG, ArticulationCfg)
    assert isinstance(flexiv_nov19_calibrated_cfg.FLEXIV_RIZON4S_CALIBRATED_CFG, ArticulationCfg)
    assert isinstance(flexiv_nov19_calibrated_cfg.FLEXIV_CALIBRATED_ACTUATORS_CFG["arm"], ActuatorBaseCfg)
    for filename in (
        "franka_nominal_cfg.py",
        "franka_s002_calibrated_cfg.py",
        "franka_libfranka_actuator.py",
        "flexiv_nominal_cfg.py",
        "flexiv_nov19_calibrated_cfg.py",
        "flexiv_srl_actuator.py",
    ):
        module = robot_root / filename
        assert module.is_file()
        for node in ast.walk(ast.parse(module.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert "scripts" not in (node.module or "").split(".")
                assert "factory_assets_cfg" not in (node.module or "").split(".")
    # Fitted dynamics have one Python owner beside Franka, without an assets-package consumer.
    assets_package = task_root.parents[4] / "source/isaaclab_assets"
    assert not (assets_package / "isaaclab_assets/robots/flexiv_sysid.py").exists()
    assert not (assets_package / "isaaclab_assets/robots/data/flexiv").exists()
    assert not (assets_package / "test/test_flexiv_sysid.py").exists()
    flexiv_stage = Usd.Stage.Open(flexiv_nominal_cfg.FLEXIV_RIZON4S_GN01_CFG.spawn.usd_path)
    assert not any(
        attr.GetName().startswith("sysid:") for prim in flexiv_stage.Traverse() for attr in prim.GetAttributes()
    )
    for filename, symbol in (
        ("franka_s002_calibrated_cfg.py", "FRANKA_CALIBRATED_ACTUATORS_CFG"),
        ("flexiv_nov19_calibrated_cfg.py", "FLEXIV_CALIBRATED_ACTUATORS_CFG"),
    ):
        calibrated_tree = ast.parse((robot_root / filename).read_text())
        actuators = next(
            node.value
            for node in calibrated_tree.body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == symbol for target in node.targets)
        )
        # Calibrated settings are declared directly, without spreads or replacement chains.
        assert isinstance(actuators, ast.Dict) and all(key is not None for key in actuators.keys)
        assert all(isinstance(value, ast.Call) and isinstance(value.func, ast.Name) for value in actuators.values)
    for name in (
        "FRANKA_ACTUATORS_CFG",
        "FRANKA_DEFAULT_STATE_CFG",
        "FRANKA_PANDA_NEWTON_CFG",
        "FRANKA_PANDA_PHYSX_CFG",
    ):
        assert not hasattr(factory_assets_cfg, name)
    assert not (task_root.parents[4] / "scripts/sysid/franka_s002_calibrated.json").exists()
    assert franka_factory_cfg.RobotActionsCfg.__module__ == franka_factory_cfg.__name__
    assert not hasattr(factory_presets, "RobotActionsCfg")
    assert not hasattr(franka_factory_cfg, "FrankaRateLimitedActionsCfg")
    # Controller-aware recipes have an explicit owner; extend the existing test suites.
    assert (task_root / "factory_controller_aware_env_cfg.py").is_file()
    assert not (task_root / "factory_state_env_cfg.py").exists()
    for filename in ("test_factory_state_env.py", "test_factory_state_policy.py"):
        assert not Path(__file__).with_name(filename).exists()
    # State and camera variants share one composition root, including the camera-free recipe.
    assert not (task_root / "config" / "franka_factory_training_env_cfg.py").exists()
    assert not (task_root / "foveated").exists()
    # Exploration presets belong to the normal runners, without optional sweep registrations.
    assert not (task_root / "config" / "ppo_sweep.py").exists()
    renderer_root = Path(isaaclab_newton.__file__).parent / "renderers"
    assert not (renderer_root / "newton_variant_warp_renderer.py").exists()
    renderer = renderer_root / "newton_warp_renderer.py"
    for node in ast.walk(ast.parse(renderer.read_text())):
        if isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("isaaclab_tasks")
        elif isinstance(node, ast.Import):
            assert not any(alias.name.startswith("isaaclab_tasks") for alias in node.names)

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent("""
            import importlib.abc
            import sys

            class NoPerception(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if fullname == "isaaclab_tasks.contrib.nist.config.agents.state_policy":
                        raise AssertionError(f"Environment recipe imported the optional policy: {fullname}")
                    if fullname.split(".")[0] in {"isaaceye", "fovi"}:
                        raise AssertionError(f"State training imported perception: {fullname}")

            sys.meta_path.insert(0, NoPerception())
            from isaaclab_tasks.utils import resolve_task_config

            env, agent = resolve_task_config(
                "IsaacContrib-Factory-ControllerAware-Franka", "rsl_rl_cfg_entry_point", overrides=[]
            )
            assert agent.actor.distribution_cfg.std_type == "scalar"
            assert not hasattr(env.observations, "vision")
            state_env, state_agent = resolve_task_config(
                "IsaacContrib-Factory-ControllerAware-Franka",
                "rsl_rl_cfg_entry_point", overrides=["presets=state_dependent_std"]
            )
            distribution = state_agent.actor.distribution_cfg
            assert distribution.class_name == "HeteroscedasticGaussianDistribution"
            assert distribution.init_std == agent.actor.distribution_cfg.init_std == 1.0
            assert distribution.std_type == "log" and distribution.std_range == (0.05, 2.0)
            assert state_env.to_dict() == env.to_dict()
            state_agent.actor.distribution_cfg = agent.actor.distribution_cfg
            assert state_agent.to_dict() == agent.to_dict()
        """),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
