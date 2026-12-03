# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the homogeneous Factory assembly catalog."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
import warp as wp
from rsl_rl.modules import commit_normalization
from scipy.spatial.transform import Rotation
from tensordict import TensorDict

import isaaclab.utils.math as math_utils
from isaaclab.managers import EventTermCfg, ManagerTermBase, ObservationTermCfg, SceneEntityCfg

import isaaclab_tasks  # noqa: F401
import isaaclab_tasks.contrib.nist.assembly_variants as factory_variants
import isaaclab_tasks.contrib.nist.mdp.observations as factory_observations
import isaaclab_tasks.contrib.nist.mdp.variant_events as factory_events
import isaaclab_tasks.contrib.nist.utils.collision_analyzer as factory_collision_analyzer
import isaaclab_tasks.contrib.nist.utils.mesh_ops as factory_mesh_ops
import isaaclab_tasks.contrib.nist.utils.rigid_object_hasher as factory_rigid_object_hasher
from isaaclab_tasks.contrib.nist.assembly_keypoints import SymmetryOffsets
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
from isaaclab_tasks.contrib.nist.utils.sdf import (
    ColliderTransform,
    pack_collider_transforms,
    query_collider_sdf,
    update_articulated_collider_transforms,
)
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


def _variant_context(ids: torch.Tensor | None = None) -> tuple[AssemblyVariantContext, _MeshAsset, _MeshAsset]:
    ids = torch.arange(len(ASSEMBLY_VARIANTS), dtype=torch.int32) if ids is None else ids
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
def test_symmetric_insertion_uses_equivalent_keypoints_and_shared_success() -> None:
    """Check both nut faces, seating limits and discrete peg yaw in real variant frames."""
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

    # Independent collision face heights and legacy-depth target planes [m], ordered M8/M12/M16.
    lower = torch.tensor([0.009338, 0.012987, 0.012656])
    upper = torch.tensor([0.015842, 0.023012, 0.025656])
    plane = torch.tensor([0.018038, 0.021787, 0.024656])
    bolt_xy = torch.tensor([[-0.0000165, 0.000082], [-0.000017, 0.0001135], [0.0, 0.0]])
    nut_xy = torch.tensor([[-0.0000155, 0.0000825], [-0.000014, 0.0001165], [0.0, 0.0]])
    for flipped in (False, True):
        phases = torch.deg2rad(torch.tensor([251.5, 82.9, 57.3] if flipped else [-19.0, -7.5, -3.0]))
        for gap, lateral, tilt, expected in (
            (0.0, 0.0, 0.0, True),
            (0.00099, 0.00049, 0.024, True),
            (-0.00049, 0.0, 0.0, True),
            (0.00101, 0.0, 0.0, False),
            (-0.00051, 0.0, 0.0, False),
            (0.0, 0.00051, 0.0, False),
            (0.0, 0.0, 0.026, False),
            (0.0, 0.0, 0.0, True),
        ):
            local_pos = torch.zeros(count, 3)
            local_quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(count, 1)
            local_quat[:3] = math_utils.quat_from_euler_xyz(
                torch.full((3,), (np.pi if flipped else 0.0) + tilt), torch.zeros(3), phases
            )
            face = torch.stack((torch.full((3,), lateral), torch.zeros(3), plane + gap), -1)
            face[:, :2] += bolt_xy
            offset = torch.cat((nut_xy, (upper if flipped else lower)[:, None]), dim=-1)
            local_pos[:3] = face - math_utils.quat_apply(local_quat[:3], offset)
            position, rotation = math_utils.combine_frame_transforms(fixed_pos, fixed_quat, local_pos, local_quat)
            held_pos.copy_(position)
            held_quat.copy_(rotation)
            progress(env, **cfg.params)
            torch.testing.assert_close(success_termination(env)[:3], torch.full((3,), expected))
            torch.testing.assert_close(success_reward(env).bool(), progress.is_success)
            torch.testing.assert_close(env.extras["successes"], progress.is_success)
            torch.testing.assert_close(progress.z_distance[:3], torch.full((3,), gap), atol=1e-7, rtol=0.0)
            torch.testing.assert_close(progress.xy_distance[:3], torch.full((3,), lateral), atol=1e-7, rtol=0.0)
        # The validated baseline ignores nut yaw for success while keeping it observable.
        wrong_phase = math_utils.quat_from_euler_xyz(
            torch.full((3,), np.pi if flipped else 0.0), torch.zeros(3), phases + 0.1
        )
        held_quat[:3] = math_utils.quat_mul(fixed_quat[:3], wrong_phase)
        progress(env, **cfg.params)
        assert progress.is_success[:3].all()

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
    assert context._keypoint_tables["held_align"][1][:3].tolist() == [2, 2, 2]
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
    for gear_id, teeth in zip(range(3, 6), (20, 40, 60), strict=True):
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

    # The bayonet must start a quarter-turn away from its seated heading.
    bnc_env = torch.tensor([bnc_id])
    for yaw_deg, expected_deg in ((0.0, 90.0), (90.0, 0.0), (95.0, 5.0), (270.0, 0.0)):
        yaw = torch.deg2rad(torch.tensor([yaw_deg]))
        twist = math_utils.quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)
        held_quat[bnc_env] = math_utils.quat_mul(assembled_quat[bnc_env], twist)
        assert torch.rad2deg(context.held_entry_yaw_error(bnc_env)).item() == pytest.approx(expected_deg, abs=0.002)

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
    """Build only the fixed and held assets from the same 19-entry catalog."""
    scene = FactoryVariantSceneCfg()
    assert not {"small_gear", "medium_gear", "large_gear"}.intersection(vars(scene))
    assert len(ASSEMBLY_VARIANTS) == 19
    assert "nut_thread_m4" not in ASSEMBLY_VARIANT_NAMES
    assert len(set(ASSEMBLY_VARIANT_NAMES)) == len(ASSEMBLY_VARIANTS)
    assert set(ASSEMBLY_VARIANT_NAMES).issuperset({"gear_mesh_small", "gear_mesh_medium", "gear_mesh_large"})
    assert not scene.fixed_asset.spawn.static
    assert not scene.held_asset.spawn.static
    assert scene.held_asset.mesh_variant_inertia_diagonal_offset == 1.0e-5

    fixed_paths = [cfg.usd_path for cfg in scene.fixed_asset.spawn.assets_cfg]
    held_paths = [cfg.usd_path for cfg in scene.held_asset.spawn.assets_cfg]
    assert fixed_paths == [variant.fixed_asset.spawn.usd_path for variant in ASSEMBLY_VARIANTS]
    assert held_paths == [variant.held_asset.spawn.usd_path for variant in ASSEMBLY_VARIANTS]


@pytest.mark.kitless
def test_contact_force_limit_tracks_board_holes_and_reset_asset_changes() -> None:
    """Allow 150 N for board holes and 50 N for other assemblies, including after asset switches."""
    from isaaclab_tasks.contrib.nist.factory_env_cfg import FactoryTerminationsCfg
    from isaaclab_tasks.contrib.nist.factory_scenes_cfg import FactorySceneCfg
    from isaaclab_tasks.utils import resolve_presets, resolve_task_config

    cfg, _ = resolve_task_config("IsaacContrib-Factory-State-Heteroscedastic-Franka", None, overrides=[])
    assert cfg.scene.assembly_contact.filter_prim_paths_expr == [
        cfg.scene.fixed_asset.prim_path,
        cfg.scene.nistboard.prim_path,
    ]
    count = len(ASSEMBLY_VARIANTS)
    fixed = _MeshAsset(torch.arange(count, dtype=torch.int32))
    forces = torch.zeros(count, 1, 2, 3)
    sensor = SimpleNamespace(data=SimpleNamespace(force_matrix_w=SimpleNamespace(torch=forces)))
    env = SimpleNamespace(device="cpu", num_envs=count, scene={"fixed_asset": fixed, "assembly_contact": sensor})
    term_cfg = cfg.terminations.assembly_contact_force
    term = term_cfg.func(term_cfg, env)
    board_ids = [
        ASSEMBLY_VARIANT_NAMES.index(f"{kind}_insert_{size}mm") for kind in ("rod", "peg") for size in (4, 8, 12, 16)
    ]
    expected = torch.ones(count, dtype=torch.bool)
    expected[board_ids] = False

    # An 89 N board impact ends a nut/connector episode, but no longer ends rod/peg episodes.
    forces[:, 0, 1, 2] = 89.0
    torch.testing.assert_close(term(env, **term_cfg.params), expected)
    fixed.mesh_variant_ids.torch.copy_(torch.arange(count - 1, -1, -1, dtype=torch.int32))
    torch.testing.assert_close(term(env, **term_cfg.params), expected.flip(0))
    fixed.mesh_variant_ids.torch.copy_(torch.arange(count, dtype=torch.int32))

    # Both filtered bodies use the active assembly's limit; equality does not terminate.
    for channel, magnitude, result in (
        (0, 50.0, torch.zeros_like(expected)),
        (1, 150.0, expected),
        (0, 150.1, torch.ones_like(expected)),
    ):
        forces.zero_()
        forces[:, 0, channel, 2] = magnitude
        torch.testing.assert_close(term(env, **term_cfg.params), result)

    # Static presets share the same rule without a mesh-variant bank.
    forces.zero_()
    forces[:, 0, 1, 2] = 89.0
    for name, terminated in (
        ("rod_insert_16mm", False),
        ("peg_insert_4mm", False),
        ("nut_thread_m8", True),
        ("bnc", True),
    ):
        scene = resolve_presets(FactorySceneCfg(), selected=(name,))
        assert scene.nistboard.prim_path in scene.assembly_contact.filter_prim_paths_expr
        term_cfg = resolve_presets(FactoryTerminationsCfg(), selected=(name,)).assembly_contact_force
        term = term_cfg.func(term_cfg, env)
        torch.testing.assert_close(term(env, **term_cfg.params), torch.full((count,), terminated))


def test_variant_configuration_has_one_owner() -> None:
    """Forbid restoring a package whose only purpose is selecting a config."""
    contrib_root = Path(__file__).parents[2] / "isaaclab_tasks" / "contrib"
    assert not (contrib_root / "nistv2").exists()
    sampling = contrib_root / "nist" / "utils" / "sampling"
    assert not (sampling / "impl").exists()
    assert not (sampling / "state_layout.py").exists()
    assert "grasp_keypoint" not in ASSEMBLY_VARIANTS[0].__dataclass_fields__
    # Select available assemblies in the catalog; do not add a second sampler exclusion list.
    assert "excluded_variants" not in inspect.signature(variant_reset_accumulator.__call__).parameters
    assert "excluded_variants" not in VARIANT_ACCUMULATOR_RESET.params
    source_root = contrib_root.parents[2]
    assert not (source_root / "isaaclab_newton" / "isaaclab_newton" / "physics" / "mjwarp_manager.py").exists()

    assert [path.relative_to(contrib_root).as_posix() for path in contrib_root.rglob("factory_variant_env_cfg.py")] == [
        "nist/factory_variant_env_cfg.py"
    ]

    # Keep small exploration definitions inline on actor fields, without module-level templates.
    for filename in ("rsl_rl_ppo_cfg.py", "rsl_rl_visual_cfg.py"):
        tree = ast.parse((contrib_root / "nist/config/agents" / filename).read_text())
        for node in tree.body:
            if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
                continue
            assert not (
                isinstance(node.value.func, ast.Attribute) and node.value.func.attr.endswith("GaussianDistributionCfg")
            ), "Declare Gaussian settings directly in the actor configuration."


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

    resets = variant.events.reset_strategies.params["reset_term"].params["terms"]["reset_strategies"].params["terms"]
    recovery = resets["start_near_assembled"].params["terms"]
    grasped = resets["grasped_near_assembled"].params["terms"]
    # Recovery retains loose grasps and misalignment on both sides of the entry.
    recovery_pose = recovery["reset_held_asset"].params
    assert recovery_pose["assembly_fraction_range"][0] < 1.0 < recovery_pose["assembly_fraction_range"][1]
    assert not recovery_pose.get("align_entry_yaw", False)
    assert recovery_pose["pose_noise"].yaw[0] < 0.0 < recovery_pose["pose_noise"].yaw[1]
    assert recovery["grasp_held_asset"].params.get("flexible_angle", True)
    assert not any(term.func is factory_events.settle_variant_grasp for term in recovery.values())
    # Stable grasps have a separate bank label and alone require the physical hold check.
    assert grasped["reset_held_asset"].params["assembly_fraction_range"][0] >= 1.0
    assert grasped["reset_held_asset"].params["align_entry_yaw"]
    assert not grasped["grasp_held_asset"].params["flexible_angle"]
    assert any(term.func is factory_events.settle_variant_grasp for term in grasped.values())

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
    from isaaclab_tasks.utils import resolve_presets

    observations = resolve_presets(FactoryVariantObservationsCfg())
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
    from isaaclab_tasks.utils import resolve_presets

    observations = FactoryVariantObservationsCfg()
    runner = resolve_presets(FactoryVariantPPORunnerCfg())

    assert not hasattr(observations.policy, "scene_point_cloud")
    assert observations.perception.scene_point_cloud.func is scene_point_cloud_b
    assert runner.obs_groups == {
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
    assert runner.algorithm.num_mini_batches == 4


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


@pytest.mark.parametrize("std_type,init_std,bounds", [("log", 1.0, (0.001, 2.0)), ("scalar", 0.1, (0.002, 0.5))])
def test_smooth_policy_std_initialization_and_recovery(std_type, init_std, bounds) -> None:
    """Both tails keep an effective gradient; initialization and Gaussian likelihood use the mapped std."""
    from isaaclab_tasks.contrib.nist.config.agents.models import SmoothHeteroscedasticGaussianDistribution

    distribution = SmoothHeteroscedasticGaussianDistribution(2, init_std, bounds, std_type)
    head = SimBaNetwork(3, distribution.input_dim, 8, num_blocks=0).double()
    distribution.init_mlp_weights(head)
    distribution.update(head(torch.randn(4, 3, dtype=torch.float64)))
    torch.testing.assert_close(distribution.std, torch.full((4, 2), init_std, dtype=torch.float64))
    raw = torch.tensor([-1000.0, -20.0, 0.0, 20.0, 1000.0], dtype=torch.float64).repeat(2, 1).T
    raw.requires_grad_()
    output = torch.stack((torch.zeros_like(raw), raw), dim=-2)
    distribution.update(output)
    before = distribution.std.detach().clone()
    assert torch.all((before > bounds[0]) & (before < bounds[1]))
    # Centered actions with positive advantage should narrow the distribution even past the old cutoff.
    loss = -distribution.log_prob(torch.zeros_like(raw)).sum()
    loss.backward()
    assert torch.isfinite(raw.grad).all() and (raw.grad > 0).all()
    optimizer = torch.optim.Adam([raw], lr=0.1)
    optimizer.step()
    distribution.update(torch.stack((torch.zeros_like(raw), raw), dim=-2))
    assert (distribution.std < before).all()
    torch.testing.assert_close(distribution.deterministic_output(output), torch.zeros_like(raw))
    with pytest.raises(ValueError, match="min < initial < max"):
        SmoothHeteroscedasticGaussianDistribution(2, bounds[1], bounds, std_type)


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
    from isaaclab_tasks.utils import resolve_task_config

    env_cfg, _ = resolve_task_config("IsaacContrib-Factory-Variant-Franka", None, overrides=[])
    reset = env_cfg.events.reset_strategies
    reset_choice = reset.params["reset_term"].params["terms"]["reset_strategies"]
    start_pick = reset_choice.params["terms"]["start_pick"]
    num_cells = len(reset_choice.params["terms"]) * len(ASSEMBLY_VARIANTS)
    assert reset.params["state_table_size"] >= num_cells
    assert reset.params["state_table_size"] == 8192
    assert reset.params["sampling"].eps == 1e-3
    conditions = reset.params["acceptance_conditions"]
    assert conditions["object_collision_free"].num_points == 16384
    assert conditions["robot_collision_free"].num_points == 8192
    assert conditions["robot_collision_free"].min_dist == 0.001
    robot_bodies = conditions["robot_collision_free"].asset_cfg.body_names
    assert robot_bodies == "panda_link[1-7]|panda_hand|panda_(left|right)finger"
    assert conditions["robot_board_collision_free"].num_points == 8192
    assert conditions["robot_board_collision_free"].asset_cfg.body_names is None
    assert set(reset_choice.params) == {"terms"}
    assert "settling_term" not in reset.params
    assert start_pick.params["terms"]["reset_held_asset"].func is factory_events.sample_settled_asset_pose
    assert not {
        "state_tag_names_bind",
        "state_tag_indices_bind",
        "state_tag_weight_bind",
    }.intersection(reset.params)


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


def test_accumulator_covers_cells_then_soft_balances_and_removes_precollection_terms(monkeypatch) -> None:
    """Fill each cell first, then bias collection toward sparse cells."""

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
    accumulator.num_modes = 1
    accumulator.prediction_std_weight = 0.0
    accumulator.state_probability = None
    accumulator._variant_context_name = "assembly_variants"
    accumulator._tag_term_name = "reset_strategies"
    accumulator._state_target_size = 4
    accumulator.cfg = SimpleNamespace(params={"reset_term": reset_term})
    accumulator.acceptance_conditions = {}
    accumulator.reset_assets = []
    accumulator.state_tag_names = []
    accumulator.variant_names = ()
    accumulator.state_data = torch.zeros((4, 1))
    accumulator.state_cell_indices = torch.full((4,), -1, dtype=torch.long)
    accumulator.precollecting_phase = True

    planned_cells = iter((0, 1))
    sampling_weights = []

    def sample(weights: torch.Tensor, num_samples: int, replacement: bool) -> torch.Tensor:
        assert num_samples == 1
        assert replacement
        sampling_weights.append(weights.clone())
        return torch.tensor([next(planned_cells)])

    monkeypatch.setattr(torch, "multinomial", sample)
    monkeypatch.setattr(reset_state, "get_reset_state", lambda *args, **kwargs: torch.ones((1, 1)))
    accumulator._precollect(env, reset_term)

    assert set(accumulator.state_cell_indices.tolist()) == {0, 1}
    torch.testing.assert_close(sampling_weights[0], torch.full((2,), 0.5))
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
    accumulator.num_modes = 1
    accumulator.prediction_std_weight = 0.0
    accumulator.state_probability = None
    accumulator.policy_std = None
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
    accumulator.sampled_modes = torch.zeros(8, dtype=torch.long)
    accumulator.sampled_cells = torch.full_like(accumulator.sampled_slots, -1)
    accumulator._num_cells = 6
    accumulator._num_variants = 3
    accumulator.state_tag_names = ["reset_a", "reset_b"]
    accumulator.variant_names = ("asset_a", "asset_b", "asset_c")
    accumulator.cell_probabilities = torch.empty((2, 3))
    accumulator.success_metric_names = ("Metrics/ResetSuccessRate",)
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


@pytest.mark.parametrize("mode", ["foveated", "depth", "guided"])
def test_accumulator_success_grid_pools_outcomes_by_label_and_asset(mode) -> None:
    """Keep controller histories separate, blank unmeasured cells, and weight measured bank states equally."""
    cfg = SimpleNamespace(
        params={
            "acceptance_conditions": {},
            "reset_assets": [],
            "state_table_size": 6,
            "sampling": SamplerCfg(),
            "success_monitor_cfg": SuccessMonitorCfg(),
            "report": True,
        }
    )
    if mode == "foveated":
        pytest.importorskip("isaaceye", reason="Foveated AlphaNIST requires the alphanist extra")
        from isaaclab_tasks.utils import resolve_task_config

        task, _ = resolve_task_config("IsaacEye-AlphaNIST-Foveated-Franka", None, overrides=[])
        cfg.params = {**task.events.reset_strategies.params, **cfg.params}
    guided = mode == "guided"
    env = SimpleNamespace(
        num_envs=1,
        device="cpu",
        extras={},
        scene=SimpleNamespace(_articulations={}, _rigid_objects={}),
        termination_manager=SimpleNamespace(get_term_cfg=lambda _: SimpleNamespace(func=SimpleNamespace())),
    )
    bank = variant_reset_accumulator(cfg, env)
    bank.precollecting_phase = False
    bank.state_cell_indices.copy_(torch.tensor([0, 0, 1, 2, 3, 3]))
    bank._num_cells = 4
    bank.cell_probabilities = torch.full((2, 2), 0.25)
    bank.state_tag_names = ["pick", "grasp"]
    bank.variant_names = ("peg", "nut")
    names = (
        ("Metrics/Visual_ResetSuccessRate", "Metrics/State_ResetBankSuccessRate")
        if guided
        else ("Metrics/Visual_ResetSuccessRate",)
    )
    if mode == "foveated":
        bank(env, torch.empty(0, dtype=torch.long), **cfg.params)
    else:
        bank.enable_prediction_sampling(names, 0.5)
    bank.success_monitor.success_update(
        torch.tensor([0, 0, 0, 1, 2, 4, 4, 5, 5]),
        torch.tensor([1, 1, 0, 0, 1, 1, 0, 0, 0]),
    )
    if guided:
        bank.success_monitor.success_update(torch.tensor([6, 8, 8, 9, 9]), torch.tensor([0, 1, 0, 1, 1]))
    bank(env, torch.empty(0, dtype=torch.long), **cfg.params)

    heatmaps = env.extras["heatmap"]
    assert set(heatmaps) == {"Metrics/ResetProbs", *names}
    assert set(env.extras["log"]) == {"Metrics/success_rate", *(f"{name}_Mean" for name in names)}
    visual = heatmaps["Metrics/Visual_ResetSuccessRate"]
    torch.testing.assert_close(visual["values"], torch.tensor([[0.5, 1.0], [torch.nan, 0.25]]), equal_nan=True)
    assert visual["x_labels"] == ("peg", "nut") and visual["y_labels"] == ("pick", "grasp")
    assert env.extras["log"]["Metrics/Visual_ResetSuccessRate_Mean"] == pytest.approx(13 / 30)
    if guided:
        state = heatmaps["Metrics/State_ResetBankSuccessRate"]
        torch.testing.assert_close(state["values"], torch.tensor([[0.0, 0.5], [1.0, torch.nan]]), equal_nan=True)
        assert env.extras["log"]["Metrics/State_ResetBankSuccessRate_Mean"] == pytest.approx(0.5)

    std = torch.tensor([0.2, 0.6, 0.8, 0.1])[:, None].expand(-1, 8).clone()
    std[:, 7] = 1.5
    bank.record_policy_std(torch.tensor([0, 0, 1, 2]), torch.zeros(4, dtype=torch.long), std)
    if guided:
        bank.record_policy_std(torch.tensor([0]), torch.tensor([1]), torch.full((1, 8), 1.7))
    bank(env, torch.empty(0, dtype=torch.long), **cfg.params)
    arm = env.extras["heatmap"]["Policy/Visual_ResetBankArmStd"]
    torch.testing.assert_close(arm["values"], torch.tensor([[0.6, 0.1], [torch.nan, torch.nan]]), equal_nan=True)
    assert arm["x_labels"] == ("peg", "nut") and arm["y_labels"] == ("pick", "grasp")
    assert env.extras["log"]["Policy/Visual_ResetBankArmStd_Mean"] == pytest.approx(1.3 / 3)
    assert env.extras["log"]["Policy/Visual_ResetBankGripperStd_Mean"] == pytest.approx(1.5)
    assert env.extras["log"]["Policy/Visual_ResetBankStd_Coverage"] == 0.5
    if guided:
        assert env.extras["log"]["Policy/State_ResetBankArmStd_Mean"] == pytest.approx(1.7)
    # Refresh replaces previous measurements; repeat sampling must not increase a slot's weight.
    bank.record_policy_std(torch.tensor([0]), torch.tensor([0]), torch.full((1, 8), 0.2))
    bank(env, torch.empty(0, dtype=torch.long), **cfg.params)
    assert env.extras["heatmap"]["Policy/Visual_ResetBankArmStd"]["values"][0, 0] == pytest.approx(0.5)


def test_accumulator_success_monitor_tracks_every_state_slot() -> None:
    """Give every stored pose an independent curriculum history."""

    class Monitor:
        def __init__(self, cfg, num_partitions: int, partition_size: int, device: str):
            self.partition_size = partition_size
            self.success_rate = torch.zeros(num_partitions * partition_size, device=device)

    accumulator = variant_reset_accumulator.__new__(variant_reset_accumulator)
    accumulator.num_modes = 1
    accumulator.prediction_std_weight = 0.0
    accumulator.state_probability = None
    accumulator.precollecting_phase = False
    accumulator._requested_reset_assets = []
    accumulator.reset_assets = []
    accumulator.state_data = torch.empty((24, 0))
    accumulator.sampled_slots = torch.full((8,), -1, dtype=torch.long)
    accumulator.sampled_modes = torch.zeros(8, dtype=torch.long)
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


@pytest.mark.kitless
def test_training_composition_keeps_state_and_backend_independent_of_vision():
    """Controller-aware state recipes stay independent of vision; backends cannot depend on task recipes."""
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
    assert (task_root / "config/flexiv_factory_cfg.py").is_file()
    # Shared MDP owns reset/observation/reward behavior; embodiment imports stay at the composition root.
    for filename in ("events.py", "variant_events.py", "observations.py", "rewards.py", "terminations.py"):
        for node in ast.walk(ast.parse((task_root / "mdp" / filename).read_text())):
            if isinstance(node, ast.ImportFrom):
                assert "flexiv" not in (node.module or "").lower()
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
    assert "panda_" not in (task_root / "factory_presets.py").read_text()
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
            assert agent.actor.distribution_cfg.class_name.endswith(":SmoothHeteroscedasticGaussianDistribution")
            assert agent.actor.distribution_cfg.std_type == "log"
            assert not hasattr(env.observations, "vision")
            scalar_env, scalar_agent = resolve_task_config(
                "IsaacContrib-Factory-ControllerAware-Franka",
                "rsl_rl_cfg_entry_point", overrides=["presets=scalar_std"]
            )
            distribution = scalar_agent.actor.distribution_cfg
            assert distribution.class_name == "GaussianDistribution"
            assert distribution.init_std == agent.actor.distribution_cfg.init_std == 1.0
            assert distribution.std_type == "scalar"
            assert scalar_env.to_dict() == env.to_dict()
        """),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_articulation_point_cloud_excludes_nested_rigid_bodies(monkeypatch) -> None:
    """Sample enabled collision surfaces owned by each link, excluding visual and descendant geometry."""
    from pxr import Usd, UsdGeom, UsdPhysics

    from isaaclab.sim.utils import use_stage

    stage = Usd.Stage.CreateInMemory()
    for path, size in (("/Robot/base", 0.1), ("/Robot/base/elbow", 0.2)):
        body = UsdGeom.Xform.Define(stage, path)
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        if path.endswith("elbow"):
            body.AddTranslateOp().Set((0.0, 0.0, 1.0))
        cube = UsdGeom.Cube.Define(stage, path + "/collision")
        cube.CreateSizeAttr(size)
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    visual = UsdGeom.Cube.Define(stage, "/Robot/base/disabled_visual")
    visual.CreateSizeAttr(100.0)
    UsdPhysics.CollisionAPI.Apply(visual.GetPrim()).CreateCollisionEnabledAttr(False)
    monkeypatch.setattr(factory_rigid_object_hasher, "HASH_STORE", {"warp_mesh_store": {}})
    with use_stage(stage):
        clouds = []
        for path in ("/Robot/base", "/Robot/base/elbow", "/Robot"):
            hasher = factory_rigid_object_hasher.RigidObjectHasher(1, path, compact_sources=True, source_paths=(path,))
            clouds.append(factory_mesh_ops.sample_object_point_cloud(1, 32, path, "cpu", hasher))
    assert clouds[0].abs().max() <= 0.05 + 1e-6
    assert clouds[1].abs().max() <= 0.1 + 1e-6
    assert clouds[2][..., 2].max() > 1.0

    # Empty tool frames must not abort full-robot checking or hide the elbow's collision.
    UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(stage, "/Robot/flange").GetPrim())
    obstacle_prim = UsdGeom.Cube.Define(stage, "/Obstacle")
    obstacle_prim.CreateSizeAttr(0.3)
    UsdPhysics.RigidBodyAPI.Apply(obstacle_prim.GetPrim())
    UsdPhysics.CollisionAPI.Apply(obstacle_prim.GetPrim())
    robot = SimpleNamespace(
        cfg=SimpleNamespace(prim_path="/Robot"),
        body_names=["base", "elbow", "flange"],
        data=SimpleNamespace(
            body_link_pos_w=wp.array([[[0, 0, 0], [0, 0, 1], [0, 0, 0]]], dtype=wp.vec3, device="cpu"),
            body_link_quat_w=wp.array([[[0, 0, 0, 1]] * 3], dtype=wp.quat, device="cpu"),
        ),
    )
    obstacle = SimpleNamespace(
        cfg=SimpleNamespace(prim_path="/Obstacle"),
        body_names=["Obstacle"],
        data=SimpleNamespace(
            root_pos_w=wp.array([[0, 0, 1]], dtype=wp.vec3, device="cpu"),
            root_quat_w=wp.array([[0, 0, 0, 1]], dtype=wp.quat, device="cpu"),
        ),
    )
    env = SimpleNamespace(num_envs=1, device="cpu", scene={"robot": robot, "obstacle": obstacle})
    monkeypatch.setattr(
        factory_rigid_object_hasher.SimulationContext, "instance", lambda: SimpleNamespace(get_clone_plan=lambda: None)
    )
    from isaaclab_tasks.contrib.nist.utils.collision_analyzer_cfg import CollisionAnalyzerCfg

    cfg = CollisionAnalyzerCfg(asset_cfg=SceneEntityCfg("robot"), obstacle_cfgs=[SceneEntityCfg("obstacle")])
    with use_stage(stage):
        analyzer = factory_collision_analyzer.CollisionAnalyzer(cfg, env)
        assert not analyzer(env, torch.tensor([0])).item()
        obstacle.data.root_pos_w.assign([[0, 0, 3]])
        assert analyzer(env, torch.tensor([0])).item()


@pytest.mark.kitless
def test_reset_assets_retain_full_arm_colliders_and_thick_board_support() -> None:
    """The shipped assets must protect every arm link and extend board collision down to the table."""
    from pxr import Usd, UsdPhysics

    from isaaclab_tasks.contrib.nist.factory_assets_cfg import NISTBOARD_CFG

    asset_dir = Path(factory_events.__file__).parent.parent / "assets"
    stage = Usd.Stage.Open(str(asset_dir / "FrankaEmika/franka_panda_alphanist.usda"))
    for index in range(8):
        body = next(prim for prim in stage.Traverse() if prim.GetName() == f"panda_link{index}")
        owned = []
        for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            owner = prim
            while owner != body and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
                owner = owner.GetParent()
            if owner == body and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
                owned.append(prim)
        assert owned, body.GetPath()

    board_stage = Usd.Stage.Open(NISTBOARD_CFG.spawn.usd_path)
    plate = board_stage.GetPrimAtPath("/nistboard/collisions/plate")
    points = torch.from_numpy(factory_mesh_ops.prim_to_warp_mesh(plate, device="cpu").points.numpy())
    world = math_utils.quat_apply(torch.tensor(NISTBOARD_CFG.init_state.rot).expand(len(points), -1), points)
    world += torch.tensor(NISTBOARD_CFG.init_state.pos)
    assert world[:, 2].max().item() == pytest.approx(0.0303, abs=1e-6)
    assert world[:, 2].min().item() <= -0.01 + 1e-6


@pytest.mark.parametrize("linked", [False, True])
def test_grasp_reset_fits_shifted_rotated_geometry_within_joint_limits(linked: bool) -> None:
    """A nominal diameter cannot clear a shifted part or its rotated wider face."""
    wrist = torch.tensor([[0.2, -0.1, 0.4, 0.0, 0.0, 0.0, 1.0]]).repeat(3, 1)
    grasp_offset = Offset(pos=(0.0, 0.0, 0.1), quat=(0.0, 1.0, 0.0, 0.0))
    grasp_pos, grasp_quat = grasp_offset.combine(wrist[:, :3], wrist[:, 3:])
    local_pos = torch.tensor([[0.0, 0.006, 0.0], [0.0, 0.0, 0.0], [0.0, 0.1, 0.0]])
    local_quat = math_utils.quat_from_euler_xyz(torch.zeros(3), torch.zeros(3), torch.tensor([0.0, np.pi / 2, 0.0]))
    position, rotation = math_utils.combine_frame_transforms(grasp_pos, grasp_quat, local_pos, local_quat)
    held = SimpleNamespace(
        data=SimpleNamespace(
            root_link_pos_w=SimpleNamespace(torch=position), root_link_quat_w=SimpleNamespace(torch=rotation)
        ),
        mesh_variant_ids=SimpleNamespace(torch=torch.zeros(3, dtype=torch.int32)),
    )
    written = []
    robot = SimpleNamespace(
        data=SimpleNamespace(
            body_link_pose_w=SimpleNamespace(torch=wrist[:, None]),
            joint_pos_limits=SimpleNamespace(torch=torch.tensor([0.0, 0.04]).expand(3, 2, 2)),
        ),
        write_joint_position_to_sim=lambda positions, joints, ids: written.append((positions.clone(), ids.clone())),
    )
    points = torch.cartesian_prod(
        torch.tensor([-0.01, 0.01]), torch.tensor([-0.002, 0.002]), torch.tensor([-0.015, 0.015])
    )
    # A narrow shaft crosses the pad window. Its wider end lies outside the window.
    points = torch.cat((points, torch.tensor([[0.004, -0.002, 0.0], [0.004, 0.002, 0.0]])))
    collision = SimpleNamespace(func=SimpleNamespace(asset=held, local_pts=points[None, None]))
    env = SimpleNamespace(device="cpu", scene={"robot": robot})
    ids = torch.tensor([2, 0, 1])
    cfg = SceneEntityCfg("robot", joint_ids=[0, 1], body_ids=[0])
    expected = torch.tensor([[0.04, 0.04], [0.0084, 0.0084], [0.0105, 0.0105]])
    kinematics = None
    if linked:
        from isaaclab_tasks.contrib.nist.assembly_keypoints import GN01

        kinematics = GN01.joint_kinematics
        # The negative mimic joints have reversed limits, rather than independent jaw positions.
        bounds = torch.tensor([[-0.155, 0.7854], [-0.7854, 0.155], *([[-0.155, 0.7854]] * 3), [-0.7854, 0.155]])
        robot.data.joint_pos_limits.torch = bounds.expand(3, 6, 2)
        cfg.joint_ids = list(range(6))
        expected = torch.tensor([0.05001227, 0.0084, 0.0105])
    for flexible in (False, True):
        factory_events.grasp_variant_held_asset(
            env, ids, cfg, collision, grasp_offset, flexible_angle=flexible, gripper_kinematics=kinematics
        )
        positions, written_ids = written[-1]
        torch.testing.assert_close(written_ids, ids)
        if linked:
            # Check in physical jaw coordinates, independently of the reset's inverse mapping.
            measured = 0.009 + 0.058 * positions[:, 0].sin()
            torch.testing.assert_close(positions[:, [1, 5]], -positions[:, [0, 0]])
            torch.testing.assert_close(positions[:, [2, 3, 4]], positions[:, [0, 0, 0]])
            assert torch.all(positions >= bounds[:, 0] - 1e-6)
            assert torch.all(positions <= bounds[:, 1] + 1e-6)
        else:
            measured = positions
            assert torch.all(positions <= 0.04)
        if flexible:
            assert torch.all(measured >= expected - 1e-6)
        else:
            torch.testing.assert_close(measured, expected, atol=1e-6, rtol=0)

    pad_window = ((-0.00875, 0.00875), (-0.0049, 0.0116))
    factory_events.grasp_variant_held_asset(
        env,
        ids,
        cfg,
        collision,
        grasp_offset,
        flexible_angle=False,
        pad_window_xz=pad_window,
        gripper_kinematics=kinematics,
    )
    pad_expected = expected.clone()
    pad_expected[2] = 0.0042
    positions = written[-1][0]
    measured = 0.009 + 0.058 * positions[:, 0].sin() if linked else positions
    torch.testing.assert_close(measured, pad_expected, atol=1e-6, rtol=0)

    empty_window = ((0.2, 0.3), (-0.0049, 0.0116))
    factory_events.grasp_variant_held_asset(
        env,
        ids,
        cfg,
        collision,
        grasp_offset,
        flexible_angle=False,
        pad_window_xz=empty_window,
        gripper_kinematics=kinematics,
    )
    positions = written[-1][0]
    measured = 0.009 + 0.058 * positions[:, 0].sin() if linked else positions
    torch.testing.assert_close(measured, expected, atol=1e-6, rtol=0)


@wp.kernel
def _query_reset_collider(
    mesh: wp.uint64,
    queries: wp.array(dtype=wp.vec3),
    root_pos: wp.vec3,
    root_mat: wp.mat33,
    colliders: wp.array(dtype=ColliderTransform),
    best: float,
    check_dist: bool,
    distances: wp.array(dtype=float),
):
    i = wp.tid()
    distances[i] = wp.min(
        best,
        query_collider_sdf(
            queries[i], root_pos, root_mat, wp.inverse(root_mat), colliders[0], mesh, 3.0, check_dist, best
        ),
    )


@pytest.mark.parametrize("authored_units", [1.0, 1000.0])
def test_collision_distance_pruning_preserves_scaled_and_moving_obstacles(authored_units: float) -> None:
    """Keep deep interior points and clearance distances when bounding boxes prune queries."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.CreateInMemory()
    cube = UsdGeom.Cube.Define(stage, "/Cube")
    cube.CreateSizeAttr(2.0 * authored_units)
    mesh = factory_mesh_ops.prim_to_warp_mesh(cube.GetPrim(), "cpu", relative_to_world=False)
    rel_mat = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float32)
    root_mat = np.array([[0, -0.5, 0], [2, 0, 0], [0, 0, 1.5]], dtype=np.float32) / authored_units
    root_pos = np.array([1, 2, -0.3], dtype=np.float32)
    rel_pos = np.array([0.4, -0.25, 0.1], dtype=np.float32) * authored_units
    center = np.array([1.125, 2.8, -0.15], dtype=np.float32)
    offsets = np.array(
        [[0, 0, 0], [0.49, 0, 0], [0.501, 0, 0], [0, 2.2, 0], [0, 0, 1.7], [1, 3, 0], [0, 1.5, 0]], dtype=np.float32
    )
    expected = np.array([-0.5, -0.01, 0.001, 0.2, 0.2, np.sqrt(1.25), -0.5])
    colliders = wp.zeros(1, dtype=ColliderTransform, device="cpu")
    wp.launch(
        pack_collider_transforms,
        dim=1,
        inputs=[
            wp.array([rel_pos], dtype=wp.vec3, device="cpu"),
            wp.array([rel_mat], dtype=wp.mat33, device="cpu"),
            wp.array([rel_mat.T.copy()], dtype=wp.mat33, device="cpu"),
            wp.array([[-authored_units] * 3], dtype=wp.vec3, device="cpu"),
            wp.array([[authored_units] * 3], dtype=wp.vec3, device="cpu"),
        ],
        outputs=[colliders],
        device="cpu",
    )
    distances = wp.zeros(len(offsets), dtype=float, device="cpu")
    for best, check_dist in ((3.0, True), (0.1, True), (0.1, False)):
        wp.launch(
            _query_reset_collider,
            dim=len(offsets),
            inputs=[
                mesh.id,
                wp.array(center + offsets, dtype=wp.vec3, device="cpu"),
                wp.vec3(root_pos),
                wp.mat33(root_mat),
                colliders,
                best,
                check_dist,
            ],
            outputs=[distances],
            device="cpu",
        )
        reference = expected if check_dist else np.sign(expected)
        np.testing.assert_allclose(distances.numpy(), np.minimum(reference, best), atol=2.0e-6)

    # Moving an articulated link must retain the geometry's bounds as its pose changes.
    displacement = np.array([1, -2, 0.5], dtype=np.float32)
    wp.launch(
        update_articulated_collider_transforms,
        dim=1,
        inputs=[
            wp.array([[root_pos + displacement]], dtype=wp.vec3, device="cpu"),
            wp.array([[[0, 0, 0.5**0.5, 0.5**0.5]]], dtype=wp.quat, device="cpu"),
            wp.zeros(1, dtype=wp.int32, device="cpu"),
            wp.zeros(1, dtype=wp.int32, device="cpu"),
            wp.zeros(1, dtype=wp.int32, device="cpu"),
            wp.array([[0.8, -0.125, 0.15]], dtype=wp.vec3, device="cpu"),
            wp.array([np.diag([2, 0.5, 1.5]) @ rel_mat / authored_units], dtype=wp.mat33, device="cpu"),
        ],
        outputs=[colliders],
        device="cpu",
    )
    wp.launch(
        _query_reset_collider,
        dim=len(offsets),
        inputs=[
            mesh.id,
            wp.array(center + offsets + displacement, dtype=wp.vec3, device="cpu"),
            wp.vec3(0.0),
            wp.mat33(np.eye(3)),
            colliders,
            0.1,
            True,
        ],
        outputs=[distances],
        device="cpu",
    )
    np.testing.assert_allclose(distances.numpy(), np.minimum(expected, 0.1), atol=2.0e-6)


@pytest.mark.kitless
def test_mating_observation_minimizes_frame_distance_over_every_asset_symmetry() -> None:
    """Compare every catalog symmetry with independent six-point rigid alignment, including free axial rotation."""
    rng = np.random.default_rng(83)

    def matrix(pose):
        value = np.eye(4)
        value[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
        value[:3, 3] = pose[:3]
        return value

    def axial_rotation(origin, axis, angle):
        value = np.eye(4)
        value[:3, :3] = Rotation.from_rotvec(axis * angle).as_matrix()
        value[:3, 3] = origin - value[:3, :3] @ origin
        return value

    variant_ids, queries, groups, free_axes = [], [], [], []
    equivalent_rows = []
    for variant_id, variant in enumerate(ASSEMBLY_VARIANTS):
        group = np.stack([matrix(pose) for pose in variant.insertion_keypoint.offsets_group().numpy()])
        free = next(
            (
                (np.asarray(entry.origin.pos), Rotation.from_quat(entry.origin.quat).apply(axis))
                for entry in variant.insertion_keypoint.offsets
                if isinstance(entry, SymmetryOffsets)
                for axis, angles in entry.axis_angles
                if not angles
            ),
            None,
        )
        groups.append(group)
        free_axes.append(free)
        base = np.eye(4)
        base[:3, :3] = Rotation.random(random_state=rng).as_matrix()
        base[:3, 3] = rng.uniform(-0.025, 0.025, 3)
        equivalent = [base @ candidate @ np.linalg.inv(group[0]) for candidate in group]
        if free is not None:
            equivalent.extend(base @ axial_rotation(*free, angle) for angle in (0.37, 2.1, 4.7))
        first = len(queries)
        equivalent_rows.append(slice(first, first + len(equivalent)))
        random_queries = []
        for _ in range(5):
            query = np.eye(4)
            query[:3, :3] = Rotation.random(random_state=rng).as_matrix()
            query[:3, 3] = rng.uniform(-0.05, 0.05, 3)
            random_queries.append(query)
        queries.extend(equivalent + random_queries)
        variant_ids.extend([variant_id] * (len(equivalent) + len(random_queries)))

    context, fixed, held = _variant_context(torch.tensor(variant_ids, dtype=torch.int32))
    count = len(queries)
    fixed_world = np.repeat(np.eye(4)[None], count, axis=0)
    fixed_world[:, :3, :3] = Rotation.random(count, random_state=rng).as_matrix()
    fixed_world[:, :3, 3] = rng.uniform(-1, 1, (count, 3))
    goals = [matrix(AssemblyProfile(v.profile).assembled_offset.pose) for v in ASSEMBLY_VARIANTS]
    held_world = np.stack([fixed_world[i] @ goals[v] @ queries[i] for i, v in enumerate(variant_ids)])
    for asset, values in ((fixed, fixed_world), (held, held_world)):
        poses = torch.tensor(
            np.concatenate((values[:, :3, 3], Rotation.from_matrix(values[:, :3, :3]).as_quat()), -1),
            dtype=torch.float32,
        )
        asset.data = SimpleNamespace(
            body_link_pose_w=SimpleNamespace(warp=wp.from_torch(poses[:, None], dtype=wp.transformf))
        )
    env = SimpleNamespace(
        num_envs=count,
        device="cpu",
        extras={},
        scene={"fixed_asset": fixed, "held_asset": held},
        event_manager=SimpleNamespace(get_term_cfg=lambda _: SimpleNamespace(func=context)),
    )
    cfg = ObservationTermCfg(func=target_asset_pose_in_root_asset_frame, params={"context": "assembly_variants"})
    observation = cfg.func(cfg, env)(env, **cfg.params).numpy()

    measured = []
    for row, (variant_id, query) in enumerate(zip(variant_ids, queries)):
        variant = ASSEMBLY_VARIANTS[variant_id]
        anchors = np.concatenate((np.eye(3), -np.eye(3))) * variant.insertion_keypoint.frame_radius
        candidates = []
        for candidate in groups[variant_id]:
            if (free := free_axes[variant_id]) is not None:
                origin, axis = free
                source = anchors @ candidate[:3, :3].T + candidate[:3, 3] - origin
                target = (anchors - query[:3, 3] - query[:3, :3] @ origin) @ query[:3, :3]
                perpendicular = source - np.outer(source @ axis, axis)
                angle = np.arctan2(np.sum(np.cross(axis, source) * target), np.sum(perpendicular * target))
                candidate = axial_rotation(origin, axis, angle) @ candidate
            pose = query @ candidate
            candidates.append(anchors @ pose[:3, :3].T + pose[:3, 3])
        candidates = np.stack(candidates)
        expected_costs = np.square(candidates - anchors).sum(-1).mean(-1)
        tip = matrix(variant.fixed_tip.pose)
        observed = np.linalg.inv(goals[variant_id]) @ tip @ matrix(observation[row])
        points = anchors @ observed[:3, :3].T + observed[:3, 3]
        cost = np.square(points - anchors).sum(-1).mean()
        np.testing.assert_allclose(cost, expected_costs.min(), rtol=3e-5, atol=3e-9, err_msg=variant.name)
        assert np.square(candidates - points).sum(-1).mean(-1).min() < 3e-10, variant.name
        measured.append(cost)
    for rows in equivalent_rows:
        np.testing.assert_allclose(
            measured[rows], np.full(rows.stop - rows.start, measured[rows.start]), rtol=3e-5, atol=3e-9
        )


@pytest.mark.parametrize("distance_tolerance", [None, 0.002])
def test_success_tolerance_ablation_preserves_orientation_and_asset_rules(monkeypatch, distance_tolerance) -> None:
    """Use a true 3D radius while retaining symmetry-derived orientation and legacy defaults."""
    import isaaclab_tasks.contrib.nist.mdp.terminations as terminations

    count = len(ASSEMBLY_VARIANTS)
    positions = torch.zeros(count, 3)
    angles = torch.zeros(count)
    variants = SimpleNamespace(variant_ids=torch.arange(count), insertion_errors=lambda: (positions, angles))
    monkeypatch.setattr(terminations, "assembly_variant_context", lambda *args: variants)
    cfg = SimpleNamespace(
        params={
            "success_threshold": 0.001,
            "held_asset_cfg": SceneEntityCfg("held"),
            "fixed_asset_cfg": SceneEntityCfg("fixed"),
            "position_tolerance": distance_tolerance,
        }
    )
    env = SimpleNamespace(device="cpu", num_envs=count, scene={"held": None, "fixed": None}, extras={})
    progress = terminations.variant_progress_context(cfg, env)
    nuts = torch.tensor([v.seating_face_height is not None for v in ASSEMBLY_VARIANTS])
    all_pass = torch.ones(count, dtype=torch.bool)
    all_fail = ~all_pass
    radial = distance_tolerance is not None
    for x, y, z, angle, expected in (
        (0.00049, 0.0, 0.00099, 0.024, all_pass),
        (0.00199, 0.0, 0.0, 0.0, all_pass if radial else ~nuts),
        (0.0, 0.0, 0.00199, 0.0, all_pass if radial else all_fail),
        (0.0, 0.0, -0.00199, 0.0, all_pass if radial else ~nuts),
        (0.0, 0.0, -0.01, 0.0, all_fail if radial else ~nuts),
        (0.00201, 0.0, 0.0, 0.0, all_fail if radial else ~nuts),
        (0.0019, 0.0, 0.0009, 0.0, all_fail if radial else ~nuts),
        (0.0012, 0.0012, 0.0012, 0.0, all_fail),
        (0.0, 0.0, 0.0, 0.026, all_fail),
    ):
        positions[:] = torch.tensor([x, y, z])
        angles.fill_(angle)
        progress(env, **{key: value for key, value in cfg.params.items() if key != "position_tolerance"})
        torch.testing.assert_close(progress.is_success, expected)
        torch.testing.assert_close(env.extras["successes"], expected)


@pytest.mark.parametrize("targeted", [False, True])
def test_collection_covers_cells_and_filters_invalid_states(monkeypatch, capsys, targeted: bool) -> None:
    """Collect valid coverage and report when repeated states cannot fill a target."""
    torch.manual_seed(123)
    num_envs = 16
    variants = SimpleNamespace(variant_names=("a", "b"), variant_ids=torch.zeros(num_envs, dtype=torch.int32))
    variants.prepare = lambda ids: variants.variant_ids.copy_(ids)
    choice = PreparedTermChoice.__new__(PreparedTermChoice)
    choice.term_partitions = {"pick": None, "grasp": None}
    choice.term_samples = torch.zeros(num_envs, dtype=torch.long)
    choice._next_samples = torch.zeros_like(choice.term_samples)
    states = torch.ones(num_envs, 13)
    step = 0

    def reset(env, ids):
        nonlocal step
        step += 1
        choice.term_samples.copy_(choice._next_samples)
        states[:, 0] = step * 100 + torch.arange(num_envs)
        if targeted:
            # Asset B produces the same valid grasp every time.
            states[(choice.term_samples == 1) & (variants.variant_ids == 1), 0] = 102
        states[1, 0] = float("nan")

    reset.terms = {"reset_strategies": SimpleNamespace(func=choice)}
    reset.is_valid = torch.ones(num_envs, dtype=torch.bool)
    reset.is_valid[0] = False
    reset_term = SimpleNamespace(func=reset, params={})
    cfg = SimpleNamespace(
        params={
            "reset_term": reset_term,
            "acceptance_conditions": {},
            "reset_assets": ["held"],
            "state_table_size": 39,
            "sampling": SamplerCfg(),
            "success_monitor_cfg": SuccessMonitorCfg(),
        }
    )
    if targeted:
        cfg.params["state_cell_target_attempts"] = 24
    env = SimpleNamespace(
        device="cpu",
        num_envs=num_envs,
        scene=SimpleNamespace(_articulations={}, _rigid_objects={"held": SimpleNamespace(num_mesh_variants=1)}),
        event_manager=SimpleNamespace(get_term_cfg=lambda name: SimpleNamespace(func=variants)),
    )
    monkeypatch.setattr(reset_state, "get_reset_state", lambda env, ids, *args, **kwargs: states[ids].clone())
    accumulator = variant_reset_accumulator(cfg, env)
    accumulator._precollect(env, reset_term)
    counts = torch.bincount(accumulator.state_cell_indices, minlength=4)
    assert counts.sum() == 39 and counts.min() > 0
    assert accumulator.state_data.isfinite().all()
    assert (accumulator.state_data[:, 0].remainder(100) > 1).all()
    if targeted:
        assert (counts[:3] >= 9).all()
        assert counts[3] == 1
        assert "grasp target shortfalls: b 1/9" in capsys.readouterr().out
    else:
        assert counts.max() - counts.min() > 1
    assert not accumulator.precollecting_phase
    assert "reset_term" not in cfg.params


def test_prediction_mixture_keeps_separate_controller_histories_and_finite_window():
    """Scores mix normalized distributions; old predictions expire and routing stays episode-local."""
    cfg = SimpleNamespace(
        params={
            "acceptance_conditions": {},
            "reset_assets": [],
            "state_table_size": 2,
            "sampling": SamplerCfg(strategies=[UniformSamplingStrategyCfg()], eps=1e-3),
            "success_monitor_cfg": SuccessMonitorCfg(),
        }
    )
    progress = SimpleNamespace(is_success=torch.tensor([True, False]))
    env = SimpleNamespace(
        num_envs=2,
        device="cpu",
        extras={},
        scene=SimpleNamespace(_articulations={}, _rigid_objects={}),
        termination_manager=SimpleNamespace(get_term_cfg=lambda _: SimpleNamespace(func=progress)),
    )
    bank = variant_reset_accumulator(cfg, env)
    bank.precollecting_phase = False
    bank.state_cell_indices.zero_()
    bank.enable_prediction_sampling(("Metrics/Visual_ResetSuccessRate", "Metrics/State_ResetBankSuccessRate"), 0.5, 20)
    slots = torch.arange(2)
    for i in range(20):
        bank.record_predictions(slots, torch.tensor([[0.5, float(i % 2)], [0.5, 0.5]]))
    torch.testing.assert_close(bank.prediction_std, torch.tensor([0.0, 0.0, 0.5, 0.0]))
    probabilities, _ = bank._sample_marginally_balanced(10)
    expected = 0.125 + 0.5 * torch.tensor([0.001, 0.001, 0.501, 0.001]) / 0.504
    torch.testing.assert_close(probabilities, expected)
    bank.state_probability = 0.8
    probabilities, _ = bank._sample_marginally_balanced(10)
    torch.testing.assert_close(probabilities.reshape(2, 2).sum(-1), torch.tensor([0.2, 0.8]))
    for _ in range(20):
        bank.record_predictions(slots, torch.full((2, 2), 0.5))
    torch.testing.assert_close(bank.prediction_std, torch.zeros(4))
    # The same physical reset succeeds under one controller and fails under the other.
    bank.sampled_slots.zero_()
    bank.sampled_modes.copy_(torch.tensor([0, 1]))
    bank(env, torch.arange(2), **cfg.params)
    torch.testing.assert_close(bank.success_monitor.success_rate, torch.tensor([1.0, 0.0, 0.0, 0.0]))
    torch.testing.assert_close(bank.success_monitor.success_size, torch.tensor([1, 0, 1, 0]))


def test_failed_terminal_reward_includes_timeout_but_excludes_success():
    from unittest.mock import MagicMock

    from isaaclab.managers import RewardManager

    from isaaclab_tasks.contrib.nist.factory_env_cfg import FactoryRewardsCfg
    from isaaclab_tasks.contrib.nist.mdp.rewards import unsuccessful_termination
    from isaaclab_tasks.utils import resolve_presets

    progress = SimpleNamespace(is_success=torch.tensor([False, False, True, False]))
    env = SimpleNamespace(
        termination_manager=SimpleNamespace(
            dones=torch.tensor([True, True, True, False]),
            get_term_cfg=lambda _: SimpleNamespace(func=progress),
        )
    )
    torch.testing.assert_close(unsuccessful_termination(env), torch.tensor([1.0, 1.0, 0.0, 0.0]))

    # Exercise the real manager's weighting, final-step costs, and partial-reset bookkeeping.
    env.num_envs, env.device, env.step_dt, env.max_episode_length_s = 4, "cpu", 0.04, 25.0
    env.sim = MagicMock()
    env.sim.is_playing.return_value = False
    cfg = resolve_presets(FactoryRewardsCfg(), selected=("finite_success",))
    for name in ("action_l2", "action_rate_l2", "joint_effort"):
        term = getattr(cfg, name)
        term.func = lambda env, name: env.costs[name]
        term.params = {"name": name}
        term.weight = -1.0
    env.reward_manager = RewardManager(cfg, env)
    progress.is_success.zero_()
    env.termination_manager.dones.zero_()
    env.costs = {
        "action_l2": torch.tensor([1.0, 10.0, 10.0, 1.0]),
        "action_rate_l2": torch.tensor([0.1, 4.0, 10.0, 0.1]),
        "joint_effort": torch.tensor([0.1, 5.0, 10.0, 0.1]),
    }
    total = env.reward_manager.compute(env.step_dt).clone()
    torch.testing.assert_close(total, torch.tensor([-1.2, -19.0, -20.0, -1.2]) * env.step_dt)
    env.costs = {name: torch.tensor([0.1, 1.0, 10.0, 0.1]) for name in env.costs}
    # Early failure, timeout, ongoing episode already at the cap, and success.
    env.termination_manager.dones.copy_(torch.tensor([True, True, False, True]))
    progress.is_success[3] = True
    total += env.reward_manager.compute(env.step_dt)
    torch.testing.assert_close(total, torch.tensor([-20.0, -20.0, -20.0, 98.5]) * env.step_dt)
    failure = dict(env.reward_manager.get_active_iterable_terms(0))["failure_reward"][0]
    assert failure == pytest.approx(-18.5)
    assert all(dict(env.reward_manager.get_active_iterable_terms(i))["failure_reward"][0] <= 0 for i in range(4))

    # Reset only the early failure; its next failure owes the full budget again.
    env.reward_manager.reset(torch.tensor([0]))
    for costs in env.costs.values():
        costs.zero_()
    env.termination_manager.dones.copy_(torch.tensor([True, False, True, False]))
    progress.is_success.zero_()
    reward = env.reward_manager.compute(env.step_dt)
    torch.testing.assert_close(reward, torch.tensor([-20.0, 0.0, 0.0, 0.0]) * env.step_dt)
    assert total[2] + reward[2] == pytest.approx(-20.0 * env.step_dt)
