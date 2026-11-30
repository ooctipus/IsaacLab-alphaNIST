# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""State-teacher and camera environment recipes, including the state version with no camera."""

import numpy as np
from isaaceye.learning.dino import DEFAULT_CHECKPOINT, DEFAULT_MD5
from scipy.spatial.transform import Rotation

from isaaclab.assets import AssetBaseCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import DistantLightCfg, DomeLightCfg, PreviewSurfaceCfg, UsdFileCfg
from isaaclab.utils.configclass import configclass

from isaaclab_tasks.utils import PresetCfg, preset

from ..assembly_keypoints import NIST_BOARD_CFG
from ..factory_assets_cfg import DOMELIGHT_CFG, GROUND_CFG, NIST_BOARD_TOP_HEIGHT
from ..factory_variant_env_cfg import (
    FactoryVariantEnvCfg,
    FactoryVariantEventCfg,
    FactoryVariantObservationsCfg,
    FactoryVariantTerminationsCfg,
)
from ..factory_variant_scene_cfg import FactoryVariantSceneCfg
from ..mdp.actions_cfg import NistGazeActionCfg
from ..mdp.gaze import (
    LearnedGazeDinoTokens,
    commanded_gaze_angles,
    confirmed_grasp,
    grasp_gated_oracle_labels,
    motor_action_l2,
    motor_action_rate_l2,
    motor_last_action,
)
from ..mdp.grasp import GraspFixationContext, update_grasp_fixation
from ..mdp.observations import reset_policy_branch
from ..mdp.realistic_lighting import RandomizeRealisticLabLights
from ..mdp.vision import GraspGatedDinoTokens, UniformDinoTokens, factory_depth_image, grasp_gated_gaze_angles
from ..renderers.lab_panorama import (
    LAB_ASSETS,
    LAB_PANORAMA,
)
from .camera_cfg import (
    COLOR_CAMERA_DATA_TYPES,
    COLOR_CAMERA_RENDER_SETTINGS,
    D415_DEPTH_CAMERA_CFG,
    D415_FOVEATED_CAMERA_CFG,
    D415_SCENE_CAMERA_CFG,
    FOVEATED_CAMERA_CFG,
    UNIFORM_SCENE_CAMERA_CFG,
    WRIST_CAMERA_CFG,
    WRIST_DEPTH_CAMERA_1_CFG,
    WRIST_DEPTH_CAMERA_2_CFG,
    FactoryColorRendererCfg,
    FactoryRendererCfg,
)
from .franka_factory_cfg import FrankaActionsCfg
from .lab_bench_cfg import LAB_GROUND_CFG, LAB_LIGHTING_CFG, LAB_MOUNT_BOARD_CFG, LAB_TABLE_CFG, LAB_TASKBOARD_CENTER

_VARIANT_SCENE = FactoryVariantSceneCfg()


@configclass
class FrankaFactoryDepthSceneCfg(FactoryVariantSceneCfg):
    """Full-range Factory scene with two hand-mounted depth cameras."""

    num_envs: int = 16
    wrist_camera_1 = WRIST_DEPTH_CAMERA_1_CFG
    wrist_camera_2 = WRIST_DEPTH_CAMERA_2_CFG


@configclass
class FactoryDepthObservationsCfg(FactoryVariantObservationsCfg):
    """Retain privileged policy/geometry groups and add deployment-available inputs."""

    @configclass
    class ProprioCfg(ObsGroup):
        joint_pos = FactoryVariantObservationsCfg.PolicyCfg().joint_pos
        prev_action = FactoryVariantObservationsCfg.PolicyCfg().prev_action
        enable_corruption = False
        concatenate_terms = True

    @configclass
    class WristDepth1Cfg(ObsGroup):
        image = ObsTerm(func=factory_depth_image, params={"sensor_cfg": SceneEntityCfg("wrist_camera_1")})
        enable_corruption = False
        concatenate_terms = True

    @configclass
    class WristDepth2Cfg(ObsGroup):
        image = ObsTerm(func=factory_depth_image, params={"sensor_cfg": SceneEntityCfg("wrist_camera_2")})
        enable_corruption = False
        concatenate_terms = True

    proprio: ProprioCfg = ProprioCfg()
    wrist_depth_1: WristDepth1Cfg = WristDepth1Cfg()
    wrist_depth_2: WristDepth2Cfg = WristDepth2Cfg()


@configclass
class FrankaFactoryDepthEnvCfg(FactoryVariantEnvCfg):
    """Add wrist depth without changing the full-range variant task's resets or control."""

    scene: FrankaFactoryDepthSceneCfg = FrankaFactoryDepthSceneCfg()
    observations: FactoryDepthObservationsCfg = FactoryDepthObservationsCfg()


@configclass
class FrankaFactoryTrainingSceneCfg(FactoryVariantSceneCfg):
    eye = None
    table = _VARIANT_SCENE.table.replace(
        spawn=_VARIANT_SCENE.table.spawn.replace(
            visual_material=PreviewSurfaceCfg(diffuse_color=(0.36, 0.32, 0.27), roughness=0.8)
        )
    )
    left_finger_target_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*panda_leftfinger",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/HeldAsset"],
        history_length=0,
        update_period=0.0,
    )
    right_finger_target_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*panda_rightfinger",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/HeldAsset"],
        history_length=0,
        update_period=0.0,
    )


@configclass
class FrankaFactoryTrainingEventCfg(FactoryVariantEventCfg):
    grasp_fixation = EventTerm(
        func=GraspFixationContext, mode="startup", params={"force_threshold": 0.05, "confirmation_steps": 2}
    )


@configclass
class FrankaFactoryTrainingTerminationsCfg(FactoryVariantTerminationsCfg):
    grasp_fixation = DoneTerm(func=update_grasp_fixation)


@configclass
class FrankaFactoryStateTeacherEnvCfg(FactoryVariantEnvCfg):
    scene: FrankaFactoryTrainingSceneCfg = FrankaFactoryTrainingSceneCfg(num_envs=64)
    events: FrankaFactoryTrainingEventCfg = FrankaFactoryTrainingEventCfg()
    terminations: FrankaFactoryTrainingTerminationsCfg = FrankaFactoryTrainingTerminationsCfg()
    num_rerenders_on_reset: int = 0

    def __post_init__(self) -> None:
        super().__post_init__()
        # Place the board's center, accounting for its authored half-turn.
        board = self.scene.nistboard
        center_offset = Rotation.from_quat(board.init_state.rot).apply(NIST_BOARD_CFG.nist_board_center.pos)
        board.init_state.pos = tuple(np.asarray((0.65, 0.0, NIST_BOARD_TOP_HEIGHT)) - center_offset)
        reset = self.events.reset_strategies.params
        terms = reset["reset_term"].params["terms"]
        # Zero perturbation preserves the nominal central board pose for every variant.
        terms["reset_fixed_asset"].params["pose_range"] = {}
        for name, choice in terms["reset_strategies"].params["terms"].items():
            held = choice.params["terms"].get("reset_held_asset")
            if held is None:
                continue
            if name == "start_pick":
                # The board holds the inactive fixtures. Retain the separate active fixture as well.
                held.params["scene_assets"] = [
                    asset for asset in held.params["scene_assets"] if asset not in {"nistboard", "fixed_asset"}
                ]
            params = held.params.get("drop_term", held).params
            if "pose_range" in params:
                params["pose_range"].update(x=(0.48, 0.8), y=(-0.15, 0.15), z=(0.035, 0.15))
        reset["acceptance_conditions"]["object_in_bound"].params["in_bound_range"] = {
            "x": (0.43, 0.87),
            "y": (-0.22, 0.22),
            "z": (-0.02, 0.3),
        }


# Match the direction of Newton Warp's default Z-up light.
_MINIMAL_DISTANT_LIGHT = AssetBaseCfg(
    prim_path="/World/AlphaNistMinimalKey",
    spawn=DistantLightCfg(intensity=1000.0),
    init_state=AssetBaseCfg.InitialStateCfg(
        rot=tuple(Rotation.align_vectors([(-1, 1, -1)], [(0, 0, -1)])[0].as_quat())
    ),
)


_MINIMAL_LAB_DOME = AssetBaseCfg(
    prim_path="/World/AlphaNistLabDome",
    spawn=DomeLightCfg(intensity=1500.0, texture_file=str(LAB_PANORAMA), texture_format="latlong"),
    init_state=AssetBaseCfg.InitialStateCfg(rot=tuple(Rotation.from_euler("z", 9.0, degrees=True).as_quat())),
)


@configclass
class FactoryGroundSpawnCfg(PresetCfg):
    default = GROUND_CFG.spawn
    realistic_lab = UsdFileCfg(
        usd_path=str(LAB_ASSETS / "lab_floor.usda"),
        variants={"floor": "panorama"},
        physics_material_path="physicsMaterial",
        physics_material=GROUND_CFG.spawn.physics_material,
    )
    realistic_lab_minimal = realistic_lab


@configclass
class FactoryCameraSceneCfg(FrankaFactoryTrainingSceneCfg):
    depth_eye = None
    mount_board = None
    ground = preset(
        default=LAB_GROUND_CFG.replace(spawn=FactoryGroundSpawnCfg()),
        legacy_scene=GROUND_CFG.replace(spawn=FactoryGroundSpawnCfg()),
    )
    dome_light = preset(
        default=preset(default=DOMELIGHT_CFG, realistic_lab=None),
        realistic_lab_minimal=preset(default=None, ovrtx=_MINIMAL_LAB_DOME),
    )
    minimal_distant_light = preset(
        default=preset(default=None, ovrtx_minimal=_MINIMAL_DISTANT_LIGHT),
        realistic_lab_minimal=preset(default=None, ovrtx=_MINIMAL_DISTANT_LIGHT, ovrtx_minimal=_MINIMAL_DISTANT_LIGHT),
    )
    lab_lighting = preset(default=None, realistic_lab=LAB_LIGHTING_CFG)


@configclass
class FactoryFoveatedSceneCfg(FactoryCameraSceneCfg):
    eye = preset(
        default=D415_FOVEATED_CAMERA_CFG.replace(
            renderer_cfg=FactoryColorRendererCfg(),
            data_types=COLOR_CAMERA_DATA_TYPES,
            render_settings=COLOR_CAMERA_RENDER_SETTINGS,
        ),
        legacy_camera=FOVEATED_CAMERA_CFG.replace(
            renderer_cfg=FactoryColorRendererCfg(),
            data_types=COLOR_CAMERA_DATA_TYPES,
            render_settings=COLOR_CAMERA_RENDER_SETTINGS,
        ),
    )


@configclass
class FactoryUniformSceneCfg(FactoryCameraSceneCfg):
    eye = preset(
        default=D415_SCENE_CAMERA_CFG.replace(
            renderer_cfg=FactoryColorRendererCfg(),
            data_types=COLOR_CAMERA_DATA_TYPES,
            render_settings=COLOR_CAMERA_RENDER_SETTINGS,
        ),
        legacy_camera=UNIFORM_SCENE_CAMERA_CFG.replace(
            renderer_cfg=FactoryColorRendererCfg(),
            data_types=COLOR_CAMERA_DATA_TYPES,
            render_settings=COLOR_CAMERA_RENDER_SETTINGS,
        ),
    )
    depth_eye = preset(default=D415_DEPTH_CAMERA_CFG.replace(renderer_cfg=FactoryRendererCfg()), legacy_camera=None)


@configclass
class FactoryUniformWristSceneCfg(FactoryUniformSceneCfg):
    wrist_eye = WRIST_CAMERA_CFG.replace(
        renderer_cfg=FactoryColorRendererCfg(),
        data_types=COLOR_CAMERA_DATA_TYPES,
        render_settings=COLOR_CAMERA_RENDER_SETTINGS,
    )


@configclass
class FactoryCameraObservationsCfg(FactoryVariantObservationsCfg):
    @configclass
    class VisionCfg(ObsGroup):
        tokens = ObsTerm(
            func=UniformDinoTokens,
            params={
                "reference": DEFAULT_CHECKPOINT,
                "checksum": DEFAULT_MD5,
                "batch_size": 128,
                "token_dtype": "bfloat16",
                "camera_names": ("eye",),
            },
        )
        concatenate_dim = 0
        enable_corruption = False

    @configclass
    class ProprioCfg(ObsGroup):
        end_effector_vel_lin_ang_b = FactoryVariantObservationsCfg.PolicyCfg().end_effector_vel_lin_ang_b.replace(
            history_length=0
        )
        joint_pos = FactoryVariantObservationsCfg.PolicyCfg().joint_pos.replace(history_length=0)
        prev_action = FactoryVariantObservationsCfg.PolicyCfg().prev_action.replace(history_length=0)
        gaze = None
        enable_corruption = False

    vision: VisionCfg = VisionCfg()
    proprio: ProprioCfg = ProprioCfg()


@configclass
class FactoryFixedGazeObservationsCfg(FactoryCameraObservationsCfg):
    @configclass
    class VisionCfg(FactoryCameraObservationsCfg.VisionCfg):
        tokens = ObsTerm(
            func=GraspGatedDinoTokens,
            params={
                "reference": DEFAULT_CHECKPOINT,
                "checksum": DEFAULT_MD5,
                "batch_size": 128,
                "token_dtype": "bfloat16",
            },
        )

    @configclass
    class ProprioCfg(FactoryCameraObservationsCfg.ProprioCfg):
        gaze = ObsTerm(func=grasp_gated_gaze_angles)

    vision: VisionCfg = VisionCfg()
    proprio: ProprioCfg = ProprioCfg()


@configclass
class FactoryGazeActionsCfg(FrankaActionsCfg):
    gaze = NistGazeActionCfg()


@configclass
class FactoryFoveatedObservationsCfg(FactoryFixedGazeObservationsCfg):
    @configclass
    class VisionCfg(FactoryFixedGazeObservationsCfg.VisionCfg):
        tokens = FactoryFixedGazeObservationsCfg.VisionCfg().tokens.replace(func=LearnedGazeDinoTokens)

    @configclass
    class ProprioCfg(FactoryFixedGazeObservationsCfg.ProprioCfg):
        gaze = ObsTerm(func=commanded_gaze_angles)
        prev_action = FactoryVariantObservationsCfg.PolicyCfg().prev_action.replace(
            history_length=0, func=motor_last_action
        )

    @configclass
    class PolicyCfg(FactoryVariantObservationsCfg.PolicyCfg):
        prev_action = FactoryVariantObservationsCfg.PolicyCfg().prev_action.replace(func=motor_last_action)

    @configclass
    class OracleCfg(ObsGroup):
        labels = ObsTerm(func=grasp_gated_oracle_labels)
        enable_corruption = False

    vision: VisionCfg = VisionCfg()
    proprio: ProprioCfg = ProprioCfg()
    policy: PolicyCfg = PolicyCfg()
    oracle: OracleCfg = OracleCfg()


@configclass
class FactoryCameraEventCfg(FrankaFactoryTrainingEventCfg):
    randomize_lab_lights = preset(
        default=None,
        realistic_lab=EventTerm(
            func=RandomizeRealisticLabLights,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("lab_lighting"), "camera_cfg": SceneEntityCfg("eye")},
        ),
    )


@configclass
class FactoryVisionEnvCfg(FrankaFactoryStateTeacherEnvCfg):
    """Shared measured lab composition for every visual recipe and entry point."""

    events: FactoryCameraEventCfg = FactoryCameraEventCfg()
    num_rerenders_on_reset: int = 1

    def __post_init__(self) -> None:
        super().__post_init__()
        scene = self.scene
        legacy_scene = scene.copy()
        legacy_resets = self.events.reset_strategies.copy()
        scene.table = LAB_TABLE_CFG.copy()
        scene.mount_board = LAB_MOUNT_BOARD_CFG.copy()
        board = self.scene.nistboard
        center_offset = Rotation.from_quat(board.init_state.rot).apply(NIST_BOARD_CFG.nist_board_center.pos)
        board_position = np.asarray(LAB_TASKBOARD_CENTER) - center_offset
        workspace_shift = dict(zip(("x", "y"), (board_position - board.init_state.pos)[:2].tolist(), strict=True))
        board.init_state.pos = tuple(board_position)
        reset = self.events.reset_strategies.params
        choices = reset["reset_term"].params["terms"]["reset_strategies"].params["terms"]
        for choice in choices.values():
            held = choice.params["terms"].get("reset_held_asset")
            if held is not None:
                pose_range = held.params.get("drop_term", held).params.get("pose_range")
                if pose_range is not None:
                    for axis, shift in workspace_shift.items():
                        pose_range[axis] = tuple(shift + edge for edge in pose_range[axis])
        conditions = reset["acceptance_conditions"]
        limits = conditions["object_in_bound"].params["in_bound_range"]
        for axis, shift in workspace_shift.items():
            limits[axis] = tuple(shift + edge for edge in limits[axis])
        for name in ("object_collision_free", "robot_collision_free"):
            conditions[name].obstacle_cfgs.append(SceneEntityCfg("mount_board"))
        self.scene = preset(default=scene, legacy_scene=legacy_scene)
        self.events.reset_strategies = preset(default=self.events.reset_strategies, legacy_scene=legacy_resets)


@configclass
class FactoryFoveatedEnvCfg(FactoryVisionEnvCfg):
    """Historical grasp-gated fixed-gaze recipe for existing checkpoints."""

    scene: FactoryFoveatedSceneCfg = FactoryFoveatedSceneCfg(num_envs=64)
    observations: FactoryFixedGazeObservationsCfg = FactoryFixedGazeObservationsCfg()


@configclass
class FactoryFoveatedOracleEnvCfg(FactoryVisionEnvCfg):
    """Policy-controlled gaze with separate training-only oracle labels."""

    scene: FactoryFoveatedSceneCfg = FactoryFoveatedSceneCfg(num_envs=64)
    observations: FactoryFoveatedObservationsCfg = FactoryFoveatedObservationsCfg()
    actions: FactoryGazeActionsCfg = FactoryGazeActionsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.rewards.action_l2.func = motor_action_l2
        self.rewards.action_rate_l2.func = motor_action_rate_l2


@configclass
class FactoryFullRangeFoveatedSceneCfg(FactoryVariantSceneCfg):
    """Use the depth task's board and table with RGB and grasp-confirmation sensors."""

    num_envs: int = 16
    eye = FactoryFoveatedSceneCfg().eye
    left_finger_target_contact = FrankaFactoryTrainingSceneCfg().left_finger_target_contact
    right_finger_target_contact = FrankaFactoryTrainingSceneCfg().right_finger_target_contact


@configclass
class FactoryFullRangeFoveatedObservationsCfg(FactoryFoveatedObservationsCfg):
    @configclass
    class ProprioCfg(FactoryDepthObservationsCfg.ProprioCfg):
        prev_action = FactoryDepthObservationsCfg.ProprioCfg().prev_action.replace(func=motor_last_action)
        gaze = ObsTerm(func=commanded_gaze_angles)

    @configclass
    class GraspConfirmationCfg(ObsGroup):
        grasp = ObsTerm(func=confirmed_grasp)
        enable_corruption = False

    proprio: ProprioCfg = ProprioCfg()
    grasp_confirmation: GraspConfirmationCfg = GraspConfirmationCfg()


@configclass
class FactoryFullRangeFoveatedEnvCfg(FactoryVariantEnvCfg):
    """Feed-forward RGB comparison on the full-range depth task's physical scene."""

    scene: FactoryFullRangeFoveatedSceneCfg = FactoryFullRangeFoveatedSceneCfg()
    events: FrankaFactoryTrainingEventCfg = FrankaFactoryTrainingEventCfg()
    terminations: FrankaFactoryTrainingTerminationsCfg = FrankaFactoryTrainingTerminationsCfg()
    observations: FactoryFullRangeFoveatedObservationsCfg = FactoryFullRangeFoveatedObservationsCfg()
    actions: FactoryGazeActionsCfg = FactoryGazeActionsCfg()
    num_rerenders_on_reset: int = 1

    def __post_init__(self) -> None:
        super().__post_init__()
        self.rewards.action_l2.func = motor_action_l2
        self.rewards.action_rate_l2.func = motor_action_rate_l2
        self.rewards.success_reward.weight = 25.0
        self.terminations.progress_context.params["position_tolerance"] = 0.002


@configclass
class FactoryGuidedFoveatedObservationsCfg(FactoryFullRangeFoveatedObservationsCfg):
    @configclass
    class ResetPolicyBranchCfg(ObsGroup):
        branch = ObsTerm(func=reset_policy_branch)
        enable_corruption = False

    reset_policy_branch: ResetPolicyBranchCfg = ResetPolicyBranchCfg()


@configclass
class FactoryStateGuidedFoveatedEnvCfg(FactoryFullRangeFoveatedEnvCfg):
    """Let SGS sample the controller together with the reset state during training."""

    observations: FactoryGuidedFoveatedObservationsCfg = FactoryGuidedFoveatedObservationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.events.reset_strategies.params["policy_paths"] = ("vision", "state")

    def play_mode(self) -> None:
        super().play_mode()
        self.events.reset_strategies.params.pop("policy_paths", None)
        self.observations.reset_policy_branch = None


@configclass
class FactoryUniformSceneEnvCfg(FactoryVisionEnvCfg):
    scene: FactoryUniformSceneCfg = FactoryUniformSceneCfg(num_envs=64)
    observations: FactoryCameraObservationsCfg = FactoryCameraObservationsCfg()


@configclass
class FactoryUniformWristSceneEnvCfg(FactoryUniformSceneEnvCfg):
    scene: FactoryUniformWristSceneCfg = FactoryUniformWristSceneCfg(num_envs=64)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.observations.vision.tokens.params["camera_names"] = ("eye", "wrist_eye")


@configclass
class FactoryCameraEnvCfg(PresetCfg):
    foveated = FactoryFoveatedOracleEnvCfg()
    foveated_feedforward = FactoryFullRangeFoveatedEnvCfg()
    foveated_state_guided = FactoryStateGuidedFoveatedEnvCfg()
    uniform_scene = FactoryUniformSceneEnvCfg()
    uniform_wrist_scene = FactoryUniformWristSceneEnvCfg()
    # Keep the previously released uniform D415 preset spelling.
    scene_v2 = uniform_scene
    default = foveated
