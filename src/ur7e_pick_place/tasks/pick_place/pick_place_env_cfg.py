"""UR7e pick-and-place environment (manager-based, Isaac Lab 3.0).

Layout (robot base frame = world frame of each environment, x forward, y left, z up):

                y
                ^      PLACE ZONE  (x 0.40-0.60, y +0.10..+0.30)   <- a new target every episode
                |      ---- table top at z = 0 ----
    UR7e base o-+----> x
                |      PICK ZONE   (x 0.40-0.60, y -0.30..-0.10)   <- the cube spawns here

One episode = 8 s. The policy runs at 30 Hz and, every step, outputs 6 joint-position deltas for
the arm plus one open/close command for the gripper.
"""

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import RigidBodyMaterialCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab.visualizers import VisualizerCfg
from isaaclab_physx.physics import PhysxCfg
from isaaclab_physx.sim.schemas import PhysxCollisionCfg, PhysxRigidBodyCfg

from ur7e_pick_place.assets import (
    ARM_JOINTS,
    EE_BODY_NAME,
    GRIPPER_AXIS,
    GRIPPER_CLOSED,
    GRIPPER_JOINT,
    GRIPPER_OPEN,
    TCP_OFFSET,
    UR7E_ROBOTIQ_2F85_CFG,
)

from . import mdp

##
# Task geometry [m], in the robot base frame
##

TABLE_TOP_Z = 0.0
TABLE_HEIGHT = 0.75
CUBE_SIZE = 0.05
CUBE_REST_Z = TABLE_TOP_Z + CUBE_SIZE / 2

PICK_ZONE_CENTER = (0.50, -0.20)
PLACE_ZONE_CENTER = (0.50, 0.20)
ZONE_HALF_SIZE = 0.10  # zones are 0.2 m x 0.2 m

LIFT_HEIGHT = CUBE_REST_Z + 0.04  # "lifted" = cube centre 4 cm above its resting height
HOVER_HEIGHT = 0.10  # carry the cube 10 cm above the target before lowering it
DESCEND_RADIUS = 0.05  # start lowering within 5 cm of the target (horizontally)

ROBOT = SceneEntityCfg("robot")
ROBOT_TCP = SceneEntityCfg("robot", body_names=[EE_BODY_NAME])
ROBOT_ARM = SceneEntityCfg("robot", joint_names=ARM_JOINTS)
ROBOT_GRIPPER = SceneEntityCfg("robot", joint_names=[GRIPPER_JOINT])
CUBE = SceneEntityCfg("cube")

# shared term parameters (kept at module level: inside a config class they would become terms)
JOINT_NOISE = Unoise(n_min=-0.01, n_max=0.01)
TCP_PARAMS = {"tcp_offset": TCP_OFFSET, "robot_cfg": ROBOT_TCP}


def _zone_pad(center: tuple[float, float]) -> AssetBaseCfg.InitialStateCfg:
    """Pose of a thin, visual-only zone marking lying on the table."""
    return AssetBaseCfg.InitialStateCfg(pos=(center[0], center[1], TABLE_TOP_Z + 0.001))


##
# Scene
##


@configclass
class PickPlaceSceneCfg(InteractiveSceneCfg):
    """UR7e on a pedestal, a table with a pick zone and a place zone, and one cube."""

    robot: ArticulationCfg = replace(UR7E_ROBOTIQ_2F85_CFG, prim_path="{ENV_REGEX_NS}/Robot")

    pedestal = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Pedestal",
        spawn=sim_utils.CylinderCfg(
            radius=0.09,
            height=TABLE_HEIGHT,
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.2, 0.22)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, TABLE_TOP_Z - TABLE_HEIGHT / 2 - 0.001)),
    )

    table: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(
            size=(0.70, 1.00, 0.04),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            physics_material=RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.8),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.62, 0.52, 0.42)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.50, 0.0, TABLE_TOP_Z - 0.02)),
    )

    # visual-only floor markings (no collision)
    pick_zone = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/PickZone",
        spawn=sim_utils.CuboidCfg(
            size=(2 * ZONE_HALF_SIZE, 2 * ZONE_HALF_SIZE, 0.002),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.55, 0.15)),
        ),
        init_state=_zone_pad(PICK_ZONE_CENTER),
    )
    place_zone = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/PlaceZone",
        spawn=sim_utils.CuboidCfg(
            size=(2 * ZONE_HALF_SIZE, 2 * ZONE_HALF_SIZE, 0.002),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.7, 0.35)),
        ),
        init_state=_zone_pad(PLACE_ZONE_CENTER),
    )

    cube: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        spawn=sim_utils.CuboidCfg(
            size=(CUBE_SIZE, CUBE_SIZE, CUBE_SIZE),
            rigid_props=PhysxRigidBodyCfg(
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=1,
                max_depenetration_velocity=5.0,
                disable_gravity=False,
            ),
            mass_props=sim_utils.MassCfg(mass=0.1),
            # small contact offset, as in Isaac Lab's gear-assembly task with this gripper
            collision_props=PhysxCollisionCfg(contact_offset=0.005, rest_offset=0.0),
            physics_material=RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.15, 0.45, 0.9)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(PICK_ZONE_CENTER[0], PICK_ZONE_CENTER[1], CUBE_REST_Z + 0.002)),
    )

    ground = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, TABLE_TOP_Z - TABLE_HEIGHT)),
        spawn=sim_utils.GroundPlaneCfg(color=(0.9, 0.9, 0.9)),
    )

    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=2000.0))


##
# MDP
##


@configclass
class CommandsCfg:
    """Where the cube must go: a random point in the place zone, drawn once per episode."""

    place_target = mdp.UniformPoseCommandCfg(
        asset_name="robot",
        body_name=EE_BODY_NAME,
        resampling_time_range=(1.0e6, 1.0e6),  # longer than an episode -> one target per episode
        debug_vis=True,
        ranges=mdp.UniformPoseCommandCfg.Ranges(
            pos_x=(PLACE_ZONE_CENTER[0] - ZONE_HALF_SIZE, PLACE_ZONE_CENTER[0] + ZONE_HALF_SIZE),
            pos_y=(PLACE_ZONE_CENTER[1] - ZONE_HALF_SIZE, PLACE_ZONE_CENTER[1] + ZONE_HALF_SIZE),
            pos_z=(CUBE_REST_Z, CUBE_REST_Z),
            roll=(0.0, 0.0),
            pitch=(0.0, 0.0),
            yaw=(0.0, 0.0),
        ),
    )


@configclass
class ActionsCfg:
    """7 numbers per step: 6 arm joint deltas + 1 gripper command (>= 0 open, < 0 close)."""

    # The 0.1 rad step is larger than ARM_MAX_JOINT_SPEED allows per policy step (1/30 s); the
    # physics engine caps the speed. A step matched to the limit (0.033) cut exploration so much
    # that run 4 never discovered grasping.
    arm_action = mdp.RelativeJointPositionActionCfg(
        asset_name="robot", joint_names=ARM_JOINTS, scale=0.1, use_zero_offset=True
    )
    gripper_action = mdp.BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=[GRIPPER_JOINT],
        open_command_expr={GRIPPER_JOINT: GRIPPER_OPEN},
        close_command_expr={GRIPPER_JOINT: GRIPPER_CLOSED},
    )


@configclass
class ObservationsCfg:
    """What the policy sees (35 numbers): everything in the robot base frame."""

    @configclass
    class PolicyCfg(ObsGroup):
        arm_joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": ROBOT_ARM}, noise=JOINT_NOISE)  # 6
        arm_joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": ROBOT_ARM}, noise=JOINT_NOISE)  # 6
        gripper_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": ROBOT_GRIPPER})  # 1
        tcp_pos = ObsTerm(func=mdp.tcp_position_in_robot_frame, params=TCP_PARAMS)  # 3
        cube_pos = ObsTerm(func=mdp.cube_position_in_robot_frame, noise=Unoise(n_min=-0.005, n_max=0.005))  # 3
        target_pos = ObsTerm(func=mdp.command_position, params={"command_name": "place_target"})  # 3
        tcp_to_cube = ObsTerm(func=mdp.tcp_to_cube, params=TCP_PARAMS)  # 3
        cube_to_target = ObsTerm(func=mdp.cube_to_target, params={"command_name": "place_target"})  # 3
        actions = ObsTerm(func=mdp.last_action)  # 7

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Randomization at every reset, so the policy cannot memorize one motion."""

    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")

    reset_arm = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={"position_range": (-0.1, 0.1), "velocity_range": (0.0, 0.0), "asset_cfg": ROBOT_ARM},
    )

    reset_cube = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            # offsets from the cube's default position (centre of the pick zone)
            "pose_range": {
                "x": (-ZONE_HALF_SIZE + 0.02, ZONE_HALF_SIZE - 0.02),
                "y": (-ZONE_HALF_SIZE + 0.02, ZONE_HALF_SIZE - 0.02),
                "yaw": (-0.785, 0.785),
            },
            "velocity_range": {},
            "asset_cfg": CUBE,
        },
    )

    cube_friction = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("cube", body_names=".*"),
            "static_friction_range": (0.7, 1.2),
            "dynamic_friction_range": (0.7, 1.2),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )


PLACED_PARAMS = {
    "xy_threshold": 0.03,
    "z_threshold": 0.01,
    "max_speed": 0.05,
    "gripper_open_below": 0.2,
    "command_name": "place_target",
    "gripper_cfg": ROBOT_GRIPPER,
}


@configclass
class RewardsCfg:
    """Staged rewards: each stage pays more than the previous one (see mdp/rewards.py)."""

    # 1. reach the cube
    reach = RewTerm(
        func=mdp.reach_cube, weight=1.0, params={"std": 0.1, "tcp_offset": TCP_OFFSET, "robot_cfg": ROBOT_TCP}
    )
    # 1b. keep the gripper pointing down while doing it (smaller than reach)
    gripper_down = RewTerm(
        func=mdp.gripper_pointing_down, weight=0.5, params={"axis": GRIPPER_AXIS, "robot_cfg": ROBOT_TCP}
    )
    # 2. lift it
    # (keeps paying over the target, so setting the cube down never pays less than holding it up)
    lift = RewTerm(
        func=mdp.cube_lifted,
        weight=15.0,
        params={"minimal_height": LIFT_HEIGHT, "command_name": "place_target", "descend_radius": DESCEND_RADIUS},
    )
    # 3-4. carry it over the target, then lower it (coarse pull + precise finish)
    carry = RewTerm(
        func=mdp.carry_to_target,
        weight=16.0,
        params={
            "std": 0.3,
            "minimal_height": LIFT_HEIGHT,
            "hover_height": HOVER_HEIGHT,
            "descend_radius": DESCEND_RADIUS,
            "command_name": "place_target",
        },
    )
    carry_fine = RewTerm(
        func=mdp.carry_to_target,
        weight=5.0,
        params={
            "std": 0.05,
            "minimal_height": LIFT_HEIGHT,
            "hover_height": HOVER_HEIGHT,
            "descend_radius": DESCEND_RADIUS,
            "command_name": "place_target",
        },
    )
    # 5. let go with the cube on the target (also the success metric)
    placed = RewTerm(func=mdp.cube_placed, weight=25.0, params=PLACED_PARAMS)
    # 6. then back off calmly: gripper 15 cm above the cube, pointing down
    retreat = RewTerm(
        func=mdp.retreat_after_place,
        weight=5.0,
        params={
            "std": 0.1,
            "retreat_height": 0.15,
            "tcp_offset": TCP_OFFSET,
            "axis": GRIPPER_AXIS,
            "placed_params": PLACED_PARAMS,
            "robot_cfg": ROBOT_TCP,
        },
    )
    # smoothness penalties
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-3)
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-1e-3, params={"asset_cfg": ROBOT_ARM})
    # any arm joint over ARM_MAX_JOINT_SPEED (the physics engine caps the drives, but contacts can
    # still spin the light wrist joints faster); logged as Episode_Reward/joint_speed_over_limit
    joint_speed_over_limit = RewTerm(
        func=mdp.joint_vel_limits, weight=-2.0, params={"soft_ratio": 1.0, "asset_cfg": ROBOT_ARM}
    )


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    cube_lost = DoneTerm(
        func=mdp.cube_out_of_workspace,
        params={"x_range": (0.15, 0.85), "y_range": (-0.5, 0.5), "min_z": TABLE_TOP_Z - 0.05},
    )


##
# Environment
##


@configclass
class UR7ePickPlaceEnvCfg(ManagerBasedRLEnvCfg):
    """UR7e + Robotiq 2F-85: pick a cube in the pick zone, place it on a random target in the place zone."""

    scene: PickPlaceSceneCfg = PickPlaceSceneCfg(num_envs=4096, env_spacing=2.5, replicate_physics=True)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()

    def __post_init__(self):
        # timing: physics at 120 Hz, policy at 30 Hz, 8 s episodes (240 policy steps)
        self.decimation = 4
        self.episode_length_s = 8.0
        self.sim.dt = 1 / 120
        self.sim.render_interval = self.decimation
        # PhysX (needs the Isaac Sim "kit" container); the closed-loop Robotiq gripper is
        # authored for PhysX in the Isaac Sim asset
        self.sim.physics = PhysxCfg(
            bounce_threshold_velocity=0.01,
            # large contact buffers: overflowing them silently drops contacts and robots explode
            # (values from Isaac Lab's gear-assembly task, which uses the same gripper)
            gpu_collision_stack_size=2**30,
            gpu_max_rigid_contact_count=2**23,
            gpu_max_rigid_patch_count=2**23,
            gpu_found_lost_pairs_capacity=2**26,
        )
        # camera for the viewer
        # eye/lookat are world coordinates; the env grid is centred on the world origin
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(3.2, -3.2, 2.3), lookat=(0.0, 0.0, 0.0))

    def play_mode(self):
        super().play_mode()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
