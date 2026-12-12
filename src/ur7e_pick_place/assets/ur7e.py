"""UR7e arm + Robotiq 2F-85 gripper, as an Isaac Lab articulation config.

Why the UR5e model?
    Isaac Sim 6.2 and Isaac Lab 3.0 do not ship a UR7e asset. Universal Robots' official ROS 2
    description (github.com/UniversalRobots/Universal_Robots_ROS2_Description, config/ur7e/) gives the
    UR7e exactly the same kinematics as the UR5e (shoulder 0.1625 m, upper arm 0.425 m, forearm
    0.3922 m, wrist offsets 0.1333 / 0.0997 / 0.0996 m) and reuses the UR5e meshes. The geometry is
    therefore identical, and we load NVIDIA's official ``ur5e.usd`` with the UR7e joint limits below
    (150 Nm on the three big joints, 28 Nm on the wrists, 180 deg/s on every joint).

If you later build a dedicated UR7e USD (e.g. by converting the official URDF), point the
``UR7E_USD_PATH`` environment variable at it; nothing else needs to change as long as the joint and
body names match.
"""

from __future__ import annotations

import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

##
# Names used by the task (check these first if Isaac Lab reports a name that does not match)
##

ARM_JOINTS = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]
"""The six UR arm joints, base to tool."""

GRIPPER_JOINT = "finger_joint"
"""Driven joint of the Robotiq 2F-85; the other finger joints follow it (mimic / passive joints)."""

GRIPPER_OPEN = 0.0
"""``finger_joint`` angle [rad] with the jaws fully open."""

GRIPPER_CLOSED = 0.785
"""``finger_joint`` angle [rad] commanded to close; the jaws stop earlier on the cube."""

EE_BODY_NAME = "wrist_3_link"
"""Last arm link; the gripper is rigidly attached to it."""

TCP_OFFSET = (0.0, 0.13, 0.0)
"""Tool centre point (between the finger pads) in the ``wrist_3_link`` frame [m].

In NVIDIA's ``ur5e.usd`` the gripper sticks out along ``wrist_3_link`` **+y** (Universal Robots' tool
flange convention), not +z. The 2F-85 finger pads span 0.091-0.148 m from the flange; 0.13 m puts the
TCP between the pads, slightly towards the tips. ``scripts/check_reset_pose.py`` prints the gripper's
orientation in the wrist frame and ``scripts/check_scripted_grasp.py`` checks a full pick.
"""

ARM_MAX_JOINT_SPEED = 1.0
"""Arm joint speed limit [rad/s] (~57 deg/s), enforced by the physics engine. The UR7e can do
180 deg/s; a third of that keeps pick-and-place motions calm enough for a real arm."""

GRIPPER_AXIS = (0.0, 1.0, 0.0)
"""Direction the gripper points (flange to fingertips) in the ``wrist_3_link`` frame."""

UR5E_USD = f"{ISAAC_NUCLEUS_DIR}/Robots/UniversalRobots/ur5e/ur5e.usd"
GRIPPER_VARIANT = "Robotiq_2f_85"


def _ur5e_with_attached_gripper() -> str:
    """Write (once) a small USD layer over NVIDIA's ``ur5e.usd`` and return its path.

    With its ``Robotiq_2f_85`` variant, ``ur5e.usd`` (Isaac Sim 6.2) marks the gripper as a second
    articulation root (``/ur5e/Gripper/Robotiq_2F_85``), unlike ``ur10e.usd``. Isaac Lab needs one
    articulation per robot, so this layer selects the gripper variant and deletes that extra root:
    the gripper then joins the arm's articulation through its fixed joint, as on the UR10e.
    Check with ``scripts/inspect_robot_usd.py <this file>``: it should list one articulation root.
    """
    cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "ur7e_pick_place")
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, "ur7e_robotiq_2f85.usda")
    layer = f"""#usda 1.0
(
    defaultPrim = "ur7e"
)

def Xform "ur7e" (
    prepend references = @{UR5E_USD}@
    variants = {{
        string Gripper = "{GRIPPER_VARIANT}"
    }}
)
{{
    over "Gripper"
    {{
        over "Robotiq_2F_85" (
            delete apiSchemas = ["PhysicsArticulationRootAPI", "PhysxArticulationAPI"]
        )
        {{
        }}
    }}
}}
"""
    try:
        with open(path, encoding="utf-8") as f:
            if f.read() == layer:
                return path
    except FileNotFoundError:
        pass
    with open(path, "w", encoding="utf-8") as f:
        f.write(layer)
    return path


# Set UR7E_USD_PATH to use your own UR7e USD instead (one articulation root, same joint/link names).
UR7E_USD_PATH = os.environ.get("UR7E_USD_PATH") or _ur5e_with_attached_gripper()

##
# Articulation config
##

UR7E_ROBOTIQ_2F85_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=UR7E_USD_PATH,  # gripper variant is selected inside the layer
        # gravity is compensated, like on the real controller
        rigid_props=PhysxRigidBodyCfg(disable_gravity=True, max_depenetration_velocity=5.0),
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=False, solver_position_iteration_count=16, solver_velocity_iteration_count=1
            ),
        ],
        activate_contact_sensors=False,
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # "ready" pose: arm reaching forward (+x), gripper pointing straight down at the table
        joint_pos={
            # found with scripts/find_ready_pose.py: TCP at (0.45, 0, 0.30), gripper (wrist_3 +y) straight down
            "shoulder_pan_joint": -0.3903,
            "shoulder_lift_joint": -1.5067,
            "elbow_joint": 2.2190,
            "wrist_1_joint": -3.8538,
            "wrist_2_joint": -1.1805,
            "wrist_3_joint": 0.0,
            GRIPPER_JOINT: GRIPPER_OPEN,
            ".*_inner_finger_joint": 0.0,
            ".*_inner_finger_knuckle_joint": 0.0,
            ".*_outer_.*_joint": 0.0,
        },
        pos=(0.0, 0.0, 0.0),
        rot=(0.0, 0.0, 0.0, 1.0),  # quaternions are (x, y, z, w) in Isaac Lab 3.0
    ),
    actuators={
        # UR7e datasheet / joint_limits.yaml: 150 Nm on base, shoulder, elbow; 28 Nm on the wrists;
        # 180 deg/s on every joint, capped here to ARM_MAX_JOINT_SPEED.
        # PD gains are the ones Isaac Lab uses for the UR10e.
        "shoulder": ImplicitActuatorCfg(
            joint_names_expr=["shoulder_.*"],
            joint_effort_limit=150.0,
            joint_velocity_limit=ARM_MAX_JOINT_SPEED,
            stiffness=1320.0,
            damping=72.6636085,
        ),
        "elbow": ImplicitActuatorCfg(
            joint_names_expr=["elbow_joint"],
            joint_effort_limit=150.0,
            joint_velocity_limit=ARM_MAX_JOINT_SPEED,
            stiffness=600.0,
            damping=34.64101615,
        ),
        "wrist": ImplicitActuatorCfg(
            joint_names_expr=["wrist_.*"],
            joint_effort_limit=28.0,
            joint_velocity_limit=ARM_MAX_JOINT_SPEED,
            stiffness=216.0,
            damping=29.39387691,
        ),
        # Robotiq 2F-85: same layout as Isaac Lab's UR10e_ROBOTIQ_2F_85_CFG, plus a little armature and
        # damping. Without them the closed-loop finger linkage blew up (NaN) when the policy pushed the
        # gripper into the table: 325 of 4096 envs within 300 random steps; with them, none
        # (scripts/check_stability.py).
        "gripper_drive": ImplicitActuatorCfg(
            joint_names_expr=[GRIPPER_JOINT],  # "right_outer_knuckle_joint" mimics it
            joint_effort_limit=10.0,
            joint_velocity_limit=1.0,
            # grasping values from Isaac Lab's gear-assembly task (UR10e + 2F-85); the asset defaults
            # (stiffness 11.25, fingers 0.2 / 1 Nm) let a 100 g cube slip out (check_scripted_grasp.py)
            stiffness=40.0,
            damping=1.0,
            armature=0.01,
        ),
        "gripper_finger": ImplicitActuatorCfg(
            joint_names_expr=[".*_inner_finger_joint"],
            joint_effort_limit=10.0,
            joint_velocity_limit=10.0,
            stiffness=10.0,
            damping=0.05,
            armature=0.01,
        ),
        "gripper_passive": ImplicitActuatorCfg(
            joint_names_expr=[".*_inner_finger_knuckle_joint", "right_outer_knuckle_joint"],
            joint_effort_limit=1.0,
            joint_velocity_limit=1.0,
            stiffness=0.0,
            damping=0.01,
            armature=0.01,
        ),
    },
)
"""UR7e (UR5e geometry, UR7e limits) with a Robotiq 2F-85 parallel gripper."""
