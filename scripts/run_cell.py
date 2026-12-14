"""Run the robot cell: the trained policy picks and places, then a scripted retreat takes over.

This is how a real cell would use the policy. The policy is only in control until the cube is
placed (resting on the target, gripper open). Then the cell controller ends the policy's part of
the cycle and runs a fixed, scripted motion:

    POLICY   trained policy picks the cube and places it on the target
    LIFT     gripper straight up 5 cm, keeping its tilt (open fingers clear the cube)
    UP       up to 15 cm above the cube, turning the gripper to point straight down
    HOME     joint-space move back to the ready pose
    -> the episode ends (termination ``cycle_done``), a new cube and target spawn, repeat

The arm is still driven through the policy's relative-joint action, so the physics speed cap
(``ARM_MAX_JOINT_SPEED``) applies to the scripted motion too. The training environment is left
alone: ending training episodes on success would make hovering with the cube pay more than
placing it.

Run inside the container (same arguments as ``isaaclab play``):
    isaaclab -p /projects/ur7e-pick-place/scripts/run_cell.py --task UR7e-PickPlace \
        --checkpoint <model.pt> --num_envs 1 --video --video_length 900
Env var CELL_STEPS: policy steps to run (default: --video_length, else 900).
"""

import contextlib
import os
import sys

import torch
from isaaclab.app import launch_simulation
from isaaclab_rl.entrypoints.backends import play_rsl_rl
from isaaclab_rl.entrypoints.common import (
    apply_env_overrides,
    apply_video_recording,
    close_env,
    create_isaaclab_env,
    pre_launch_video_config,
)
from isaaclab_rl.rsl_rl import (
    RslRlVecEnvWrapper,
    check_rsl_rl_version,
    create_rsl_rl_runner,
    handle_deprecated_rsl_rl_cfg,
)
from isaaclab_tasks.utils import resolve_task_config

import ur7e_pick_place.tasks  # noqa: F401  (registers UR7e-PickPlace)

args_cli = play_rsl_rl._parse_args(sys.argv[1:])
steps_total = int(os.environ.get("CELL_STEPS", getattr(args_cli, "video_length", None) or 900))

env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=True)
pre_launch_video_config(env_cfg, args_cli)

with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
    from isaaclab.controllers import DifferentialIKControllerCfg
    from isaaclab.envs import mdp
    from isaaclab.managers import TerminationTermCfg as DoneTerm
    from isaaclab.utils.math import subtract_frame_transforms

    from ur7e_pick_place.assets.ur7e import ARM_JOINTS, EE_BODY_NAME, TCP_OFFSET
    from ur7e_pick_place.tasks.pick_place import mdp as task_mdp
    from ur7e_pick_place.tasks.pick_place.mdp.observations import tcp_pos_b
    from ur7e_pick_place.tasks.pick_place.pick_place_env_cfg import PLACED_PARAMS, TCP_PARAMS

    def cycle_done(env):
        """Ends a robot's episode when the cell controller has finished its cycle."""
        flags = getattr(env, "cycle_done_flags", None)
        return flags if flags is not None else torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    agent_cfg = play_rsl_rl.cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    apply_env_overrides(args_cli, env_cfg)
    env_cfg.episode_length_s = 3600.0  # the controller decides when a cycle ends
    env_cfg.events.reset_arm = None  # every cycle starts from the ready (home) pose, like a real cell
    env_cfg.terminations.cycle_done = DoneTerm(func=cycle_done, time_out=True)
    apply_video_recording(env_cfg, os.path.dirname(args_cli.checkpoint), args_cli, subdir="cell")

    env = RslRlVecEnvWrapper(
        create_isaaclab_env(args_cli.task, env_cfg, args_cli, convert_marl_to_single_agent=False),
        clip_actions=agent_cfg.clip_actions,
    )
    cleanup.callback(lambda: close_env(env))
    runner = create_rsl_rl_runner(env, agent_cfg)
    runner.load(args_cli.checkpoint)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    u = env.unwrapped
    n, dev = u.num_envs, u.device
    robot, cube = u.scene["robot"], u.scene["cube"]
    u.cycle_done_flags = torch.zeros(n, dtype=torch.bool, device=dev)

    # inverse kinematics on the tool point, used only by the scripted retreat
    ik_cfg = mdp.DifferentialInverseKinematicsActionCfg(
        asset_name="robot",
        joint_names=ARM_JOINTS,
        body_name=EE_BODY_NAME,
        controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
        body_offset=mdp.DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=TCP_OFFSET),
    )
    ik = ik_cfg.class_type(ik_cfg, u)
    arm_ids = ik._joint_ids
    scale = env_cfg.actions.arm_action.scale
    q_home = robot.data.default_joint_pos.torch[:, arm_ids].clone()

    placed_params = dict(PLACED_PARAMS)
    placed_params["gripper_cfg"].resolve(u.scene)
    tcp_cfg = TCP_PARAMS["robot_cfg"]
    tcp_cfg.resolve(u.scene)
    b = robot.body_names.index(EE_BODY_NAME)

    def tool_pose_b():
        return subtract_frame_transforms(
            robot.data.root_pos_w.torch,
            robot.data.root_quat_w.torch,
            robot.data.body_pos_w.torch[:, b],
            robot.data.body_quat_w.torch[:, b],
        )

    def ik_action(pos_b, quat_b):
        """Relative joint action that moves the tool point toward a pose (robot base frame)."""
        ik.process_actions(torch.cat([pos_b, quat_b], dim=1))
        ee_pos, ee_quat = ik._compute_frame_pose()
        q = robot.data.joint_pos.torch[:, arm_ids]
        q_des = ik._ik_controller.compute(ee_pos, ee_quat, ik._compute_frame_jacobian(), q)
        return (q_des - q) / scale

    POLICY, LIFT, UP, HOME, DONE = 0, 1, 2, 3, 4
    names = ["policy", "lift", "up", "home"]
    state = torch.zeros(n, dtype=torch.long, device=dev)
    t_state = torch.zeros(n, dtype=torch.long, device=dev)  # steps in the current state
    t_cycle = torch.zeros(n, dtype=torch.long, device=dev)
    placed_streak = torch.zeros(n, dtype=torch.long, device=dev)
    quat_down = tool_pose_b()[1].clone()  # ready pose: gripper pointing straight down
    lift_pos = torch.zeros(n, 3, device=dev)
    lift_quat = torch.zeros(n, 4, device=dev)
    up_pos = torch.zeros(n, 3, device=dev)

    stats = {"retreats": 0, "still_placed": 0, "cycles": 0, "placed": 0, "failed": 0, "t_place": [], "t_cycle": []}
    max_speed = torch.zeros(4, len(arm_ids), device=dev)  # per phase, per arm joint
    POLICY_TIMEOUT, LIFT_STEPS, UP_STEPS, HOME_STEPS = 300, 30, 60, 120

    torch.set_grad_enabled(False)  # inference only
    obs = env.get_observations()
    for _ in range(steps_total):
        u.cycle_done_flags[:] = state == DONE
        act = policy(obs)
        q = robot.data.joint_pos.torch[:, arm_ids]
        tcp = tcp_pos_b(u, tcp_cfg, TCP_OFFSET)

        scripted = state != POLICY
        if scripted.any():
            a = torch.zeros(n, len(arm_ids), device=dev)
            m = state == LIFT
            if m.any():
                a[m] = ik_action(lift_pos, lift_quat)[m]
            m = state == UP
            if m.any():
                a[m] = ik_action(up_pos, quat_down)[m]
            m = (state == HOME) | (state == DONE)
            a[m] = ((q_home - q) / scale)[m]
            act[scripted, : len(arm_ids)] = torch.clamp(a, -10.0, 10.0)[scripted]
            act[scripted, len(arm_ids) :] = 1.0  # gripper stays open

        qd = robot.data.joint_vel.torch[:, arm_ids].abs()
        for s in range(4):
            m = state == s
            if m.any():
                max_speed[s] = torch.maximum(max_speed[s], qd[m].max(dim=0).values)

        obs, _, dones, _ = env.step(act)
        policy.reset(dones)
        t_state += 1
        t_cycle += 1

        # state transitions
        placed = task_mdp.cube_placed(u, **placed_params).bool()
        placed_streak = torch.where(placed & (state == POLICY), placed_streak + 1, torch.zeros_like(placed_streak))
        tcp = tcp_pos_b(u, tcp_cfg, TCP_OFFSET)
        cube_b, _ = subtract_frame_transforms(
            robot.data.root_pos_w.torch, robot.data.root_quat_w.torch, cube.data.root_pos_w.torch
        )
        _, quat_now = tool_pose_b()

        go = (state == POLICY) & (placed_streak >= 3)
        if go.any():
            stats["placed"] += int(go.sum())
            stats["t_place"] += (t_cycle[go] * u.step_dt).tolist()
            lift_pos[go] = tcp[go] + torch.tensor([0.0, 0.0, 0.05], device=dev)
            lift_quat[go] = quat_now[go]
            up_pos[go] = cube_b[go] + torch.tensor([0.0, 0.0, 0.15], device=dev)
            state[go], t_state[go] = LIFT, 0
        fail = (state == POLICY) & (t_state >= POLICY_TIMEOUT)
        if fail.any():
            stats["failed"] += int(fail.sum())
            state[fail], t_state[fail] = DONE, 0
        # did the cube stay on the target through the retreat?
        ending = (state == HOME) & ((t_state + 1 >= HOME_STEPS) | ((q_home - q).abs().max(dim=1).values < 0.01))
        if ending.any():
            stats["still_placed"] += int((placed & ending).sum())
            stats["retreats"] += int(ending.sum())
        for s_from, s_to, steps in ((LIFT, UP, LIFT_STEPS), (UP, HOME, UP_STEPS), (HOME, DONE, HOME_STEPS)):
            m = (state == s_from) & (t_state >= steps)
            if s_from == HOME:
                m = (state == HOME) & ((t_state >= steps) | ((q_home - q).abs().max(dim=1).values < 0.01))
            state[m], t_state[m] = s_to, 0

        # robots whose episode just ended (cycle done, or the cube was knocked off) start over
        if dones.any():
            d = dones.bool()
            finished = d & (t_cycle > 1)
            stats["cycles"] += int(finished.sum())
            stats["t_cycle"] += (t_cycle[finished] * u.step_dt).tolist()
            state[d], t_state[d], t_cycle[d], placed_streak[d] = POLICY, 0, 0, 0

    def mean(xs):
        return sum(xs) / len(xs) if xs else float("nan")

    print("\n===== cell report =====")
    print(f"robots: {n}   steps: {steps_total} ({steps_total * u.step_dt:.0f} s)")
    print(f"cycles finished: {stats['cycles']}   cubes placed: {stats['placed']}   policy time-outs: {stats['failed']}")
    print(f"cube still on the target after the retreat: {stats['still_placed']}/{stats['retreats']}")
    print(f"mean time to place: {mean(stats['t_place']):.2f} s   mean full cycle: {mean(stats['t_cycle']):.2f} s")
    torch.set_printoptions(precision=2, sci_mode=False, linewidth=160)
    print("max arm joint speed [rad/s] per phase (joints:", ", ".join(j.replace("_joint", "") for j in ARM_JOINTS), ")")
    for s in range(4):
        print(f"  {names[s]:7s}", max_speed[s])
