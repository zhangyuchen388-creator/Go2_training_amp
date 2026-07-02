# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""Check whether an Ares task can stand from reset with zero actions."""

"""Launch Isaac Sim Simulator first."""

import argparse
import faulthandler
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Check Ares initial standing stability with zero actions.")
parser.add_argument("--task", type=str, default="Flat-Ares-v0", help="Ares task name.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to simulate.")
parser.add_argument("--steps", type=int, default=500, help="Number of environment steps to simulate.")
parser.add_argument("--log_interval", type=int, default=50, help="Print metrics every N steps.")
parser.add_argument("--disable_randomization", action="store_true", help="Disable non-essential randomization terms.")
parser.add_argument("--min_height", type=float, default=0.24, help="Minimum acceptable root height in meters.")
parser.add_argument("--max_tilt", type=float, default=0.45, help="Maximum acceptable projected-gravity XY norm.")
parser.add_argument("--max_speed", type=float, default=0.25, help="Maximum acceptable root linear speed in m/s.")
parser.add_argument("--skip_close", action="store_true", help="Skip SimulationApp.close() for diagnostics.")
parser.add_argument("--debug_joints", action="store_true", help="Print reset joint and foot diagnostics.")
parser.add_argument("--disable_terminations", action="store_true", help="Disable terminations to inspect raw physics.")
parser.add_argument("--override_root_z", type=float, default=None, help="Override initial root z for diagnostics.")
parser.add_argument("--override_effort", type=float, default=None, help="Override actuator effort limit for diagnostics.")
parser.add_argument("--override_stiffness", type=float, default=None, help="Override actuator stiffness for diagnostics.")
parser.add_argument("--override_damping", type=float, default=None, help="Override actuator damping for diagnostics.")
parser.add_argument("--override_implicit_actuator", action="store_true", help="Use an implicit PD actuator for diagnostics.")
parser.add_argument(
    "--override_pose",
    choices=("standing",),
    default=None,
    help="Override Ares initial joint pose for diagnostics.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
faulthandler.enable()
faulthandler.dump_traceback_later(90, repeat=True)

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import torch

import Ares_training.tasks  # noqa: F401
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab_tasks.utils import parse_env_cfg


def _disable_randomization(env_cfg):
    env_cfg.observations.policy.enable_corruption = False
    for event_name in (
        "randomize_rigid_body_material",
        "randomize_rigid_body_mass",
        "randomize_rigid_body_mass_base",
        "randomize_rigid_body_inertia",
        "randomize_com_positions",
        "randomize_apply_external_force_torque",
        "randomize_push_robot",
        "randomize_actuator_gains",
    ):
        if hasattr(env_cfg.events, event_name):
            setattr(env_cfg.events, event_name, None)


def _disable_terminations(env_cfg):
    for termination_name in env_cfg.terminations.__dict__:
        if not termination_name.startswith("_"):
            setattr(env_cfg.terminations, termination_name, None)


def _apply_diagnostic_overrides(env_cfg):
    if args_cli.override_pose == "standing":
        env_cfg.scene.robot.init_state.joint_pos = {
            "lf_hip_base_joint": 0.09,
            "lf_thigh_hip_joint": 0.27,
            "lf_calf_thigh_joint": -0.77,
            "rf_hip_base_joint": -0.02,
            "rf_thigh_hip_joint": -0.41,
            "rf_calf_thigh_joint": 0.77,
            "lb_hip_base_joint": -0.05,
            "lb_thigh_hip_joint": 0.64,
            "lb_calf_thigh_joint": -1.69,
            "rb_hip_base_joint": 0.22,
            "rb_thigh_hip_joint": -0.22,
            "rb_calf_thigh_joint": 1.06,
        }
    if args_cli.override_root_z is not None:
        env_cfg.scene.robot.init_state.pos = (
            env_cfg.scene.robot.init_state.pos[0],
            env_cfg.scene.robot.init_state.pos[1],
            args_cli.override_root_z,
        )
    if args_cli.override_implicit_actuator:
        effort_limit = args_cli.override_effort if args_cli.override_effort is not None else 17.0
        stiffness = args_cli.override_stiffness if args_cli.override_stiffness is not None else 30.0
        damping = args_cli.override_damping if args_cli.override_damping is not None else 3.5
        env_cfg.scene.robot.actuators = {
            "joint": ImplicitActuatorCfg(
                joint_names_expr=[".*_hip_base_joint", ".*_thigh_hip_joint", ".*_calf_thigh_joint"],
                effort_limit_sim=effort_limit,
                velocity_limit_sim=300.0,
                stiffness=stiffness,
                damping=damping,
            )
        }
    for actuator_cfg in env_cfg.scene.robot.actuators.values():
        if args_cli.override_effort is not None:
            actuator_cfg.effort_limit = args_cli.override_effort
        if args_cli.override_stiffness is not None:
            actuator_cfg.stiffness = args_cli.override_stiffness
        if args_cli.override_damping is not None:
            actuator_cfg.damping = args_cli.override_damping


def _print_joint_and_foot_diagnostics(robot, prefix):
    joint_names = list(robot.data.joint_names)
    current = robot.data.joint_pos[0].detach().cpu().tolist()
    default = robot.data.default_joint_pos[0].detach().cpu().tolist()
    joint_vel = robot.data.joint_vel[0].detach().cpu().tolist()
    print(f"{prefix}_JOINTS", flush=True)
    for name, joint_pos, default_pos, velocity in zip(joint_names, current, default, joint_vel):
        print(
            f"  {name}: joint_pos={joint_pos:.4f} default={default_pos:.4f} "
            f"err={joint_pos - default_pos:.4f} vel={velocity:.4f}",
            flush=True,
        )
    body_names = list(robot.data.body_names)
    foot_ids = [i for i, name in enumerate(body_names) if "foot" in name]
    foot_pos = robot.data.body_pos_w[0, foot_ids, :].detach().cpu()
    foot_vel = robot.data.body_lin_vel_w[0, foot_ids, :].detach().cpu()
    for name, pos, vel in zip([body_names[i] for i in foot_ids], foot_pos, foot_vel):
        print(
            f"  {name}: pos=({pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}) "
            f"vel=({vel[0]:.4f}, {vel[1]:.4f}, {vel[2]:.4f})",
            flush=True,
        )


def main():
    print(f"STAND_CHECK_SETUP parse_env_cfg task={args_cli.task}", flush=True)
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    env_cfg.scene.terrain.max_init_terrain_level = None
    if args_cli.disable_randomization:
        _disable_randomization(env_cfg)
    if args_cli.disable_terminations:
        _disable_terminations(env_cfg)
    _apply_diagnostic_overrides(env_cfg)

    print(f"STAND_CHECK_SETUP gym_make num_envs={args_cli.num_envs} device={env_cfg.sim.device}", flush=True)
    env = gym.make(args_cli.task, cfg=env_cfg)
    print("STAND_CHECK_SETUP env_created", flush=True)
    env.reset()
    robot = env.unwrapped.scene["robot"]
    actions = torch.zeros(env.unwrapped.num_envs, env.unwrapped.action_manager.total_action_dim, device=env.unwrapped.device)
    if args_cli.debug_joints:
        _print_joint_and_foot_diagnostics(robot, "STAND_CHECK_RESET")

    min_height = float("inf")
    max_tilt = 0.0
    max_speed = 0.0
    any_done = False

    try:
        for step in range(args_cli.steps + 1):
            root_z = robot.data.root_pos_w[:, 2]
            tilt = torch.linalg.norm(robot.data.projected_gravity_b[:, :2], dim=1)
            speed = torch.linalg.norm(robot.data.root_lin_vel_w[:, :3], dim=1)

            min_height = min(min_height, float(root_z.min().item()))
            max_tilt = max(max_tilt, float(tilt.max().item()))
            max_speed = max(max_speed, float(speed.max().item()))

            if step % args_cli.log_interval == 0 or step == args_cli.steps:
                print(
                    "STAND_CHECK "
                    f"step={step} "
                    f"root_z_mean={root_z.mean().item():.4f} "
                    f"root_z_min={root_z.min().item():.4f} "
                    f"tilt_max={tilt.max().item():.4f} "
                    f"speed_max={speed.max().item():.4f}",
                    flush=True,
                )
                if args_cli.debug_joints:
                    _print_joint_and_foot_diagnostics(robot, f"STAND_CHECK_STEP_{step}")

            if step == args_cli.steps:
                break

            transition = env.step(actions)
            if len(transition) == 5:
                _, _, terminated, truncated, _ = transition
                done = torch.logical_or(terminated, truncated)
            else:
                _, _, done, _ = transition
            any_done = any_done or bool(torch.as_tensor(done).any().item())

        passed = min_height >= args_cli.min_height and max_tilt <= args_cli.max_tilt and max_speed <= args_cli.max_speed and not any_done
        print(
            "STAND_CHECK_RESULT "
            f"passed={passed} "
            f"min_height={min_height:.4f} "
            f"max_tilt={max_tilt:.4f} "
            f"max_speed={max_speed:.4f} "
            f"any_done={any_done}",
            flush=True,
        )
        if not passed:
            raise SystemExit(1)
    finally:
        env.close()


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except BaseException as exc:
        traceback.print_exc()
        exit_code = exc.code if isinstance(exc, SystemExit) and isinstance(exc.code, int) else 1
    finally:
        faulthandler.cancel_dump_traceback_later()
        if not args_cli.skip_close:
            print("STAND_CHECK_SETUP closing_sim", flush=True)
            simulation_app.close()
            print("STAND_CHECK_SETUP closed_sim", flush=True)
    raise SystemExit(exit_code)
