"""Interactive Unitree Go2 locomotion demo using the official Menagerie model."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import socket
import sys
import time

import mujoco
import numpy as np


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = PROJECT_DIR / "models" / "unitree_go2" / "scene.xml"

LEG_NAMES = ("FL", "FR", "RL", "RR")
JOINT_SUFFIXES = ("hip_joint", "thigh_joint", "calf_joint")
JOINT_NAMES = tuple(
    f"{leg}_{suffix}" for leg in LEG_NAMES for suffix in JOINT_SUFFIXES
)
ACTUATOR_NAMES = tuple(
    f"{leg}_{part}" for leg in LEG_NAMES for part in ("hip", "thigh", "calf")
)

# FL+RR and FR+RL form the two diagonal pairs of a trot gait.
TROT_PHASE_OFFSETS = np.array((0.0, math.pi, math.pi, 0.0))
# Positive yaw: left legs move backward while right legs move forward.
TURN_SIGNS = np.array((-1.0, 1.0, -1.0, 1.0))
STAND_POSE = np.tile(np.array((0.0, 0.90, -1.65)), 4)
KP = np.tile(np.array((45.0, 55.0, 60.0)), 4)
KD = np.tile(np.array((2.5, 3.0, 3.0)), 4)
UE_BODY_COUNT = 13


@dataclass
class CommandState:
    mode: str = "stand"
    forward: float = 0.0
    yaw: float = 0.0
    frequency: float = 0.90
    stride: float = 0.32
    lift: float = 0.52
    paused: bool = False
    reset_requested: bool = False
    follow_camera: bool = True


@dataclass(frozen=True)
class RobotHandles:
    qpos_indices: np.ndarray
    dof_indices: np.ndarray
    actuator_ids: np.ndarray
    base_body_id: int


class UEPoseStreamer:
    """Send MuJoCo body-frame poses to the Unreal Go2Bridge actor."""

    def __init__(self, host: str, port: int, rate_hz: float = 60.0) -> None:
        self.address = (host, port)
        self.interval = 1.0 / rate_hz
        self.next_send_time = 0.0
        self.sequence = 0
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(self, data: mujoco.MjData, *, force: bool = False) -> None:
        if not force and data.time + 1e-12 < self.next_send_time:
            return
        bodies = np.concatenate((data.xpos[1:], data.xquat[1:]), axis=1)
        packet = json.dumps(
            {
                "sequence": self.sequence,
                "time": float(data.time),
                "bodies": bodies.tolist(),
            },
            separators=(",", ":"),
        ).encode("utf-8")
        self.socket.sendto(packet, self.address)
        self.sequence += 1
        self.next_send_time = data.time + self.interval

    def close(self) -> None:
        self.socket.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Control a Unitree Go2 in MuJoCo.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--viewer", action="store_true", help="Open the interactive viewer.")
    parser.add_argument("--headless", action="store_true", help="Run without a window.")
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Seconds to simulate; viewer runs until closed when omitted.",
    )
    parser.add_argument(
        "--command",
        choices=("stand", "forward", "backward", "left", "right", "trot"),
        default="stand",
        help="Initial command, mainly useful for headless tests.",
    )
    parser.add_argument(
        "--ue-stream",
        action="store_true",
        help="Stream all body poses to the Unreal Go2Bridge actor over UDP.",
    )
    parser.add_argument("--ue-host", default="127.0.0.1")
    parser.add_argument("--ue-port", type=int, default=15150)
    return parser.parse_args()


def load_go2(model_path: Path) -> tuple[mujoco.MjModel, mujoco.MjData, RobotHandles]:
    resolved = model_path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Go2 scene does not exist: {resolved}")

    model = mujoco.MjModel.from_xml_path(str(resolved))
    data = mujoco.MjData(model)
    if model.nbody - 1 != UE_BODY_COUNT:
        raise RuntimeError(
            f"UE bridge expects {UE_BODY_COUNT} moving bodies, found {model.nbody - 1}"
        )

    qpos_indices = np.array(
        [int(model.joint(name).qposadr[0]) for name in JOINT_NAMES], dtype=int
    )
    dof_indices = np.array(
        [int(model.joint(name).dofadr[0]) for name in JOINT_NAMES], dtype=int
    )
    actuator_ids = np.array(
        [int(model.actuator(name).id) for name in ACTUATOR_NAMES], dtype=int
    )
    handles = RobotHandles(
        qpos_indices=qpos_indices,
        dof_indices=dof_indices,
        actuator_ids=actuator_ids,
        base_body_id=int(model.body("base").id),
    )

    reset_robot(model, data)
    return model, data, handles


def reset_robot(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    if model.nkey:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    else:
        mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)


def set_command(state: CommandState, command: str) -> None:
    commands = {
        "stand": ("stand", 0.0, 0.0),
        "forward": ("walk", 1.0, 0.0),
        "backward": ("walk", -1.0, 0.0),
        "left": ("walk", 0.0, 0.80),
        "right": ("walk", 0.0, -0.80),
        "trot": ("walk", 0.0, 0.0),
    }
    state.mode, state.forward, state.yaw = commands[command]


def desired_joint_positions(state: CommandState, sim_time: float) -> np.ndarray:
    targets = STAND_POSE.copy()
    if state.mode == "stand":
        return targets

    for leg_id, phase_offset in enumerate(TROT_PHASE_OFFSETS):
        phase = 2.0 * math.pi * state.frequency * sim_time + phase_offset
        swing = max(0.0, math.sin(phase))
        leg_command = np.clip(
            state.forward + state.yaw * TURN_SIGNS[leg_id], -1.0, 1.0
        )
        activity = max(0.35, abs(float(leg_command)))
        joint_offset = 3 * leg_id

        targets[joint_offset + 1] = (
            0.90 + state.stride * leg_command * math.cos(phase)
        )
        targets[joint_offset + 2] = -1.65 - state.lift * activity * swing

    return targets


def apply_pd_control(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    handles: RobotHandles,
    targets: np.ndarray,
) -> None:
    position_error = targets - data.qpos[handles.qpos_indices]
    torque = KP * position_error - KD * data.qvel[handles.dof_indices]
    limits = model.actuator_ctrlrange[handles.actuator_ids]
    data.ctrl[handles.actuator_ids] = np.clip(torque, limits[:, 0], limits[:, 1])


def step_simulation(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    handles: RobotHandles,
    state: CommandState,
) -> None:
    targets = desired_joint_positions(state, data.time)
    apply_pd_control(model, data, handles, targets)
    mujoco.mj_step(model, data)


def yaw_from_quaternion(quaternion: np.ndarray) -> float:
    w, x, y, z = quaternion
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def validate_state(data: mujoco.MjData) -> None:
    if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
        raise RuntimeError("Simulation produced non-finite state values")
    if data.qpos[2] < 0.15:
        raise RuntimeError(f"Go2 fell: base height is only {data.qpos[2]:.3f} m")


def run_headless(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    handles: RobotHandles,
    state: CommandState,
    duration: float,
    streamer: UEPoseStreamer | None = None,
) -> None:
    steps = max(1, math.ceil(duration / model.opt.timestep))
    wall_start = time.perf_counter()
    simulation_start = data.time
    for _ in range(steps):
        step_simulation(model, data, handles, state)
        if streamer is not None:
            streamer.send(data)
            remaining = wall_start + (data.time - simulation_start) - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)
    validate_state(data)


def print_help() -> None:
    print(
        """
Unitree Go2 controls
-------------------
  W / Up       walk forward
  S / Down     walk backward
  A / Left     turn left
  D / Right    turn right
  Q / E        forward-left / forward-right
  T            trot in place
  X            stop and stand
  Space        pause/resume physics
  - / =        decrease/increase gait frequency
  [ / ]        decrease/increase stride length
  C            toggle follow camera
  R            reset robot
  H            print this help

Commands remain active after a key press; press X to stop. Close the window to exit.
""".strip()
    )


def run_viewer(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    handles: RobotHandles,
    state: CommandState,
    duration: float | None,
    streamer: UEPoseStreamer | None = None,
) -> None:
    import glfw
    import mujoco.viewer

    def report(message: str) -> None:
        print(
            f"{message} | mode={state.mode} forward={state.forward:+.1f} "
            f"yaw={state.yaw:+.1f} frequency={state.frequency:.2f}Hz "
            f"stride={state.stride:.2f}m"
        )

    def command(name: str, message: str) -> None:
        set_command(state, name)
        report(message)

    def key_callback(keycode: int) -> None:
        if keycode in (glfw.KEY_W, glfw.KEY_UP):
            command("forward", "Walking forward")
        elif keycode in (glfw.KEY_S, glfw.KEY_DOWN):
            command("backward", "Walking backward")
        elif keycode in (glfw.KEY_A, glfw.KEY_LEFT):
            command("left", "Turning left")
        elif keycode in (glfw.KEY_D, glfw.KEY_RIGHT):
            command("right", "Turning right")
        elif keycode == glfw.KEY_Q:
            state.mode, state.forward, state.yaw = "walk", 0.75, 0.45
            report("Walking forward-left")
        elif keycode == glfw.KEY_E:
            state.mode, state.forward, state.yaw = "walk", 0.75, -0.45
            report("Walking forward-right")
        elif keycode == glfw.KEY_T:
            command("trot", "Trotting in place")
        elif keycode == glfw.KEY_X:
            command("stand", "Standing")
        elif keycode == glfw.KEY_SPACE:
            state.paused = not state.paused
            report("Paused" if state.paused else "Resumed")
        elif keycode == glfw.KEY_MINUS:
            state.frequency = max(0.35, state.frequency - 0.10)
            report("Gait frequency decreased")
        elif keycode == glfw.KEY_EQUAL:
            state.frequency = min(2.00, state.frequency + 0.10)
            report("Gait frequency increased")
        elif keycode == glfw.KEY_LEFT_BRACKET:
            state.stride = max(0.08, state.stride - 0.04)
            report("Stride decreased")
        elif keycode == glfw.KEY_RIGHT_BRACKET:
            state.stride = min(0.44, state.stride + 0.04)
            report("Stride increased")
        elif keycode == glfw.KEY_C:
            state.follow_camera = not state.follow_camera
            report("Follow camera changed")
        elif keycode == glfw.KEY_R:
            state.reset_requested = True
            report("Reset requested")
        elif keycode == glfw.KEY_H:
            print_help()

    print_help()
    with mujoco.viewer.launch_passive(
        model,
        data,
        key_callback=key_callback,
        show_left_ui=True,
        show_right_ui=True,
    ) as viewer:
        viewer.cam.distance = 2.2
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -22
        start = time.perf_counter()

        while viewer.is_running() and (
            duration is None or time.perf_counter() - start < duration
        ):
            step_started = time.perf_counter()

            if state.reset_requested:
                reset_robot(model, data)
                state.reset_requested = False

            if not state.paused:
                step_simulation(model, data, handles, state)

            if streamer is not None:
                streamer.send(data)

            if state.follow_camera:
                viewer.cam.lookat[:] = data.xpos[handles.base_body_id]
            viewer.sync()

            remaining = model.opt.timestep - (time.perf_counter() - step_started)
            if remaining > 0:
                time.sleep(remaining)


def main() -> int:
    args = parse_args()
    if args.duration is not None and args.duration <= 0:
        print("error: --duration must be greater than zero", file=sys.stderr)
        return 2

    streamer: UEPoseStreamer | None = None
    try:
        model, data, handles = load_go2(args.model)
        state = CommandState()
        set_command(state, args.command)
        start_position = data.qpos[:3].copy()

        if args.ue_stream:
            if not 1 <= args.ue_port <= 65535:
                raise ValueError("--ue-port must be between 1 and 65535")
            streamer = UEPoseStreamer(args.ue_host, args.ue_port)
            streamer.send(data, force=True)

        print(
            f"Loaded official Unitree Go2 | MuJoCo {mujoco.__version__} | "
            f"nq={model.nq}, nv={model.nv}, nu={model.nu}"
        )

        interactive = args.viewer and not args.headless
        if interactive:
            run_viewer(model, data, handles, state, args.duration, streamer)
        else:
            run_headless(
                model,
                data,
                handles,
                state,
                args.duration if args.duration is not None else 5.0,
                streamer,
            )

        validate_state(data)
        displacement = data.qpos[:3] - start_position
        yaw_degrees = math.degrees(yaw_from_quaternion(data.qpos[3:7]))
        print(
            f"PASS | time={data.time:.3f}s | base_height={data.qpos[2]:.3f}m | "
            f"displacement=({displacement[0]:+.3f}, {displacement[1]:+.3f})m | "
            f"yaw={yaw_degrees:+.1f}deg"
        )
        return 0
    except Exception as exc:
        print(f"FAIL | {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        if streamer is not None:
            streamer.close()


if __name__ == "__main__":
    raise SystemExit(main())
