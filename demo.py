"""Executable MuJoCo demo for a two-DOF robot arm."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import sys
import time

import mujoco
import numpy as np


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = PROJECT_DIR / "models" / "scene.xml"
JOINT_NAMES = (
    "joint1_base",
    "joint2_shoulder",
    "joint3_elbow",
    "joint4_wrist_roll",
    "joint5_wrist_pitch",
    "joint6_wrist_yaw",
)
ACTUATOR_NAMES = tuple(f"axis{index}_position" for index in range(1, 7))


@dataclass
class ControlState:
    automatic: bool = True
    paused: bool = False
    speed: float = 1.0
    amplitude: float = 1.0
    selected_actuator: int = 0
    manual_delta: float = 0.0
    reset_requested: bool = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load an imported robot model and run a position-control demo."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help="MJCF scene path (default: models/scene.xml)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help=(
            "Simulation duration in seconds. The viewer runs until its window is "
            "closed by default; headless mode defaults to 2 seconds."
        ),
    )
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="Open the interactive MuJoCo viewer and run in real time.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without a window (the default; useful for automated checks).",
    )
    return parser.parse_args()


def load_robot(model_path: Path) -> tuple[mujoco.MjModel, mujoco.MjData]:
    resolved = model_path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"MJCF model does not exist: {resolved}")

    model = mujoco.MjModel.from_xml_path(str(resolved))
    data = mujoco.MjData(model)

    for name in JOINT_NAMES:
        if model.joint(name).id < 0:
            raise RuntimeError(f"Imported model is missing joint: {name}")
    for name in ACTUATOR_NAMES:
        if model.actuator(name).id < 0:
            raise RuntimeError(f"Imported model is missing actuator: {name}")

    if model.nkey:
        mujoco.mj_resetDataKeyframe(model, data, 0)

    return model, data


def update_controller(
    model: mujoco.MjModel, data: mujoco.MjData, state: ControlState
) -> None:
    """Write smooth target angles to the two position actuators."""
    targets = np.array(
        [
            state.amplitude * 0.65 * math.sin(0.45 * state.speed * data.time),
            -0.50 + state.amplitude * 0.28 * math.sin(0.60 * state.speed * data.time),
            0.90 + state.amplitude * 0.32 * math.sin(0.72 * state.speed * data.time + 0.8),
            state.amplitude * 0.75 * math.sin(0.85 * state.speed * data.time + 0.4),
            -0.40 + state.amplitude * 0.30 * math.sin(0.95 * state.speed * data.time + 1.2),
            state.amplitude * 0.90 * math.sin(1.10 * state.speed * data.time),
        ],
        dtype=float,
    )
    data.ctrl[:] = np.clip(targets, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])


def run_headless(model: mujoco.MjModel, data: mujoco.MjData, duration: float) -> None:
    state = ControlState()
    steps = max(1, math.ceil(duration / model.opt.timestep))
    for _ in range(steps):
        update_controller(model, data, state)
        mujoco.mj_step(model, data)


def print_interactive_help() -> None:
    print(
        """
Interactive controls
--------------------
  A          automatic/manual mode (manual mode enables the actuator sliders)
  Space      pause/resume physics
  1 ... 6    select one of the six robot axes for keyboard adjustment
  Up/Down    increase/decrease the selected actuator target
  Left/Right decrease/increase automatic motion speed
  [ / ]      decrease/increase automatic motion amplitude
  R          reset the simulation
  H          print this help

In manual mode, expand the Control section in the viewer's right panel and drag
  the axis1_position ... axis6_position sliders. Close the window to exit.
""".strip()
    )


def run_viewer(
    model: mujoco.MjModel, data: mujoco.MjData, duration: float | None
) -> None:
    import glfw
    import mujoco.viewer

    state = ControlState()

    def report_status(message: str) -> None:
        mode = "AUTO" if state.automatic else "MANUAL"
        selected = JOINT_NAMES[state.selected_actuator]
        print(
            f"{message} | mode={mode} paused={state.paused} selected={selected} "
            f"speed={state.speed:.2f} amplitude={state.amplitude:.2f}"
        )

    def key_callback(keycode: int) -> None:
        if keycode == glfw.KEY_A:
            state.automatic = not state.automatic
            report_status("Control mode changed")
        elif keycode == glfw.KEY_SPACE:
            state.paused = not state.paused
            report_status("Pause changed")
        elif glfw.KEY_1 <= keycode <= glfw.KEY_6:
            state.selected_actuator = keycode - glfw.KEY_1
            report_status(f"Selected axis {state.selected_actuator + 1}")
        elif glfw.KEY_KP_1 <= keycode <= glfw.KEY_KP_6:
            state.selected_actuator = keycode - glfw.KEY_KP_1
            report_status(f"Selected axis {state.selected_actuator + 1}")
        elif keycode == glfw.KEY_UP:
            state.automatic = False
            state.manual_delta += 0.05
            report_status("Manual target increased")
        elif keycode == glfw.KEY_DOWN:
            state.automatic = False
            state.manual_delta -= 0.05
            report_status("Manual target decreased")
        elif keycode == glfw.KEY_LEFT:
            state.speed = max(0.10, state.speed / 1.25)
            report_status("Automatic speed decreased")
        elif keycode == glfw.KEY_RIGHT:
            state.speed = min(4.00, state.speed * 1.25)
            report_status("Automatic speed increased")
        elif keycode == glfw.KEY_LEFT_BRACKET:
            state.amplitude = max(0.10, state.amplitude - 0.10)
            report_status("Automatic amplitude decreased")
        elif keycode == glfw.KEY_RIGHT_BRACKET:
            state.amplitude = min(1.50, state.amplitude + 0.10)
            report_status("Automatic amplitude increased")
        elif keycode == glfw.KEY_R:
            state.reset_requested = True
            report_status("Reset requested")
        elif keycode == glfw.KEY_H:
            print_interactive_help()

    print_interactive_help()
    with mujoco.viewer.launch_passive(
        model,
        data,
        key_callback=key_callback,
        show_left_ui=True,
        show_right_ui=True,
    ) as viewer:
        viewer.cam.lookat[:] = (0.0, 0.0, 0.52)
        viewer.cam.distance = 2.2
        start = time.perf_counter()
        while viewer.is_running() and (
            duration is None or time.perf_counter() - start < duration
        ):
            step_started = time.perf_counter()

            if state.reset_requested:
                if model.nkey:
                    mujoco.mj_resetDataKeyframe(model, data, 0)
                else:
                    mujoco.mj_resetData(model, data)
                state.reset_requested = False

            if state.manual_delta:
                actuator_id = state.selected_actuator
                low, high = model.actuator_ctrlrange[actuator_id]
                data.ctrl[actuator_id] = np.clip(
                    data.ctrl[actuator_id] + state.manual_delta, low, high
                )
                state.manual_delta = 0.0

            if not state.paused:
                if state.automatic:
                    update_controller(model, data, state)
                mujoco.mj_step(model, data)
            viewer.sync()

            remaining = model.opt.timestep - (time.perf_counter() - step_started)
            if remaining > 0:
                time.sleep(remaining)


def main() -> int:
    args = parse_args()
    if args.duration is not None and args.duration <= 0:
        print("error: --duration must be greater than zero", file=sys.stderr)
        return 2

    try:
        model, data = load_robot(args.model)
        print(
            f"Loaded {args.model.resolve()} | MuJoCo {mujoco.__version__} | "
            f"nq={model.nq}, nv={model.nv}, nu={model.nu}"
        )

        interactive = args.viewer and not args.headless
        if interactive:
            run_viewer(model, data, args.duration)
        else:
            run_headless(model, data, args.duration if args.duration is not None else 2.0)

        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            raise RuntimeError("Simulation produced non-finite state values")

        qpos = ", ".join(f"{value:.4f}" for value in data.qpos)
        print(f"PASS | simulated_time={data.time:.3f}s | qpos=[{qpos}]")
        return 0
    except Exception as exc:
        print(f"FAIL | {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
