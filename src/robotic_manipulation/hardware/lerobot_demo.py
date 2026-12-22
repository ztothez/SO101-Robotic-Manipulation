"""Final demonstration on the real SO-101: the Cartesian controller drives the arm.

The mission (small, circle, square, or extra-mile shapes) is given as Cartesian targets. The
CartesianController in robot_control.py solves IK, builds a smooth trajectory, checks it,
and sends joint commands. This script connects that controller to the real arm.

Order of events (the spec's hardware rules):
  1. DRY RUN: the whole mission is planned with a simulated robot. The joint commands are
     converted to servo readings and checked against the saved joint ranges and step limit.
     Without --execute the script stops here and nothing is connected.
  2. With --execute: connect, home to the calibration L pose (known safe pose), then run
     the same mission through the controller on the real arm.
  3. The arm returns to the L pose, and the commanded vs measured angles are saved to a CSV.

Motion method: every command goes through robot.send_action with max_relative_target = 8 deg,
in small sub-steps.

Start with the small test, then the shapes:
    python -m robotic_manipulation.hardware.lerobot_demo --port /dev/ttyACM0 --id my_follower --shape small --execute
    python -m robotic_manipulation.hardware.lerobot_demo --port /dev/ttyACM0 --id my_follower --shape circle --execute

q or Ctrl+C stops. Torque stays on at the end until you confirm you are supporting the arm.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import sys
import termios
import tty

import numpy as np

from robotic_manipulation.kinematics.forward_kinematics import JOINT_NAMES, Q_MAX, Q_MIN, forward_kinematics
from robotic_manipulation.hardware.hardware_math import MAX_STEP_DEG, check_path_safe, to_readings
from robotic_manipulation.control.robot_control import CartesianController, SimBackend
from robotic_manipulation.hardware.arm_io import (GRIPPER_TOL_PCT, LAG_ABORT_DEG, MAX_RELATIVE_TARGET, PATH_SUBSTEP_S, calibrated_home,
                           check_degree_formula, home_slowly, read_angles, save_log, send, set_gripper,
                           wait_for_choice, wait_for_enter, wait_or_quit)
from robotic_manipulation.planning.trajectory import circle_points
from robotic_manipulation.planning.extra_shapes import (
    figure8_points,
    letter_strokes,
    star_points,
    strokes_to_mission,
)

DEFAULT_DELAY = 0.04       # seconds per trajectory point (fast & smooth; matched in mujoco_demo)

# Mission geometry (m), the same circle that passed the MuJoCo gate in Phase 2.
CENTER = np.array([0.20, 0.0, 0.10])
RADIUS = 0.04
HALF_SIDE = 0.04
APPROACH_N = 80   # points for long moves; min-jerk timing needs this many to stay under the step gate
CIRCLE_N = 60
SIDE_N = 60
SMALL_MOVE_M = 0.01


class HardwareBackend:
    """Lets CartesianController talk to the real arm: send() = one trajectory point."""

    def __init__(
        self,
        robot,
        bus,
        keyboard,
        home,
        delay,
        log,
        compensate: bool = False,
        comp_gain: float = 0.5,
        max_comp_deg: float = 4.0,
        mirror=None,
        low=None,
        high=None,
    ):
        self.robot, self.bus, self.keyboard = robot, bus, keyboard
        self.home, self.delay, self.log = home, delay, log
        self.compensate = compensate
        self.comp_gain = comp_gain
        self.max_comp_deg = max_comp_deg
        if not np.isfinite(delay) or delay < 0.02:
            raise ValueError("delay must be at least 0.02 seconds")
        if not np.isfinite(comp_gain) or comp_gain < 0 or not np.isfinite(max_comp_deg) or max_comp_deg < 0:
            raise ValueError("compensation gain and bound must be finite and nonnegative")
        if (low is None) != (high is None):
            raise ValueError("provide both low and high joint limits")
        self.low = np.maximum(to_readings(Q_MIN, home), low) if low is not None else to_readings(Q_MIN, home)
        self.high = np.minimum(to_readings(Q_MAX, home), high) if high is not None else to_readings(Q_MAX, home)
        if (self.low.shape != (5,) or self.high.shape != (5,) or
                not np.isfinite([self.low, self.high]).all() or np.any(self.low >= self.high)):
            raise ValueError("joint limits must define five finite, nonempty intervals")
        self.mirror = mirror
        self._trim = np.zeros(5)
        self.previous = read_angles(bus)

    @contextmanager
    def motion_keys(self):
        """Keep q immediate during motion, including commands entered through the CLI."""
        settings = None
        if self.keyboard is not None and os.isatty(self.keyboard):
            settings = termios.tcgetattr(self.keyboard)
            tty.setcbreak(self.keyboard, termios.TCSANOW)
        try:
            yield
        finally:
            if settings is not None:
                termios.tcsetattr(self.keyboard, termios.TCSANOW, settings)

    def validate_plan(self, qs):
        """Check every nominal waypoint against calibration before sending any of it."""
        return check_path_safe(to_readings(qs, self.home), self.low, self.high, max_step_deg=np.inf)

    def send(self, q):
        q = np.asarray(q, dtype=float)
        if q.shape != (5,):
            raise RuntimeError("Joint command must have five angles")
        problems = self.validate_plan(q[None, :])
        if problems:
            raise RuntimeError("Joint command rejected: " + "; ".join(problems))
        with self.motion_keys():
            self._send(q)

    def _send(self, q):
        if np.any(self.previous < self.low) or np.any(self.previous > self.high):
            raise RuntimeError("Previous joint command is outside the calibrated/model ranges")
        target = to_readings(q, self.home)
        # Saturate compensation at the calibrated/model limits; nominal targets are never clipped.
        goal = np.clip(target + self._trim, self.low, self.high) if self.compensate else target
        sub_steps = max(1, round(self.delay / PATH_SUBSTEP_S),
                        int(np.ceil(np.max(np.abs(goal - self.previous)) / MAX_STEP_DEG)))
        for k in range(1, sub_steps + 1):
            intermediate = self.previous + k / sub_steps * (goal - self.previous)
            send(self.robot, intermediate)
            wait_or_quit(self.keyboard, self.delay / sub_steps)
        self.previous = goal
        measured = read_angles(self.bus)
        self.log.append((len(self.log), target.copy(), measured))
        if self.mirror is not None:
            self.mirror.update(np.deg2rad(measured - self.home))
        if self.compensate:
            self._trim = np.clip(
                self._trim + self.comp_gain * (target - measured),
                np.maximum(-self.max_comp_deg, self.low - target),
                np.minimum(self.max_comp_deg, self.high - target),
            )
        if np.any(np.abs(measured - target) > LAG_ABORT_DEG):
            lagging_joints = np.where(np.abs(measured - target) > LAG_ABORT_DEG)[0]
            joint_names = [JOINT_NAMES[i] for i in lagging_joints]
            joint_angles = measured[lagging_joints]
            joint_goals = target[lagging_joints]
            raise RuntimeError(f"Joint(s) {', '.join(joint_names)} not following: angles {joint_angles}, goals {joint_goals}")

    def read(self):
        reading = read_angles(self.bus)
        return np.deg2rad(reading - self.home)

    def set_gripper(self, value_pct: float):
        with self.motion_keys():
            measured = set_gripper(self.robot, self.bus, self.keyboard, value_pct)
        if self.mirror is not None:
            self.mirror.update(self.read(), gripper_pct=measured)
        return measured

def mission_steps(shape, home_tip):
    if shape == "small":
        return [("move", home_tip + [0, SMALL_MOVE_M, 0], 30), ("move", home_tip, 30)]
    if shape == "circle":
        circle = circle_points(CENTER, RADIUS, CIRCLE_N)
        return [("move", circle[0], APPROACH_N), ("trace", circle), ("move", home_tip, APPROACH_N)]
    if shape == "square":
        h = HALF_SIDE
        corners = np.array([[CENTER[0], CENTER[1] + h, CENTER[2] - h],
                            [CENTER[0], CENTER[1] + h, CENTER[2] + h],
                            [CENTER[0], CENTER[1] - h, CENTER[2] + h],
                            [CENTER[0], CENTER[1] - h, CENTER[2] - h],
                            [CENTER[0], CENTER[1] + h, CENTER[2] - h]])
        steps = [("move", corners[0], APPROACH_N)]
        for corner in corners[1:]:
            steps.append(("move", corner, SIDE_N))
        steps.append(("move", home_tip, APPROACH_N))
        return steps
    if shape == "figure8":
        fig8 = figure8_points(CENTER)
        return [("move", fig8[0], APPROACH_N), ("trace", fig8), ("move", home_tip, APPROACH_N)]
    if shape == "star":
        verts = star_points(CENTER)
        steps = [("move", verts[0], APPROACH_N)]
        for corner in verts[1:]:
            steps.append(("move", corner, 25))
        steps.append(("move", home_tip, APPROACH_N))
        return steps
    if shape == "utu":
        return strokes_to_mission(letter_strokes("UTU", CENTER), home_tip)
    if shape == "pick_place":
        pick_hover = np.array([0.22, 0.05, 0.14])
        pick_down = np.array([0.22, 0.05, 0.08])
        place_hover = np.array([0.22, -0.05, 0.14])
        place_down = np.array([0.22, -0.05, 0.08])
        return [
            ("grip", 85.0),
            ("move", pick_hover, APPROACH_N),
            ("move", pick_down, 30),
            ("grip", 10.0),
            ("move", pick_hover, 30),
            ("move", place_hover, 40),
            ("move", place_down, 30),
            ("grip", 85.0),
            ("move", place_hover, 30),
            ("move", home_tip, APPROACH_N),
        ]
    raise ValueError(f"Unknown shape '{shape}'")


def run_mission(controller, steps, report=print):
    for step in steps:
        if step[0] == "grip":
            if not hasattr(controller.backend, "set_gripper"):
                raise RuntimeError("Gripper control is unavailable; mission stopped")
            measured = controller.backend.set_gripper(step[1])
            if measured is None or not np.isfinite(measured) or abs(measured - step[1]) > GRIPPER_TOL_PCT:
                raise RuntimeError("Gripper target was not verified; mission stopped")
            report(f"grip: target={step[1]:.0f}%, measured={measured:.1f}%, reached=True")
            continue
        if step[0] == "move":
            result = controller.move_to(step[1], step[2])
        elif step[0] == "trace":
            result = controller.trace(step[1])
        else:
            raise ValueError(f"Unknown step kind '{step[0]}'")

        if not result.sent:
            raise RuntimeError(f"Step {step[0]} refused: {result.reason}")
        
        final = step[1] if step[0] == "move" else step[1][-1]
        report(f"{step[0]}: target={np.round(final, 4)}, reached={result.reached}, error={result.error_m * 1000:.2f} mm, settling holds={result.settle_steps}")
        if not result.reached:
            raise RuntimeError(
                f"Step {step[0]} missed its Cartesian target after settling: "
                f"{result.error_m * 1000:.2f} mm error. Mission stopped."
            )


def tip_error_summary(log, home):
    if not log:
        return
    errors = []
    for _, cmd_deg, meas_deg in log:
        cmd_rad = np.deg2rad(cmd_deg - home)
        meas_rad = np.deg2rad(meas_deg - home)
        cmd_tip = forward_kinematics(cmd_rad)[:3, 3]
        meas_tip = forward_kinematics(meas_rad)[:3, 3]
        error_mm = np.linalg.norm(cmd_tip - meas_tip) * 1000
        errors.append(error_mm)
    mean_error = np.mean(errors)
    max_error = np.max(errors)
    print(f"Tip error from joint tracking (FK of commanded vs measured): mean {mean_error:.1f} mm, max {max_error:.1f} mm")


def dry_run(shape, home, low, high):
    q_home = np.zeros(5)
    home_tip = forward_kinematics(q_home)[:3, 3]
    sim = SimBackend(q_home)
    controller = CartesianController(sim, q_home)
    run_mission(controller, mission_steps(shape, home_tip))
    planned = to_readings(np.array(sim.commands), home)
    problems = check_path_safe(np.vstack([home, planned]), low, high, MAX_STEP_DEG)
    return planned, problems


def execute_mission(robot, bus, keyboard, home, delay, log, shape, compensate=False, mirror=None, low=None, high=None):
    q_home = np.zeros(5)
    home_tip = forward_kinematics(q_home)[:3, 3]
    backend = HardwareBackend(robot, bus, keyboard, home, delay, log, compensate=compensate, mirror=mirror,
                              low=low, high=high)
    controller = CartesianController(backend, q_home)
    run_mission(controller, mission_steps(shape, home_tip))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument(
        "--shape",
        nargs="+",
        choices=["small", "circle", "square", "figure8", "star", "utu", "pick_place"],
        default=["small"],
        help="One or more mission shapes to run in sequence",
    )
    parser.add_argument("--delay", type=float, default=DEFAULT_DELAY, help="seconds per trajectory point")
    parser.add_argument("--log", default=None, help="CSV path (single shape only; default data/tracking_<shape>.csv)")
    parser.add_argument("--interactive", action="store_true", help="launch live interactive Cartesian control on hardware")
    parser.add_argument("--compensate", action="store_true", help="enable bounded (+/-4 deg) gravity-sag trim")
    parser.add_argument("--mirror", action="store_true", help="mirror live physical encoder angles in MuJoCo 3D viewer")
    parser.add_argument(
        "--sim-dir",
        type=Path,
        default=Path(os.environ.get("SO101_SIM_DIR", "SO-ARM100/Simulation/SO101")),
        help="Path to SO101 MuJoCo XML directory (used with --mirror)",
    )
    parser.add_argument("--execute", action="store_true", help="really move the arm")
    args = parser.parse_args()
    if not np.isfinite(args.delay) or args.delay < 0.02:
        parser.error("--delay must be at least 0.02 seconds")
    if args.log and len(args.shape) > 1:
        parser.error("--log can only be used with a single --shape")

    try:
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    except ModuleNotFoundError as error:
        if error.name != "lerobot":
            raise
        parser.exit(
            1,
            "The project is installed, but this Python environment has no LeRobot SDK.\n"
            "Activate your configured LeRobot environment, then run from the project root:\n"
            "  python -m pip install -e .\n"
            f"Current Python: {sys.executable}\n",
        )

    def log_path_for(shape_name: str) -> str:
        suffix = "_comp" if args.compensate else ""
        path = Path(args.log) if args.log else Path("data") / f"tracking_{shape_name}{suffix}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        return str(path)

    robot = SO101Follower(
        SO101FollowerConfig(port=args.port, id=args.id, use_degrees=True, max_relative_target=MAX_RELATIVE_TARGET)
    )
    bus = robot.bus
    missing = [m for m in JOINT_NAMES if m not in robot.calibration]
    if missing:
        parser.exit(1, f"Missing saved calibration for {', '.join(missing)}.\n")
    home, mid, max_res, half_range = calibrated_home(robot, bus)
    low = np.maximum(-half_range, np.rad2deg(Q_MIN) + home)
    high = np.minimum(half_range, np.rad2deg(Q_MAX) + home)

    # 1. Dry run: plan every requested mission with a simulated robot and check it.
    print(f"Saved joint range [+/- deg]  {np.round(half_range, 1)}")
    print(f"L pose reading [deg]         {np.round(home, 1)}")
    for shape in args.shape:
        print(f"\nPlanning '{shape}' with the Cartesian controller (simulated robot):")
        try:
            planned, problems = dry_run(shape, home, low, high)
        except RuntimeError as error:
            print(f"\nMISSION REJECTED ('{shape}'): {error}")
            sys.exit(1)
        print(f"{len(planned)} trajectory points, delay {args.delay:g} s, about {len(planned) * args.delay:.0f} s of motion")
        print(f"Planned min reading [deg]    {np.round(planned.min(axis=0), 1)}")
        print(f"Planned max reading [deg]    {np.round(planned.max(axis=0), 1)}")
        if problems:
            print(f"\nMISSION REJECTED ('{shape}'):")
            for p in problems:
                print("  -", p)
            sys.exit(1)
    print("\nSafety checks passed for all shapes.")
    if not args.execute:
        print("Dry run only. Add --execute to move the arm.")
        return

    print("\nThis moves the real arm. Support the forearm with a hand, power cutoff in reach.")
    if not sys.stdin.isatty():
        parser.error("run from an interactive terminal so q can stop the motion")
    if input("Connect and move? [y/N]: ").strip().lower() not in {"y", "yes"}:
        return

    keyboard = sys.stdin.fileno()
    terminal_settings = termios.tcgetattr(keyboard)
    torque_on = False
    exit_code = 0
    active_log = []
    active_shape = "interactive" if args.interactive else args.shape[0]
    mirror = None
    try:
        if args.mirror:
            from robotic_manipulation.simulation.mujoco_demo import LiveMuJoCoMirror
            mirror = LiveMuJoCoMirror(args.sim_dir)
        tty.setcbreak(keyboard, termios.TCSANOW)
        bus.connect()
        bus.disable_torque(num_retry=2)
        if not bus.is_calibrated:
            raise RuntimeError("The saved calibration and loaded motor calibration differ.")
        initial = check_degree_formula(bus, mid, max_res)
        print(f"Start pose [deg]  {np.round(initial, 1)}", flush=True)
        if np.any(np.abs(initial) > half_range):
            raise RuntimeError("Start pose is outside the saved joint ranges. Torque remains off.")
        print("Torque turns on in 5 seconds and the arm homes to the L pose. Press q to stop.", flush=True)
        wait_or_quit(keyboard, 5)
        robot.configure()  # LeRobot's own setup; it also turns torque on, holding the current pose
        torque_on = True

        print("Homing to the L pose.", flush=True)
        angles = home_slowly(robot, bus, keyboard, home)
        print(f"At the L pose [deg]  {np.round(angles, 1)}.", flush=True)
        if mirror is not None:
            mirror.update(np.deg2rad(angles - home))

        if args.interactive:
            from robotic_manipulation.control.interactive_control import interactive_loop
            termios.tcsetattr(keyboard, termios.TCSANOW, terminal_settings)
            q_home = np.zeros(5)
            home_tip = forward_kinematics(q_home)[:3, 3]
            backend = HardwareBackend(
                robot, bus, keyboard, home, args.delay, active_log,
                compensate=args.compensate, mirror=mirror,
                low=low, high=high,
            )
            controller = CartesianController(backend, q_home)
            interactive_loop(controller, home_tip)
            tty.setcbreak(keyboard, termios.TCSANOW)
            print("Interactive session finished. Settling at the L pose.", flush=True)
            home_slowly(robot, bus, keyboard, home)
        else:
            idx = 0
            while idx < len(args.shape):
                active_shape = args.shape[idx]
                active_log = []
                print(f"\nReady for '{active_shape}'. Press Enter to start (q stops).", flush=True)
                wait_for_enter(keyboard)

                execute_mission(
                    robot, bus, keyboard, home, args.delay, active_log, active_shape,
                    compensate=args.compensate, mirror=mirror,
                    low=low, high=high,
                )
                print(f"Mission '{active_shape}' finished. Settling at the L pose.", flush=True)
                home_slowly(robot, bus, keyboard, home)
                save_log(active_log, log_path_for(active_shape))
                tip_error_summary(active_log, home)
                active_log = []

                has_next = idx + 1 < len(args.shape)
                if has_next:
                    print(
                        f"Back at the L pose. [Enter] next ('{args.shape[idx + 1]}'), [r]epeat '{active_shape}', or [q]uit.",
                        flush=True,
                    )
                else:
                    print(
                        f"Back at the L pose. All shapes done. [r]epeat '{active_shape}' or [q]uit (Enter also exits).",
                        flush=True,
                    )
                choice = wait_for_choice(keyboard)
                if choice == "repeat":
                    continue
                if choice == "quit" or not has_next:
                    break
                idx += 1
    except (KeyboardInterrupt, EOFError):
        print("\nStopped.")
    except (OSError, RuntimeError) as error:
        print(f"\n{error}")
        exit_code = 1
    finally:
        termios.tcsetattr(keyboard, termios.TCSANOW, terminal_settings)
        if mirror is not None:
            mirror.close()
        if active_log:
            save_log(active_log, log_path_for(active_shape))
            tip_error_summary(active_log, home)
        try:
            if bus.is_connected and torque_on:
                input(
                    "\nTorque is still ON. Support the forearm with a hand, then press Enter to "
                    "release it and exit (Ctrl+C releases immediately): "
                )
        except (EOFError, KeyboardInterrupt):
            pass
        finally:
            if bus.is_connected:
                bus.disconnect(disable_torque=True)
    if exit_code:
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
