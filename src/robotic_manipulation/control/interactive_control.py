"""Interactive Cartesian control interface for the SO-101 (Extra Mile #2).

Lets a user command absolute Cartesian targets, relative Cartesian jogs, and
predefined shapes live from the terminal while enforcing all IK, joint-limit,
and step-size safety gates. Works with SimBackend, MuJoCoBackend, or HardwareBackend.

Supported commands:
    goto <x> <y> <z>     Move TCP to absolute position in meters (e.g. goto 0.20 0.03 0.12)
    jog <dx> <dy> <dz>   Relative move in millimeters (e.g. jog 0 15 0)
    shape <name>         Run a mission shape (small, circle, square, figure8, star, utu)
    pos                  Print current TCP position [m], joint angles [deg], and manipulability
    home                 Return smoothly to the calibration L pose
    help                 Show command list
    quit / q             Exit safely

"""
from __future__ import annotations

import numpy as np

from robotic_manipulation.control.robot_control import CartesianController, SimBackend
from robotic_manipulation.hardware.lerobot_demo import APPROACH_N, mission_steps, run_mission
from robotic_manipulation.kinematics.forward_kinematics import forward_kinematics
from robotic_manipulation.kinematics.jacobian import position_jacobian


def manipulability(q: np.ndarray) -> float:
    """Compute Yoshikawa's translational manipulability index w = sqrt(det(J_p @ J_p.T)).

    Values close to 0 indicate proximity to a kinematic singularity.
    """
    J = position_jacobian(q)
    w = float(np.sqrt(max(0.0, np.linalg.det(J @ J.T))))
    return w


def parse_command(line: str) -> tuple[str, list[str]]:
    """Parse one user input line into (command_name, args).
    """
    line = line.strip()
    if not line:
        return "", []
    tokens = line.split()
    cmd = tokens[0].lower()
    args = tokens[1:]
    return cmd, args


def execute_command(
    controller: CartesianController,
    cmd: str,
    args: list[str],
    home_tip: np.ndarray,
    report=print,
) -> bool:
    """Execute one parsed interactive command. Return False to exit, True to continue."""
    if cmd == "":
        return True
    elif cmd in ("quit", "q"):
        return False
    elif cmd == "help":
        report(__doc__)
        return True
    elif cmd == "pos":
        tip = controller.tip()
        deg = np.rad2deg(controller.q)
        w = manipulability(controller.q)
        report(f"TCP position: {tip}, joint angles: {deg}, manipulability: {w}")
        return True
    elif cmd == "home":
        res = controller.move_to(home_tip, n=APPROACH_N)
        report(f"Moved to home: {res}")
        if not res.reached:
            report("Home target was not reached; gripper left unchanged.")
            return True
        if hasattr(controller.backend, "set_gripper"):
            measured = controller.backend.set_gripper(10.0)
            report(f"Home gripper target=10%, measured={measured:.1f}%")
        return True
    elif cmd == "goto":
        try:
            x, y, z = map(float, args[:3])
            res = controller.move_to(np.array([x, y, z]), n=APPROACH_N)
            report(f"Moved to {x}, {y}, {z}: {res}")
        except (ValueError, IndexError) as e:
            report(f"Invalid arguments for 'goto': {e}")
        return True
    elif cmd == "jog":
        try:
            dx, dy, dz = map(float, args[:3])
            target = controller.tip() + np.array([dx, dy, dz]) / 1000.0
            res = controller.move_to(target, n=40)
            report(f"Jogged to {target}: {res}")
        except (ValueError, IndexError) as e:
            report(f"Invalid arguments for 'jog': {e}")
        return True
    elif cmd == "grip":
        if not args:
            report("Usage: grip <open|close|5-95>")
            return True
        if not hasattr(controller.backend, "set_gripper"):
            report("Current backend does not support gripper control.")
            return True
        raw = args[0].lower()
        try:
            pct = 85.0 if raw == "open" else 10.0 if raw == "close" else float(raw)
            measured = controller.backend.set_gripper(pct)
            report(f"Gripper target={pct:.0f}%, measured={measured:.1f}%")
        except (ValueError, RuntimeError) as e:
            report(f"Error setting gripper: {e}")
        return True
    elif cmd == "shape":
        if not args:
            report("Error: 'shape' command requires an argument.")
            return True
        try:
            shape_name = args[0]
            run_mission(controller, mission_steps(shape_name, home_tip), report=report)
        except (IndexError, ValueError, RuntimeError) as e:
            report(f"Error running shape '{shape_name}': {e}")
        return True
    else:
        report(f"Unknown command '{cmd}'. Type 'help'.")
        return True


def interactive_loop(
    controller: CartesianController,
    home_tip: np.ndarray,
    input_fn=input,
    report=print,
) -> None:
    """Run the interactive REPL until the user types quit/q or sends EOF/Ctrl+C."""
    report("SO-101 Interactive Cartesian Control. Type 'help' for commands, 'q' to quit.")
    while True:
        try:
            line = input_fn("cartesian> ")
        except (EOFError, KeyboardInterrupt):
            report("\nExiting interactive mode.")
            break
        cmd, args = parse_command(line)
        if not execute_command(controller, cmd, args, home_tip, report=report):
            break


def main() -> None:
    """Quick standalone simulation launch (no hardware required)."""
    q_home = np.zeros(5)
    home_tip = forward_kinematics(q_home)[:3, 3]
    controller = CartesianController(SimBackend(q_home), q_home)
    interactive_loop(controller, home_tip)


if __name__ == "__main__":
    main()
