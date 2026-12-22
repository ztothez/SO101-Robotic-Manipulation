"""Arm helpers shared by the hardware scripts: reading angles, homing, calibration conversion.

These functions are the ones that ran on the real SO-101 in Phase 2 (hardware_demo.py), moved
here unchanged so the Phase 3 demo can import them. Nothing here imports LeRobot, so the
module can be imported and tested without the robot libraries.

Two angle conventions meet here: model angles (radians, 0 = the L pose) and servo readings
(degrees, the L pose reads `home`). reading = degrees(q) + home.
"""
from __future__ import annotations

import os
import select
import time

import numpy as np

from robotic_manipulation.kinematics.forward_kinematics import JOINT_NAMES

MAX_RELATIVE_TARGET = 8.0  # deg, same cap the original script used
HOMING_STEP_DEG = 2.0      # same as the original
HOMING_STEP_DELAY = 0.08   # same as the original
LAG_ABORT_DEG = 12.0       # abort if a joint is this far from its goal (8 deg push + sag margin)
PATH_SUBSTEP_S = 0.05     # time between sends along the path, so motion is continuous
SETTLE_RESENDS = 40        # extra sends of the L pose after the ramp (about 3 s)
SETTLE_DONE_DEG = 1.5      # stop re-sending once every joint is this close
HOMING_SETTLE_DEG = 6.0    # homing counts as done when every joint is this close to the L pose

HOME_RAW = 2047  # encoder value of the pose held at the calibration "middle" prompt
DEGREE_FORMULA_TOLERANCE_DEG = 1.5
GRIPPER_STEP_PCT = 3.0     # below the SDK's 8-unit relative cap (gripper units are percent)
GRIPPER_TOL_PCT = 2.0
GRIPPER_MAX_COMMANDS = 160
GRIPPER_STALL_COMMANDS = 20


def read_angles(bus):
    positions = bus.sync_read("Present_Position", list(JOINT_NAMES), num_retry=2)
    angles = np.array([positions[name] for name in JOINT_NAMES])
    if not np.isfinite(angles).all():
        raise RuntimeError("Encoder readings are invalid. Ending the test.")
    return angles


def wait_or_quit(keyboard, seconds):
    deadline = time.monotonic() + seconds
    while True:
        remaining = max(0.0, deadline - time.monotonic())
        ready, _, _ = select.select([keyboard], [], [], remaining)
        if not ready:
            return
        key = os.read(keyboard, 1)
        if not key or key.lower() == b"q":
            raise KeyboardInterrupt
        if time.monotonic() >= deadline:
            return


def calibrated_home(robot, bus):
    """Degree readings of the calibration (L) pose, plus the numbers behind them."""
    mid = np.array([
        (robot.calibration[m].range_min + robot.calibration[m].range_max) / 2 for m in JOINT_NAMES
    ])
    max_res = np.array([bus.resolution(bus.motors[m].model) - 1 for m in JOINT_NAMES], dtype=float)
    half_range = (mid - np.array([robot.calibration[m].range_min for m in JOINT_NAMES])) * 360 / max_res
    return (HOME_RAW - mid) * 360 / max_res, mid, max_res, half_range


def check_degree_formula(bus, mid, max_res):
    """Abort before any motion if degrees != (raw - mid) * 360 / max_res on the live bus."""
    raw = np.array(
        [bus.read("Present_Position", m, normalize=False, num_retry=2) for m in JOINT_NAMES], dtype=float
    )
    angles = read_angles(bus)
    predicted = (raw - mid) * 360 / max_res
    error = np.abs(predicted - angles)
    joint = int(np.argmax(error))
    if error[joint] > DEGREE_FORMULA_TOLERANCE_DEG:
        raise RuntimeError(
            f"{JOINT_NAMES[joint]} reads {angles[joint]:+.1f} deg but its raw value predicts "
            f"{predicted[joint]:+.1f} deg. The home pose cannot be trusted. Torque remains off."
        )
    return angles


def send(robot, angles):
    robot.send_action({f"{name}.pos": float(a) for name, a in zip(JOINT_NAMES, angles)})


def set_gripper(robot, bus, keyboard, target_pct: float, steps: int = 10,
                step_delay: float = 0.05, timeout: float = 8.0) -> float:
    """Move from fresh feedback in small steps and return the verified opening [%].

    Stalls/timeouts stop the mission; encoder position alone cannot establish a grasp.
    The SDK relative-target cap stays enabled. No command gets more than 3 percentage
    points ahead of the latest encoder reading, even if the jaw moves slowly.
    """
    target_pct = float(target_pct)
    if not np.isfinite(target_pct) or not 5.0 <= target_pct <= 95.0:
        raise ValueError("gripper target must be finite and between 5 and 95 percent")
    if not isinstance(steps, (int, np.integer)) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if not np.isfinite(step_delay) or step_delay < 0.02 or not np.isfinite(timeout) or timeout <= 0:
        raise ValueError("step_delay must be at least 0.02 seconds and timeout must be positive")

    def read_gripper():
        opening = float(bus.sync_read("Present_Position", ["gripper"], num_retry=2)["gripper"])
        if not np.isfinite(opening) or not 0.0 <= opening <= 100.0:
            raise RuntimeError("Invalid gripper encoder reading; motion stopped")
        return opening

    deadline = time.monotonic() + timeout
    current = read_gripper()
    step_pct = min(GRIPPER_STEP_PCT, abs(target_pct - current) / steps)
    best_error = abs(target_pct - current)
    last_progress = 0
    failure = "timed out"
    for k in range(GRIPPER_MAX_COMMANDS):
        error = target_pct - current
        if abs(error) <= GRIPPER_TOL_PCT:
            # Hold the measured position, cancelling any remaining movement past tolerance.
            robot.send_action({"gripper.pos": current})
            return current
        if time.monotonic() >= deadline:
            break
        goal = current + float(np.clip(error, -step_pct, step_pct))
        robot.send_action({"gripper.pos": goal})
        wait_or_quit(keyboard, step_delay)
        current = read_gripper()
        error = abs(target_pct - current)
        if error <= GRIPPER_TOL_PCT:
            robot.send_action({"gripper.pos": current})
            return current
        if error < best_error - 0.5:
            best_error, last_progress = error, k + 1
        if k + 1 - last_progress >= GRIPPER_STALL_COMMANDS:
            failure = "stalled"
            break
    robot.send_action({"gripper.pos": current})
    raise RuntimeError(
        f"Gripper {failure}: target={target_pct:.1f}%, measured={current:.1f}%, "
        f"error={abs(target_pct - current):.1f} percentage points. "
        "Task stopped; check obstruction/calibration. A grasp has not been verified."
    )


def home_slowly(robot, bus, keyboard, target):
    """Home the arm to the L pose, then verify gripper closure to 10%."""
    current = read_angles(bus)
    steps = max(1, int(np.max(np.abs(target - current)) / HOMING_STEP_DEG))
    for i in range(1, steps + 1):
        plan = current + i / steps * (target - current)
        send(robot, plan)
        wait_or_quit(keyboard, HOMING_STEP_DELAY)
        if i % 5 == 0 or i == steps:
            now = read_angles(bus)
            print(f"  ramp {i:3d}/{steps}  plan lift {plan[1]:+6.1f}  arm lift {now[1]:+6.1f}  worst joint lag {np.max(np.abs(now - plan)):5.1f}", flush=True)
    # The 8 deg cap makes every goal at most 8 deg ahead of the arm, so the last ramp command
    # alone can leave the arm short. Keep sending the L pose until the arm is on it.
    for _ in range(SETTLE_RESENDS):
        send(robot, target)
        wait_or_quit(keyboard, HOMING_STEP_DELAY)
        now = read_angles(bus)
        if _ % 5 == 0:
            print(f"  settle {_:2d}  arm [deg] {np.round(now, 1)}  L pose {np.round(target, 1)}", flush=True)
        if np.max(np.abs(now - target)) < SETTLE_DONE_DEG:
            break
    wait_or_quit(keyboard, 1.0)
    angles = read_angles(bus)
    miss = np.abs(angles - target)
    if miss.max() > HOMING_SETTLE_DEG:
        joint = int(np.argmax(miss))
        raise RuntimeError(
            f"Homing ended with {JOINT_NAMES[joint]} at {angles[joint]:+.1f} deg, "
            f"{miss[joint]:.1f} deg from the L pose ({target[joint]:+.1f}). Stopping."
        )
    print("  closing gripper at the L pose", flush=True)
    opening = set_gripper(robot, bus, keyboard, 10.0)
    print(f"  home gripper: target=10%, measured={opening:.1f}%, reached=True", flush=True)
    return read_angles(bus)


def save_log(log, path):
    """Write commanded and measured angles per waypoint and print the worst-case errors."""
    if not log:
        return
    header = ["waypoint"] + [f"cmd_{n}" for n in JOINT_NAMES] + [f"meas_{n}" for n in JOINT_NAMES]
    rows = [[i, *cmd, *meas] for i, cmd, meas in log]
    np.savetxt(path, np.array(rows), delimiter=",", header=",".join(header), comments="", fmt="%.4f")
    err = np.abs(np.array([meas - cmd for _, cmd, meas in log]))
    print(f"\nTracking over {len(log)} waypoints (measured minus commanded, deg), saved to {path}")
    print(f"  joint order   {list(JOINT_NAMES)}")
    print(f"  worst abs     {np.round(err.max(axis=0), 2)}")
    print(f"  mean abs      {np.round(err.mean(axis=0), 2)}")


def wait_for_enter(keyboard):
    while True:
        key = os.read(keyboard, 1)
        if key in (b"\n", b"\r"):
            return
        if not key or key.lower() == b"q":
            raise KeyboardInterrupt


def wait_for_choice(keyboard):
    """In cbreak mode, wait for Enter ('next'), r ('repeat'), or q ('quit')."""
    while True:
        key = os.read(keyboard, 1)
        if key in (b"\n", b"\r"):
            return "next"
        if key.lower() == b"r":
            return "repeat"
        if not key or key.lower() == b"q":
            return "quit"
