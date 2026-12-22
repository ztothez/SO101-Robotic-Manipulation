"""Cartesian controller for the SO-101 (Phase 3).

You give the controller a target tip position [x, y, z] in meters. It must:
  1. solve IK for the target          (your solve_ik, via trajectory.solve_path)
  2. generate a smooth trajectory      (min-jerk timing along a straight line)
  3. command the robot                 (a "backend": simulated or the real arm)
  4. decide whether the target was reached

The controller never touches hardware itself. It talks to a backend with two methods:
    backend.send(q)   send one joint command, q is 5 angles in radians (model angles)
    backend.read()    return the robot's current joint angles in radians
SimBackend below is a fake robot, so everything here can be tested without hardware.
The real arm backend lives in lerobot_demo.py.

SAFETY RULE (the heart of this file): if anything about a planned motion is wrong, the
controller sends NOTHING. Check the whole plan first, only then send.

Units: meters and radians.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from robotic_manipulation.kinematics.forward_kinematics import Q_MAX, Q_MIN, forward_kinematics
from robotic_manipulation.planning.trajectory import solve_path

MAX_STEP_RAD = 0.05   # safety gate: largest joint change allowed between two commands
REACH_TOL_M = 0.002   # a target counts as reached when the tip is within 2 mm
SETTLE_STEPS = 25    # bounded endpoint hold; hardware backend supplies the send delay


class SimBackend:
    """Stands in for the robot: stores every command it receives. No hardware needed."""

    def __init__(self, q_start):
        self.commands = []
        self._q = np.array(q_start, dtype=float)

    def send(self, q):
        self._q = np.array(q, dtype=float)
        self.commands.append(self._q.copy())

    def read(self):
        return self._q.copy()

    def set_gripper(self, value_pct: float):
        if not np.isfinite(value_pct) or not 5.0 <= value_pct <= 95.0:
            raise ValueError("gripper target must be finite and between 5 and 95 percent")
        self.gripper = float(value_pct)
        return self.gripper


@dataclass
class MoveResult:
    reached: bool      # tip within tolerance of the final target after the motion
    error_m: float     # distance from the final target, meters (nan if nothing was sent)
    sent: bool         # were any commands sent to the backend
    reason: str = ""   # rejection reason, or tracking failure after sending
    settle_steps: int = 0


def min_jerk(s):
    a3 = 10
    a4 = -15
    a5 = 6
    return a3 * s**3 + a4 * s**4 + a5 * s**5


def plan_segment(start_xyz, end_xyz, q0, n):
    start_xyz, end_xyz = np.asarray(start_xyz, float), np.asarray(end_xyz, float)
    s = min_jerk(np.linspace(0, 1, n))
    points = start_xyz + s[:, None] * (end_xyz - start_xyz)
    qs, ok = solve_path(points, q0)
    return qs, ok, points


def reached(q, target, tol=REACH_TOL_M):
    tip = forward_kinematics(q)[:3, 3]
    error_m = float(np.linalg.norm(tip - np.asarray(target, float)))
    done = error_m <= tol
    return done, error_m


class CartesianController:
    def __init__(self, backend, q_start, settle_steps=SETTLE_STEPS):
        if not isinstance(settle_steps, (int, np.integer)) or settle_steps < 0:
            raise ValueError("settle_steps must be a nonnegative integer")
        self.backend = backend
        self.q = np.array(q_start, dtype=float)   # where the controller believes the arm is
        self.settle_steps = settle_steps

    def refresh(self):
        """Use live encoder state for planning and displayed Cartesian position."""
        q = np.asarray(self.backend.read(), dtype=float)
        if q.shape != (5,) or not np.isfinite(q).all():
            raise RuntimeError("Invalid measured joint state; motion stopped")
        self.q = q.copy()
        return self.q.copy()

    def tip(self):
        self.refresh()
        return forward_kinematics(self.q)[:3, 3]

    def _execute(self, qs, ok, final_target):
        if not np.isfinite(qs).all():
            return MoveResult(False, float("nan"), False, "nonfinite")
        if not ok.all():
            return MoveResult(False, float("nan"), False, "converge")
        if np.any(qs < Q_MIN) or np.any(qs > Q_MAX):
            return MoveResult(False, float("nan"), False, "limits")
        if np.max(np.abs(np.diff(np.vstack([self.q, qs]), axis=0))) > MAX_STEP_RAD:
            return MoveResult(False, float("nan"), False, "step")
        if hasattr(self.backend, "validate_plan"):
            problems = self.backend.validate_plan(qs)
            if problems:
                return MoveResult(False, float("nan"), False, "; ".join(problems))
        holds = 0
        try:
            for q in qs:
                self.backend.send(q)
            done, error = reached(self.refresh(), final_target)
            # Hold the already validated endpoint, rather than issuing unplanned IK corrections.
            while not done and holds < self.settle_steps:
                self.backend.send(qs[-1])
                holds += 1
                done, error = reached(self.refresh(), final_target)
        finally:
            # Keep the actual state even if execution is interrupted partway through.
            self.refresh()
        done, error = reached(self.q, final_target)
        return MoveResult(done, error, True, "" if done else "tracking", holds)

    def move_to(self, target, n=40):
        target = np.asarray(target, dtype=float)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise ValueError("target must contain three finite Cartesian coordinates")
        if not isinstance(n, (int, np.integer)) or n < 2:
            raise ValueError("n must be an integer of at least 2")
        qs, ok, points = plan_segment(self.tip(), target, self.q, n)
        return self._execute(qs, ok, points[-1])

    def trace(self, points):
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0 or not np.isfinite(points).all():
            raise ValueError("points must be a nonempty array of finite Cartesian coordinates (N, 3)")
        self.refresh()
        qs, ok = solve_path(points, self.q)
        return self._execute(qs, ok, points[-1])
