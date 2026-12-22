"""Cartesian paths for the SO-101: waypoints in, joint angles out.

A path is a list of tip positions (m). We solve IK for each point, starting
from the previous solution (a "warm start"), so the arm moves smoothly
instead of jumping between different IK solutions.

Units: meters and radians.
"""
import numpy as np

from robotic_manipulation.kinematics.forward_kinematics import Q_MAX, Q_MIN, forward_kinematics
from robotic_manipulation.planning.inverse_kinematics import solve_ik, solve_ik_restarts


def line_points(start, end, n) -> np.ndarray:
    return np.linspace(start, end, n)


def solve_path(points, q0):
    qs = []
    ok = []
    q = q0
    for point in points:
        q, converged, _ = solve_ik(point, q)
        qs.append(q.copy())
        ok.append(converged)
    return np.array(qs), np.array(ok)


def max_joint_step(qs) -> float:
    diff = np.diff(qs, axis=0)
    return np.max(np.abs(diff))


def tracking_error(qs, points) -> float:
    fk_positions = np.array([forward_kinematics(q)[:3, 3] for q in qs])
    distances = np.linalg.norm(fk_positions - points, axis=1)
    return np.max(distances)


def circle_points(center, radius, n) -> np.ndarray:
    angles = np.linspace(0, 2 * np.pi, n)
    y = center[1] + radius * np.cos(angles)
    z = center[2] + radius * np.sin(angles)
    x = np.full_like(y, center[0])
    return np.column_stack((x, y, z))

