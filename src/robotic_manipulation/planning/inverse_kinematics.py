"""Damped least squares (DLS) position IK for the SO-101.

Goal: find joint angles q (5,) so the tool tip reaches a target position
(3,) in the base frame. 3 equations, 5 unknowns, so there are many
solutions. DLS picks a small, well-behaved step toward one of them.

Units: meters and radians, same as forward_kinematics.py.
"""
import numpy as np

from robotic_manipulation.kinematics.forward_kinematics import Q_MAX, Q_MIN, forward_kinematics
from robotic_manipulation.kinematics.jacobian import position_jacobian


def position_error(q, target) -> np.ndarray:
    current = forward_kinematics(q)[:3, 3]
    return target - current

def dls_step(J, error, damping) -> np.ndarray:
    JJT = J @ J.T
    lambda_I = (damping ** 2) * np.eye(JJT.shape[0])
    dq = J.T @ np.linalg.solve(JJT + lambda_I, error)
    return dq

def clamp_to_limits(q) -> np.ndarray:
    return np.clip(q, Q_MIN, Q_MAX)


def solve_ik(target, q0, damping=0.05, tol=1e-4, max_iter=200, max_step=0.2, history=None):
    q = q0
    for i in range(max_iter):
        error = position_error(q, target)
        if history is not None:
            history.append(np.linalg.norm(error))
        if np.linalg.norm(error) < tol:
            return q, True, i
        J = position_jacobian(q)
        dq = dls_step(J, error, damping)
        if np.max(np.abs(dq)) > max_step:
            dq *= max_step / np.max(np.abs(dq))
        q = clamp_to_limits(q + dq)
    return q, False, max_iter

def solve_ik_restarts(target, q0, n_restarts=10, seed=0):
    """Try solve_ik from q0, then from random poses until one converges.

    Returns (q, converged, total_iterations).
    """
    rng = np.random.default_rng(seed)
    q, converged, total_iterations = solve_ik(target, q0)
    for _ in range(n_restarts):
        if converged:
            break
        new_start = rng.uniform(Q_MIN, Q_MAX)
        q, converged, iterations = solve_ik(target, new_start)
        total_iterations += iterations
    return q, converged, total_iterations