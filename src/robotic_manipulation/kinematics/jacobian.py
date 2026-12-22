"""Jacobians of the SO-101 (space form, Product of Exponentials).

The space Jacobian relates joint velocities to the spatial velocity of the end-effector.
The position Jacobian relates joint velocities to the linear velocity of the end-effector.

Joint order q = [shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll], rad.
Twist order (angular, linear), same as SCREW_AXES = (w, v).
"""
from __future__ import annotations

import numpy as np

from robotic_manipulation.kinematics.forward_kinematics import SCREW_AXES, exp_twist, forward_kinematics, skew

def adjoint(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    p = T[:3, 3]
    return np.block([
        [R, np.zeros((3, 3))],
        [skew(p) @ R, R]
    ])

def space_jacobian(q) -> np.ndarray:
    T = np.eye(4)
    J = np.zeros((6, 5))
    for i in range(5):
        J[:, i] = adjoint(T) @ SCREW_AXES[:, i]
        T = T @ exp_twist(SCREW_AXES[:, i], q[i])
    return J

def position_jacobian(q) -> np.ndarray:
    J_s = space_jacobian(q)
    p_tcp = forward_kinematics(q)[:3, 3]
    J_p = np.zeros((3, 5))
    J_p = J_s[3:, :] - skew(p_tcp) @ J_s[:3, :]
    return J_p
