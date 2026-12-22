"""
SO-101 forward kinematics (Product of Exponentials, space form).

    T_0e(q) = exp([S1] q1) exp([S2] q2) ... exp([S5] q5) M

Frames
------
{0}  base frame, fixed to base_link. x forward, y left, z up (right handed).
     Origin on the base-plate, on the shoulder_pan axis' vertical line is NOT
     assumed: the pan axis passes through (0.0388, 0, 0.0624) in {0}.
{e}  end-effector (TCP) frame = gripper_frame_link of the official model,
     i.e. the fixed-jaw tip. At q = 0 its z axis points along base +x
     (forward), its x axis points down (almost -z).
Positive joint directions at q = 0 (right-hand rule about the axes below):
     pan: TCP moves to -y (clockwise seen from above); lift: upper arm tips
     forward/down; elbow: forearm swings down; wrist_flex: gripper tips down.

Joint order  q = [shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll]
Units        metres and radians.
Zero config  the "new calibration" zero of the official URDF/MJCF, which is
             the LeRobot mid-range pose: upper arm pointing up, forearm
             pointing forward (an L shape), gripper pointing forward.
The gripper jaw joint does not move the TCP frame, so n = 5.

Geometry source: SO-ARM100/Simulation/SO101/so101_new_calib.urdf
(TheRobotStudio). Idealised: all axes are exactly parallel to a base axis
at q = 0, only the 2.789 deg wrist tilt in M is kept.
"""
from __future__ import annotations

import numpy as np

JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]

# Joint limits [rad] from the URDF
Q_MIN = np.array([-1.91986, -1.74533, -1.69, -1.65806, -2.74385])
Q_MAX = np.array([1.91986, 1.74533, 1.69, 1.65806, 2.84121])

# --- Geometry at q = 0, expressed in the base frame {0} [m] -----------------
# (point on each joint axis, unit axis direction)
_JOINTS = [
    # point on axis                          axis w
    (np.array([0.0388353, 0.0, 0.0624]), np.array([0.0, 0.0, -1.0])),        # shoulder_pan
    (np.array([0.0692345, -0.0182778, 0.1166]), np.array([0.0, 1.0, 0.0])),   # shoulder_lift
    (np.array([0.0972345, -0.0182778, 0.22917]), np.array([0.0, 1.0, 0.0])),  # elbow_flex
    (np.array([0.2321345, -0.0182778, 0.23437]), np.array([0.0, 1.0, 0.0])),  # wrist_flex
    (np.array([0.2932345, -0.0001778, 0.23437]), np.array([-1.0, 0.0, 0.0])), # wrist_roll
]

# Home pose M = T_0e(0): TCP position and orientation at q = 0
_WRIST_TILT = 0.0486795  # rad, fixed offset in the wrist_roll mount
_c, _s = np.cos(_WRIST_TILT), np.sin(_WRIST_TILT)
M = np.array(
    [
        [0.0, 0.0, 1.0, 0.39136],
        [_s, _c, 0.0, 0.0],
        [-_c, _s, 0.0, 0.22647],
        [0.0, 0.0, 0.0, 1.0],
    ]
)


# --- Lie-group helpers -------------------------------------------------------
def skew(w: np.ndarray) -> np.ndarray:
    """[w]x, the 3x3 skew-symmetric matrix of w."""
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


def screw_axis(w: np.ndarray, point: np.ndarray) -> np.ndarray:
    """Revolute screw axis S = (w, v) with v = -w x point."""
    return np.concatenate([w, -np.cross(w, point)])


def exp_twist(S: np.ndarray, theta: float) -> np.ndarray:
    """exp([S] theta) in SE(3) for a unit-rotation screw (|w| = 1), Rodrigues."""
    w, v = S[:3], S[3:]
    W = skew(w)
    R = np.eye(3) + np.sin(theta) * W + (1.0 - np.cos(theta)) * (W @ W)
    G = np.eye(3) * theta + (1.0 - np.cos(theta)) * W + (theta - np.sin(theta)) * (W @ W)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = G @ v
    return T


# Screw axes of the 5 joints in the space (base) frame, 6 x 5, columns = S_i
SCREW_AXES = np.column_stack([screw_axis(w, p) for p, w in _JOINTS])


# --- Public API --------------------------------------------------------------
def forward_kinematics(q) -> np.ndarray:
    """Return T_0e (4x4 homogeneous transform) for joint vector q (5,) in rad."""
    q = np.asarray(q, dtype=float).reshape(-1)
    if q.shape[0] != SCREW_AXES.shape[1]:
        raise ValueError(f"q must have {SCREW_AXES.shape[1]} entries, got {q.shape[0]}")
    T = np.eye(4)
    for i, qi in enumerate(q):
        T = T @ exp_twist(SCREW_AXES[:, i], qi)
    return T @ M


def fk_pos_rot(q):
    """Return (p, R): TCP position (3,) in m and rotation matrix R in SO(3)."""
    T = forward_kinematics(q)
    return T[:3, 3].copy(), T[:3, :3].copy()


if __name__ == "__main__":
    np.set_printoptions(precision=5, suppress=True)
    print("Screw axes S (columns = joints):\n", SCREW_AXES)
    print("M =\n", M)
    p, R = fk_pos_rot(np.zeros(5))
    print("q = 0 -> p =", p)
    print("R =\n", R)
