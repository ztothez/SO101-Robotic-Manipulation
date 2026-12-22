"""Checks for jacobian.py. Run:  python -m pytest test_jacobian.py -q"""
import numpy as np

from robotic_manipulation.kinematics.forward_kinematics import SCREW_AXES, Q_MAX, Q_MIN, forward_kinematics
from robotic_manipulation.kinematics.jacobian import position_jacobian, space_jacobian


def test_space_jacobian_at_zero_is_screw_axes():
    # With every earlier joint at zero, column i is just S_i.
    assert np.allclose(space_jacobian(np.zeros(5)), SCREW_AXES, atol=1e-12)


def test_position_jacobian_matches_finite_differences():
    rng = np.random.default_rng(0)
    d = 1e-6
    for _ in range(20):
        q = rng.uniform(Q_MIN, Q_MAX)
        numeric = np.zeros((3, 5))
        for i in range(5):
            dq = np.zeros(5)
            dq[i] = d
            numeric[:, i] = (forward_kinematics(q + dq)[:3, 3] - forward_kinematics(q - dq)[:3, 3]) / (2 * d)
        assert np.allclose(position_jacobian(q), numeric, atol=1e-6)


def test_shapes():
    assert space_jacobian(np.zeros(5)).shape == (6, 5)
    assert position_jacobian(np.zeros(5)).shape == (3, 5)
