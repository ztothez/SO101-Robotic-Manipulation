import numpy as np

from robotic_manipulation.kinematics.forward_kinematics import M, Q_MAX, Q_MIN, SCREW_AXES, forward_kinematics, fk_pos_rot


def test_zero_config_is_home_pose():
    assert np.allclose(forward_kinematics(np.zeros(5)), M)


def test_rotation_is_in_so3():
    rng = np.random.default_rng(0)
    for q in rng.uniform(Q_MIN, Q_MAX, size=(100, 5)):
        _, R = fk_pos_rot(q)
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(R), 1.0)


def test_screw_axes_have_unit_rotation_part():
    assert np.allclose(np.linalg.norm(SCREW_AXES[:3], axis=0), 1.0)


def test_pan_by_pi_mirrors_xy_about_pan_axis():
    # Rotating only the pan joint by pi sends the home TCP to the opposite
    # side of the pan axis (0.0388, 0): x -> 2*0.0388353 - x, y -> -y, z unchanged.
    p0, _ = fk_pos_rot(np.zeros(5))
    p1, _ = fk_pos_rot([np.pi, 0, 0, 0, 0])
    assert np.allclose(p1, [2 * 0.0388353 - p0[0], -p0[1], p0[2]], atol=1e-9)


def test_wrong_length_raises():
    try:
        forward_kinematics(np.zeros(4))
    except ValueError:
        return
    raise AssertionError("expected ValueError")
