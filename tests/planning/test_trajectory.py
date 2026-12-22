import numpy as np

from robotic_manipulation.kinematics.forward_kinematics import Q_MAX, Q_MIN
from robotic_manipulation.planning.inverse_kinematics import solve_ik_restarts
from robotic_manipulation.planning.trajectory import (circle_points, line_points, max_joint_step,
                        solve_path, tracking_error)

START = np.array([0.2, 0.0, 0.1])


def start_pose():
    q, ok, _ = solve_ik_restarts(START, np.clip(np.zeros(5), Q_MIN, Q_MAX))
    assert ok
    return q


def test_line_points_endpoints_and_count():
    pts = line_points(START, np.array([0.2, 0.1, 0.1]), 50)
    assert pts.shape == (50, 3)
    assert np.allclose(pts[0], START)
    assert np.allclose(pts[-1], [0.2, 0.1, 0.1])


def test_path_is_tracked_and_smooth():
    pts = line_points(START, np.array([0.2, 0.1, 0.1]), 50)
    qs, ok = solve_path(pts, start_pose())
    assert qs.shape == (50, 5)
    assert ok.all()
    assert tracking_error(qs, pts) < 1e-3
    assert max_joint_step(qs) < 0.05


def test_path_respects_joint_limits():
    pts = line_points(START, np.array([0.2, 0.0, 0.2]), 50)
    qs, _ = solve_path(pts, start_pose())
    assert np.all(qs >= Q_MIN - 1e-12) and np.all(qs <= Q_MAX + 1e-12)


def test_circle_closes():
    pts = circle_points(START, 0.04, 40)
    assert pts.shape == (40, 3)
    assert np.allclose(pts[0], pts[-1])
    assert np.allclose(pts[:, 0], START[0])
