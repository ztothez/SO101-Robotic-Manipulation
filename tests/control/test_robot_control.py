import numpy as np

from robotic_manipulation.kinematics.forward_kinematics import forward_kinematics
from robotic_manipulation.planning.inverse_kinematics import solve_ik_restarts
from robotic_manipulation.control.robot_control import (MAX_STEP_RAD, CartesianController, SimBackend,
                           min_jerk, plan_segment, reached)
from robotic_manipulation.planning.trajectory import circle_points, max_joint_step

START = np.array([0.2, 0.0, 0.1])


def start_pose():
    q, ok, _ = solve_ik_restarts(START, np.zeros(5))
    assert ok
    return q


def make_controller():
    q = start_pose()
    backend = SimBackend(q)
    return CartesianController(backend, q), backend


def test_min_jerk_endpoints_and_monotonic():
    s = min_jerk(np.linspace(0, 1, 101))
    assert np.isclose(s[0], 0.0) and np.isclose(s[-1], 1.0)
    assert np.all(np.diff(s) >= 0)


def test_min_jerk_starts_and_ends_slowly():
    s = min_jerk(np.linspace(0, 1, 101))
    steps = np.diff(s)
    assert steps[0] < 0.1 * steps[50]
    assert steps[-1] < 0.1 * steps[50]


def test_plan_segment_endpoints_and_smoothness():
    end = np.array([0.2, 0.06, 0.1])
    qs, ok, points = plan_segment(START, end, start_pose(), 40)
    assert qs.shape == (40, 5) and points.shape == (40, 3)
    assert ok.all()
    assert np.allclose(points[0], START) and np.allclose(points[-1], end)
    assert max_joint_step(qs) < MAX_STEP_RAD
    first = np.linalg.norm(points[1] - points[0])
    middle = np.linalg.norm(points[21] - points[20])
    assert first < 0.1 * middle


def test_reached_true_and_false():
    q = start_pose()
    done, err = reached(q, forward_kinematics(q)[:3, 3])
    assert done and err < 1e-9
    off = forward_kinematics(q)[:3, 3] + np.array([0.005, 0.0, 0.0])
    done, err = reached(q, off, tol=0.002)
    assert not done and np.isclose(err, 0.005)


def test_move_to_reaches_target():
    controller, backend = make_controller()
    target = np.array([0.2, 0.05, 0.12])
    result = controller.move_to(target, n=40)
    assert result.sent and result.reached
    assert result.error_m < 1e-3
    assert len(backend.commands) == 40
    assert np.allclose(controller.tip(), target, atol=1e-3)


def test_move_to_unreachable_sends_nothing():
    controller, backend = make_controller()
    result = controller.move_to(np.array([2.0, 0.0, 0.0]), n=40)
    assert not result.sent and not result.reached
    assert result.reason != ""
    assert backend.commands == []


def test_move_to_refuses_steps_that_are_too_big():
    controller, backend = make_controller()
    result = controller.move_to(np.array([0.2, 0.08, 0.1]), n=3)
    assert not result.sent
    assert backend.commands == []


def test_square_as_waypoint_sequence():
    controller, backend = make_controller()
    corners = [[0.2, 0.04, 0.1], [0.2, 0.04, 0.14], [0.2, -0.04, 0.14], [0.2, -0.04, 0.1], [0.2, 0.04, 0.1]]
    for corner in corners:
        result = controller.move_to(np.array(corner), n=40)
        assert result.sent and result.reached
    assert np.allclose(controller.tip(), corners[-1], atol=1e-3)


def test_trace_circle_after_approach():
    controller, backend = make_controller()
    center, radius = np.array([0.2, 0.0, 0.1]), 0.04
    circle = circle_points(center, radius, 60)
    assert controller.move_to(circle[0], n=40).reached
    before = len(backend.commands)
    result = controller.trace(circle)
    assert result.sent and result.reached
    assert len(backend.commands) - before == 60
    assert max_joint_step(np.array(backend.commands)) < MAX_STEP_RAD


def test_move_outside_workspace_is_refused_even_with_small_steps():
    # 0.48 m forward is just beyond the arm's reach. With 300 points every joint step is small,
    # so only the "IK did not converge" check can stop this move.
    controller, backend = make_controller()
    result = controller.move_to(np.array([0.48, 0.0, 0.1]), n=300)
    assert not result.sent and not result.reached
    assert "converge" in result.reason
    assert backend.commands == []


def test_planning_starts_from_live_measurement_after_external_motion():
    controller, backend = make_controller()
    measured = controller.q + np.array([0.03, -0.02, 0.01, 0.0, 0.0])
    backend._q = measured.copy()
    target = forward_kinematics(measured)[:3, 3] + [0.0, 0.01, 0.0]
    result = controller.move_to(target)
    assert result.reached
    assert np.allclose(backend.commands[0], measured)
    assert np.allclose(controller.q, backend.read())


def test_endpoint_hold_allows_a_lagging_backend_to_settle():
    class LaggingBackend(SimBackend):
        def send(self, q):
            self.commands.append(np.array(q).copy())
            self._q += 0.15 * (q - self._q)

    q = start_pose()
    backend = LaggingBackend(q)
    controller = CartesianController(backend, q)
    target = START + [0.0, 0.04, 0.0]
    result = controller.move_to(target, n=40)
    assert result.reached and result.settle_steps > 0
    assert result.settle_steps <= controller.settle_steps
    assert result.error_m <= 0.002
    assert np.allclose(controller.q, backend.read())
    assert all(np.allclose(q, backend.commands[39]) for q in backend.commands[40:])


def test_stuck_backend_has_bounded_settling_and_preserves_measured_state():
    class StuckBackend(SimBackend):
        def send(self, q):
            self.commands.append(np.array(q).copy())

    q = start_pose()
    backend = StuckBackend(q)
    controller = CartesianController(backend, q, settle_steps=3)
    result = controller.move_to(START + [0.0, 0.02, 0.0])
    assert result.sent and not result.reached
    assert result.reason == "tracking" and result.settle_steps == 3
    assert len(backend.commands) == 43
    assert np.allclose(controller.q, q)


def test_invalid_cartesian_inputs_send_nothing():
    import pytest

    controller, backend = make_controller()
    for target in ([float("nan"), 0, 0], [float("inf"), 0, 0], [0, 0]):
        with pytest.raises(ValueError):
            controller.move_to(target)
    for points in ([], [[0, 0]], [[0, float("nan"), 0]]):
        with pytest.raises(ValueError):
            controller.trace(points)
    for n in (0, 1, 2.5):
        with pytest.raises(ValueError):
            controller.move_to(START, n=n)
    assert backend.commands == []


def test_invalid_encoder_state_stops_before_sending():
    import pytest

    controller, backend = make_controller()
    backend._q[0] = np.nan
    with pytest.raises(RuntimeError, match="measured joint state"):
        controller.move_to(START)
    assert backend.commands == []


def test_interruption_keeps_last_measured_state():
    import pytest

    class InterruptedBackend(SimBackend):
        def send(self, q):
            super().send(q)
            if len(self.commands) == 10:
                raise KeyboardInterrupt

    q = start_pose()
    backend = InterruptedBackend(q)
    controller = CartesianController(backend, q)
    with pytest.raises(KeyboardInterrupt):
        controller.move_to(START + [0, 0.02, 0])
    assert np.allclose(controller.q, backend.read())
    assert len(backend.commands) == 10
