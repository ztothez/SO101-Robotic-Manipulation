
import numpy as np
import pytest

from robotic_manipulation.hardware import lerobot_demo as demo
from robotic_manipulation.kinematics.forward_kinematics import JOINT_NAMES, forward_kinematics
from robotic_manipulation.control.robot_control import CartesianController, SimBackend

Q_HOME = np.zeros(5)
HOME_TIP = forward_kinematics(Q_HOME)[:3, 3]
HOME_DEG = np.array([30.7, -0.5, 6.4, -1.2, 0.0])  # the L pose readings of the saved calibration


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(demo, "wait_or_quit", lambda keyboard, seconds: None)


class FakeArm:
    """Fake robot and bus in one. follows=False makes it ignore every command."""

    def __init__(self, start, follows=True):
        self.pos = dict(zip(JOINT_NAMES, map(float, start)))
        self.sent = []
        self.follows = follows

    def sync_read(self, register, names, num_retry=0):
        return dict(self.pos)

    def send_action(self, action):
        self.sent.append(dict(action))
        if self.follows:
            for key, value in action.items():
                self.pos[key.removesuffix(".pos")] = float(value)


# ---- mission_steps -------------------------------------------------------------------

def test_small_mission_goes_out_and_back():
    steps = demo.mission_steps("small", HOME_TIP)
    assert [s[0] for s in steps] == ["move", "move"]
    assert np.allclose(steps[0][1], HOME_TIP + [0.0, demo.SMALL_MOVE_M, 0.0])
    assert np.allclose(steps[1][1], HOME_TIP)


def test_circle_mission_structure():
    steps = demo.mission_steps("circle", HOME_TIP)
    assert [s[0] for s in steps] == ["move", "trace", "move"]
    circle = steps[1][1]
    assert circle.shape == (demo.CIRCLE_N, 3)
    assert np.allclose(circle[0], circle[-1])
    assert np.allclose(circle[:, 0], demo.CENTER[0])
    assert np.allclose(steps[0][1], circle[0])
    assert steps[0][2] == demo.APPROACH_N
    assert np.allclose(steps[2][1], HOME_TIP)


def test_square_mission_corners():
    steps = demo.mission_steps("square", HOME_TIP)
    assert [s[0] for s in steps] == ["move"] * 6
    corners = np.array([s[1] for s in steps[:5]])
    assert np.allclose(corners[:, 0], demo.CENTER[0])
    assert np.allclose(corners[:4].mean(axis=0), demo.CENTER)
    sides = np.linalg.norm(np.diff(corners[1:], axis=0), axis=1)
    assert np.allclose(sides, 2 * demo.HALF_SIDE)
    assert np.allclose(corners[0], corners[-1])
    assert np.allclose(steps[5][1], HOME_TIP)


def test_unknown_shape_raises():
    with pytest.raises(ValueError):
        demo.mission_steps("hexagon", HOME_TIP)


# ---- run_mission ---------------------------------------------------------------------

def test_run_mission_small_sends_every_point_and_returns_home():
    backend = SimBackend(Q_HOME)
    controller = CartesianController(backend, Q_HOME)
    lines = []
    demo.run_mission(controller, demo.mission_steps("small", HOME_TIP), report=lines.append)
    assert len(backend.commands) == 60
    assert np.allclose(controller.tip(), HOME_TIP, atol=1e-3)
    assert len(lines) == 2


def test_run_mission_stops_when_controller_refuses():
    backend = SimBackend(Q_HOME)
    controller = CartesianController(backend, Q_HOME)
    with pytest.raises(RuntimeError, match="refused"):
        demo.run_mission(controller, [("move", np.array([2.0, 0.0, 0.0]), 40)])
    assert backend.commands == []


# ---- HardwareBackend -----------------------------------------------------------------

def test_backend_send_converts_steps_and_logs():
    arm = FakeArm(HOME_DEG)
    log = []
    backend = demo.HardwareBackend(arm, arm, None, HOME_DEG, 0.25, log)
    q = np.array([0.1, -0.2, 0.3, 0.0, 0.0])
    backend.send(q)
    target = np.rad2deg(q) + HOME_DEG
    steps = max(5, int(np.ceil(np.max(np.abs(target - HOME_DEG)) / demo.MAX_STEP_DEG)))
    assert len(arm.sent) == steps
    last = np.array([arm.sent[-1][f"{n}.pos"] for n in JOINT_NAMES])
    assert np.allclose(last, target)
    first = np.array([arm.sent[0][f"{n}.pos"] for n in JOINT_NAMES])
    assert np.allclose(first, HOME_DEG + (target - HOME_DEG) / steps)
    commands = np.array([[a[f"{n}.pos"] for n in JOINT_NAMES] for a in arm.sent])
    assert np.max(np.abs(np.diff(np.vstack([HOME_DEG, commands]), axis=0))) <= demo.MAX_STEP_DEG
    assert len(log) == 1 and np.allclose(log[0][1], target)


def test_backend_read_returns_model_angles():
    start = HOME_DEG + np.array([5.0, -3.0, 2.0, 1.0, 0.0])
    arm = FakeArm(start)
    backend = demo.HardwareBackend(arm, arm, None, HOME_DEG, 0.25, [])
    assert np.allclose(backend.read(), np.deg2rad(start - HOME_DEG))


def test_backend_aborts_when_arm_does_not_follow():
    arm = FakeArm(HOME_DEG, follows=False)
    backend = demo.HardwareBackend(arm, arm, None, HOME_DEG, 0.25, [])
    with pytest.raises(RuntimeError, match="not following"):
        backend.send(np.deg2rad([20.0, 0.0, 0.0, 0.0, 0.0]))


# ---- tip_error_summary ---------------------------------------------------------------

def test_tip_error_summary_reports_zero_for_perfect_tracking(capsys):
    cmd = HOME_DEG + np.array([5.0, -20.0, 10.0, 0.0, 0.0])
    demo.tip_error_summary([(0, cmd, cmd.copy())], HOME_DEG)
    assert "0.0 mm" in capsys.readouterr().out


def test_tip_error_summary_reports_a_real_error(capsys):
    cmd = HOME_DEG + np.array([0.0, -20.0, 30.0, 0.0, 0.0])
    meas = cmd + np.array([0.0, 4.0, 3.0, 0.0, 0.0])
    demo.tip_error_summary([(0, cmd, meas)], HOME_DEG)
    out = capsys.readouterr().out
    assert "mean" in out and "0.0 mm" not in out


# ---- dry_run and execute_mission -------------------------------------------------------

LOW = HOME_DEG - np.array([90.0, 110.0, 100.0, 110.0, 180.0])
HIGH = HOME_DEG + np.array([50.0, 110.0, 100.0, 110.0, 180.0])


def test_dry_run_plans_the_small_mission_and_finds_no_problems():
    planned, problems = demo.dry_run("small", HOME_DEG, LOW, HIGH)
    assert planned.shape == (60, 5)
    assert problems == []
    assert np.allclose(planned[-1], HOME_DEG, atol=0.2)  # the mission ends back at the L pose


def test_dry_run_reports_readings_outside_the_saved_range():
    tight_low = HOME_DEG - 0.1
    tight_high = HOME_DEG + 0.1
    planned, problems = demo.dry_run("small", HOME_DEG, tight_low, tight_high)
    assert len(problems) > 0


def test_execute_mission_drives_the_arm_and_logs_every_point():
    arm = FakeArm(HOME_DEG)
    log = []
    demo.execute_mission(arm, arm, None, HOME_DEG, 0.25, log, "small")
    assert len(log) == 60
    assert len(arm.sent) == 60 * 5
    final = np.array([arm.pos[n] for n in JOINT_NAMES])
    assert np.allclose(final, HOME_DEG, atol=0.2)


def test_mission_stops_on_missed_target_before_grasping():
    class StuckBackend(SimBackend):
        def send(self, q):
            self.commands.append(np.array(q).copy())

    backend = StuckBackend(Q_HOME)
    controller = CartesianController(backend, Q_HOME, settle_steps=2)
    steps = [("move", HOME_TIP + [0, 0.01, 0], 30), ("grip", 10.0)]
    with pytest.raises(RuntimeError, match="missed its Cartesian target"):
        demo.run_mission(controller, steps)
    assert not hasattr(backend, "gripper")
    assert len(backend.commands) == 32


def test_interactive_plan_outside_calibration_sends_nothing():
    from robotic_manipulation.control.interactive_control import execute_command

    arm = FakeArm(HOME_DEG)
    backend = demo.HardwareBackend(arm, arm, None, HOME_DEG, 0.04, [],
                                   low=HOME_DEG - 0.05, high=HOME_DEG + 0.05)
    controller = CartesianController(backend, Q_HOME)
    reports = []
    target = HOME_TIP + [0, 0.01, 0]
    execute_command(controller, "goto", list(map(str, target)), HOME_TIP, report=reports.append)
    assert arm.sent == []
    assert "outside" in reports[0]


def test_compensation_saturates_at_calibrated_limits_and_logs_nominal_target():
    arm = FakeArm(HOME_DEG)
    log = []
    backend = demo.HardwareBackend(arm, arm, None, HOME_DEG, 0.04, log, compensate=True,
                                   low=HOME_DEG - 0.2, high=HOME_DEG + 0.2)
    backend._trim[:] = 4.0
    backend.send(Q_HOME)
    sent = np.array([[action[f"{n}.pos"] for n in JOINT_NAMES] for action in arm.sent])
    assert np.all(sent <= HOME_DEG + 0.2) and np.all(sent >= HOME_DEG - 0.2)
    assert np.all(np.abs(backend._trim) <= 0.2 + 1e-12)
    assert np.allclose(log[0][1], HOME_DEG)


@pytest.mark.parametrize("q", [np.full(5, np.nan), np.full(5, np.inf), np.full(5, 10.0)])
def test_invalid_hardware_command_is_rejected_before_sending(q):
    arm = FakeArm(HOME_DEG)
    backend = demo.HardwareBackend(arm, arm, None, HOME_DEG, 0.04, [])
    with pytest.raises(RuntimeError, match="rejected"):
        backend.send(q)
    assert arm.sent == []


def test_q_abort_uses_cbreak_and_restores_terminal(monkeypatch):
    import os
    import pty
    import termios

    master, slave = pty.openpty()
    original = termios.tcgetattr(slave)
    arm = FakeArm(HOME_DEG)
    backend = demo.HardwareBackend(arm, arm, slave, HOME_DEG, 0.04, [])

    def abort(keyboard, seconds):
        assert not termios.tcgetattr(keyboard)[3] & termios.ICANON
        from robotic_manipulation.hardware.arm_io import wait_or_quit
        os.write(master, b"q")
        wait_or_quit(keyboard, 0.1)
        pytest.fail("q did not abort motion without Enter")

    monkeypatch.setattr(demo, "wait_or_quit", abort)
    try:
        with pytest.raises(KeyboardInterrupt):
            backend.send(Q_HOME)
        assert termios.tcgetattr(slave) == original
    finally:
        os.close(slave)
        os.close(master)


@pytest.mark.parametrize("shape", ["circle", "square", "utu", "pick_place"])
def test_compensated_missions_with_simulated_joint_bias(shape):
    class BiasedArm(FakeArm):
        def __init__(self):
            super().__init__(HOME_DEG)
            self.pos["gripper"] = 50.0

        def send_action(self, action):
            super().send_action(action)
            # A deterministic encoder lag model, not a physical robot accuracy claim.
            for name, bias in (("shoulder_lift", 1.0), ("elbow_flex", 0.5)):
                if f"{name}.pos" in action:
                    self.pos[name] -= bias

    arm = BiasedArm()
    log = []
    # Gripper ramp waiting belongs to arm_io rather than demo.
    from unittest.mock import patch
    with patch("robotic_manipulation.hardware.arm_io.wait_or_quit", lambda *args: None):
        demo.execute_mission(arm, arm, None, HOME_DEG, 0.04, log, shape,
                             compensate=True, low=LOW, high=HIGH)
    measured = np.deg2rad(np.array([arm.pos[n] for n in JOINT_NAMES]) - HOME_DEG)
    error = np.linalg.norm(forward_kinematics(measured)[:3, 3] - HOME_TIP)
    assert error <= 0.002
    assert len(log) > 0
    for action in arm.sent:
        for i, name in enumerate(JOINT_NAMES):
            if f"{name}.pos" in action:
                assert LOW[i] <= action[f"{name}.pos"] <= HIGH[i]
