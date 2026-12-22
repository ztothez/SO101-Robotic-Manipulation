"""Feedback and completion tests using a deliberately slow, capped gripper."""
import numpy as np
import pytest

from robotic_manipulation.hardware import arm_io
from robotic_manipulation.hardware import lerobot_demo as demo
from robotic_manipulation.control.robot_control import CartesianController, SimBackend


class SlowGripper:
    def __init__(self, opening=1.65, speed=1.5, blocked_at=None):
        self.opening = opening
        self.speed = speed
        self.blocked_at = blocked_at
        self.commands = []

    def sync_read(self, register, names, num_retry=0):
        return {"gripper": self.opening}

    def send_action(self, action):
        goal = action["gripper.pos"]
        self.commands.append((self.opening, goal))
        # Emulate both the SDK cap and lag: a ramp that outruns feedback cannot work.
        assert abs(goal - self.opening) <= arm_io.GRIPPER_STEP_PCT + 1e-10
        self.opening += float(np.clip(goal - self.opening, -self.speed, self.speed))
        if self.blocked_at is not None:
            self.opening = max(self.opening, self.blocked_at)


@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    monkeypatch.setattr(arm_io, "wait_or_quit", lambda *args: None)


@pytest.mark.parametrize("start,target", [(1.65, 85.0), (85.0, 10.0)])
def test_slow_gripper_reaches_target_from_feedback(start, target):
    arm = SlowGripper(opening=start)
    measured = arm_io.set_gripper(arm, arm, None, target)
    assert len(arm.commands) > 10
    assert abs(measured - target) <= arm_io.GRIPPER_TOL_PCT
    assert measured == arm.opening
    assert all(0 <= goal <= 100 for _, goal in arm.commands)
    assert arm.commands[-1][1] == measured  # hold the measured opening after completion


def test_blocked_closure_stops_without_claiming_grasp():
    arm = SlowGripper(opening=85.0, blocked_at=35.0)
    with pytest.raises(RuntimeError, match="stalled.*grasp has not been verified"):
        arm_io.set_gripper(arm, arm, None, 10.0)
    assert arm.opening == 35.0
    assert len(arm.commands) < arm_io.GRIPPER_MAX_COMMANDS
    assert arm.commands[-1][1] == arm.opening


def test_stuck_opening_fails_with_measured_error():
    arm = SlowGripper(speed=0.0)
    with pytest.raises(RuntimeError, match="target=85.0%, measured=1.6%"):
        arm_io.set_gripper(arm, arm, None, 85.0)
    assert len(arm.commands) == arm_io.GRIPPER_STALL_COMMANDS + 1


def test_timeout_is_bounded_even_while_progressing(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(arm_io.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(arm_io, "wait_or_quit", lambda *args: clock.__setitem__(0, clock[0] + 0.05))
    arm = SlowGripper(speed=0.1)
    with pytest.raises(RuntimeError, match="timed out"):
        arm_io.set_gripper(arm, arm, None, 85.0, timeout=0.15)
    assert len(arm.commands) <= 5


@pytest.mark.parametrize("target", [np.nan, np.inf, -1.0, 0.0, 100.0])
def test_invalid_target_sends_nothing(target):
    arm = SlowGripper()
    with pytest.raises(ValueError):
        arm_io.set_gripper(arm, arm, None, target)
    assert arm.commands == []


@pytest.mark.parametrize("opening", [np.nan, np.inf, -1.0, 101.0])
def test_invalid_feedback_sends_nothing(opening):
    arm = SlowGripper(opening=opening)
    with pytest.raises(RuntimeError, match="Invalid gripper encoder"):
        arm_io.set_gripper(arm, arm, None, 85.0)
    assert arm.commands == []


def test_q_abort_propagates_without_further_commands(monkeypatch):
    def abort(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(arm_io, "wait_or_quit", abort)
    arm = SlowGripper()
    with pytest.raises(KeyboardInterrupt):
        arm_io.set_gripper(arm, arm, None, 85.0)
    assert len(arm.commands) == 1


def test_failed_grip_prevents_next_cartesian_move():
    arm = SlowGripper(speed=0.0)

    class Backend(SimBackend):
        def set_gripper(self, target):
            return arm_io.set_gripper(arm, arm, None, target)

    backend = Backend(np.zeros(5))
    controller = CartesianController(backend, np.zeros(5))
    with pytest.raises(RuntimeError, match="stalled"):
        demo.run_mission(controller, [("grip", 85.0), ("move", [0.2, 0, 0.1], 80)])
    assert backend.commands == []


def test_mission_reports_verified_opening():
    backend = SimBackend(np.zeros(5))
    controller = CartesianController(backend, np.zeros(5))
    lines = []
    demo.run_mission(controller, [("grip", 85.0)], report=lines.append)
    assert "measured=85.0%, reached=True" in lines[0]


def test_missing_gripper_feedback_is_not_success():
    class UnverifiedBackend(SimBackend):
        def set_gripper(self, target):
            return None

    controller = CartesianController(UnverifiedBackend(np.zeros(5)), np.zeros(5))
    with pytest.raises(RuntimeError, match="not verified"):
        demo.run_mission(controller, [("grip", 85.0)])


class HomingArm(SlowGripper):
    def __init__(self, follows=True, speed=1.5):
        super().__init__(opening=85.0, speed=speed)
        self.angles = np.zeros(5) if follows else np.ones(5) * 10.0
        self.follows = follows
        self.events = []

    def sync_read(self, register, names, num_retry=0):
        if names == ["gripper"]:
            return super().sync_read(register, names, num_retry)
        return dict(zip(arm_io.JOINT_NAMES, self.angles))

    def send_action(self, action):
        if "gripper.pos" in action:
            self.events.append("gripper")
            super().send_action(action)
        else:
            self.events.append("arm")
            if self.follows:
                self.angles = np.array([action[f"{n}.pos"] for n in arm_io.JOINT_NAMES])


def test_homing_closes_gripper_after_arm_is_settled():
    arm = HomingArm()
    result = arm_io.home_slowly(arm, arm, None, np.zeros(5))
    assert np.allclose(result, np.zeros(5))
    assert abs(arm.opening - 10.0) <= arm_io.GRIPPER_TOL_PCT
    first_grip = arm.events.index("gripper")
    assert first_grip > 0
    assert all(event == "arm" for event in arm.events[:first_grip])
    assert all(event == "gripper" for event in arm.events[first_grip:])


def test_failed_arm_homing_does_not_close_gripper():
    arm = HomingArm(follows=False)
    with pytest.raises(RuntimeError, match="Homing ended"):
        arm_io.home_slowly(arm, arm, None, np.zeros(5))
    assert arm.opening == 85.0 and "gripper" not in arm.events


def test_homing_reports_blocked_gripper_as_failure():
    arm = HomingArm(speed=0.0)
    with pytest.raises(RuntimeError, match="Gripper stalled"):
        arm_io.home_slowly(arm, arm, None, np.zeros(5))


def test_interactive_home_closes_gripper_only_after_reaching_home():
    from robotic_manipulation.control.interactive_control import execute_command

    backend = SimBackend(np.zeros(5))
    backend.set_gripper(85.0)
    controller = CartesianController(backend, np.zeros(5))
    home = controller.tip()
    execute_command(controller, "home", [], home, report=lambda *args: None)
    assert backend.gripper == 10.0

    class StuckBackend(SimBackend):
        def send(self, q):
            self.commands.append(np.array(q).copy())

    backend = StuckBackend(np.zeros(5))
    backend.set_gripper(85.0)
    controller = CartesianController(backend, np.zeros(5), settle_steps=0)
    lines = []
    execute_command(controller, "home", [], home + [0.0, 0.01, 0.0], report=lines.append)
    assert backend.gripper == 85.0
    assert "gripper left unchanged" in lines[-1]
