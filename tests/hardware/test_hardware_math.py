import numpy as np

from robotic_manipulation.hardware.hardware_math import check_path_safe, load_path, to_readings

HOME = np.array([25.0, -0.2, 5.2, 4.2, 0.0])
LOW = HOME - 90.0
HIGH = HOME + 90.0


def test_load_path_roundtrip(tmp_path):
    qs = np.random.default_rng(0).uniform(-1, 1, (7, 5))
    f = tmp_path / "p.csv"
    np.savetxt(f, qs, delimiter=",", header="a,b,c,d,e", comments="")
    assert np.allclose(load_path(f), qs)
    assert load_path(f).shape == (7, 5)


def test_zero_model_pose_is_home():
    r = to_readings(np.zeros((3, 5)), HOME)
    assert np.allclose(r, HOME)


def test_to_readings_converts_radians_to_degrees():
    qs = np.zeros((1, 5))
    qs[0, 1] = np.pi / 2
    r = to_readings(qs, HOME)
    assert np.isclose(r[0, 1], HOME[1] + 90.0)


def test_safe_path_has_no_problems():
    r = np.linspace(HOME, HOME + 10, 20)
    assert check_path_safe(r, LOW, HIGH) == []


def test_flags_out_of_range():
    r = np.tile(HOME, (5, 1))
    r[3, 2] = HIGH[2] + 1
    assert len(check_path_safe(r, LOW, HIGH)) >= 1


def test_flags_big_step():
    r = np.tile(HOME, (5, 1))
    r[2:, 0] += 10.0
    assert len(check_path_safe(r, LOW, HIGH, max_step_deg=3.0)) >= 1


def test_flags_nan():
    r = np.tile(HOME, (5, 1))
    r[1, 4] = np.nan
    assert len(check_path_safe(r, LOW, HIGH)) >= 1
