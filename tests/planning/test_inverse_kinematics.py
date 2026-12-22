import numpy as np

from robotic_manipulation.kinematics.forward_kinematics import Q_MAX, Q_MIN, forward_kinematics
from robotic_manipulation.planning.inverse_kinematics import solve_ik, solve_ik_restarts

TOL = 1e-3  # 1 mm


def tip(q):
    return forward_kinematics(q)[:3, 3]


def test_plain_solver_converges_often():
    # one start can stall in a local minimum at the joint limits
    rng = np.random.default_rng(1)
    ok = 0
    for _ in range(30):
        q_goal = rng.uniform(Q_MIN, Q_MAX)
        q, converged, _ = solve_ik(tip(q_goal), rng.uniform(Q_MIN, Q_MAX))
        if converged:
            ok += 1
            assert np.linalg.norm(tip(q) - tip(q_goal)) < TOL
    assert ok >= 18


def test_restarts_reach_all_reachable_targets():
    rng = np.random.default_rng(1)
    for _ in range(30):
        q_goal = rng.uniform(Q_MIN, Q_MAX)
        q, converged, _ = solve_ik_restarts(tip(q_goal), rng.uniform(Q_MIN, Q_MAX))
        assert converged
        assert np.linalg.norm(tip(q) - tip(q_goal)) < TOL


def test_result_respects_joint_limits():
    rng = np.random.default_rng(2)
    for _ in range(20):
        q, _, _ = solve_ik(tip(rng.uniform(Q_MIN, Q_MAX)), rng.uniform(Q_MIN, Q_MAX))
        assert np.all(q >= Q_MIN - 1e-12) and np.all(q <= Q_MAX + 1e-12)


def test_unreachable_target_fails_gracefully():
    q0 = 0.5 * (Q_MIN + Q_MAX)
    q, converged, n_iter = solve_ik(np.array([2.0, 0.0, 0.0]), q0)
    assert not converged
    assert np.all(np.isfinite(q))
    assert n_iter <= 200


def test_survives_singular_start():
    # q0 = zeros is the L pose. Reach for a point near the arm's base axis,
    # where the Jacobian is badly conditioned.
    q0 = np.clip(np.zeros(5), Q_MIN, Q_MAX)
    q, _, _ = solve_ik(np.array([0.02, 0.0, 0.25]), q0)
    assert np.all(np.isfinite(q))


def test_restarts_fail_gracefully_on_unreachable():
    q, converged, _ = solve_ik_restarts(np.array([2.0, 0.0, 0.0]), 0.5 * (Q_MIN + Q_MAX))
    assert not converged
    assert np.all(np.isfinite(q))
