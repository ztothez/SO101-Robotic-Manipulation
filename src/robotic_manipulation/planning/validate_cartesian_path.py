"""Simulate a full Cartesian path (approach line + circle) in MuJoCo.

This is the last gate before hardware: the path must be reachable, smooth,
inside joint limits, and match the target in the simulator.

Usage (from the repository root):
    python -m robotic_manipulation.planning.validate_cartesian_path /path/to/SO101

Units: meters and radians.
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from robotic_manipulation.kinematics.forward_kinematics import Q_MAX, Q_MIN, forward_kinematics
from robotic_manipulation.simulation.validate_inverse_kinematics import check_limits, load_sim, sim_tip
from robotic_manipulation.planning.trajectory import (circle_points, line_points, max_joint_step,
                        solve_path)

CENTER = np.array([0.2, 0.0, 0.1])
RADIUS = 0.04
N_CIRCLE = 60
N_APPROACH = 40

# Hardware gate thresholds (rad, mm). Choose and justify them in the report.
MAX_STEP_RAD = 0.05
MAX_SIM_ERROR_MM = 1.0


def build_path(q_start):
    circle = circle_points(CENTER, RADIUS, N_CIRCLE)
    p_start = forward_kinematics(q_start)[:3, 3]
    approach = line_points(p_start, circle[0], N_APPROACH)
    points = np.vstack((approach, circle))
    return points, N_APPROACH


def run_path(model, data, site_id, qpos_adr, points, q_start):
    qs, ok = solve_path(points, q_start)
    sim_positions = np.array([sim_tip(model, data, site_id, qpos_adr, q) for q in qs])
    return qs, ok, sim_positions


def gate(qs, ok, points, sim_positions) -> dict:
    all_converged = np.all(ok)
    in_limits = np.all((qs >= Q_MIN - 1e-12) & (qs <= Q_MAX + 1e-12))
    max_step_rad = max_joint_step(qs)
    max_sim_err_mm = np.max(np.linalg.norm(sim_positions - points, axis=1) * 1000)
    passed = all_converged and in_limits and max_step_rad <= MAX_STEP_RAD and max_sim_err_mm <= MAX_SIM_ERROR_MM
    print(f"All converged: {all_converged}")
    print(f"In limits: {in_limits}")
    print(f"Max joint step (rad): {max_step_rad:.6f}")
    print(f"Max sim error (mm): {max_sim_err_mm:.3f}")
    print(f"Passed: {passed}")
    return {
        "all_converged": all_converged,
        "in_limits": in_limits,
        "max_step_rad": max_step_rad,
        "max_sim_err_mm": max_sim_err_mm,
        "passed": passed,
    }

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FIGURE = PROJECT_ROOT / "artifacts/figures/planning/cartesian_circle_path.png"
DEFAULT_TRAJECTORY = PROJECT_ROOT / "data/trajectories/circle_joint_angles.csv"


def plot_path(points, sim_positions, n_approach, path=DEFAULT_FIGURE):
    import matplotlib.pyplot as plt

    plt.figure()
    plt.plot(points[n_approach:, 1], points[n_approach:, 2], 'r-', label='Target')
    plt.plot(sim_positions[n_approach:, 1], sim_positions[n_approach:, 2], 'b-o', label='Simulated')
    plt.axis("equal")
    plt.xlabel("Y (m)")
    plt.ylabel("Z (m)")
    plt.title("Circle Path")
    plt.legend()
    plt.savefig(path)
    plt.close()


def save_joint_angles(qs, path=DEFAULT_TRAJECTORY):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joint_names = [f"joint_{i}" for i in range(qs.shape[1])]
    header = ",".join(joint_names)
    np.savetxt(path, qs, delimiter=",", header=header, comments="")
    return path


def main():
    model, data, site_id, qpos_adr = load_sim()
    check_limits(model)
    q_start = np.clip(np.zeros(5), Q_MIN, Q_MAX)
    points, n_approach = build_path(q_start)
    qs, ok, sim_positions = run_path(model, data, site_id, qpos_adr, points, q_start)
    gate_results = gate(qs, ok, points, sim_positions)
    plot_path(points, sim_positions, n_approach)
    save_joint_angles(qs)
    if gate_results["passed"]:
        print("PASS")
    else:
        print("FAIL")

if __name__ == "__main__":
    main()
