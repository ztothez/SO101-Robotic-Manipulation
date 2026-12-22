import os
"""Validate the DLS IK in MuJoCo before anything touches the real arm.

Plan: pick target points, solve IK, set the solved joint angles in the
MuJoCo model, read back where the simulated tip actually is, and compare it
to the target. Also record the error per iteration for the report figure.

Usage (from the repository root):
    python -m robotic_manipulation.simulation.validate_inverse_kinematics /path/to/SO101

Units: meters and radians.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

from robotic_manipulation.kinematics.forward_kinematics import Q_MAX, Q_MIN, forward_kinematics
from robotic_manipulation.planning.inverse_kinematics import solve_ik, solve_ik_restarts

SIM_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    os.environ.get("SO101_SIM_DIR", "SO-ARM100/Simulation/SO101")
)
JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
SITE_NAME = "gripperframe"


def load_sim():
    model = mujoco.MjModel.from_xml_path(str(SIM_DIR / "so101_new_calib.xml"))
    data = mujoco.MjData(model)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, SITE_NAME)
    qpos_adr = [model.joint(name).qposadr[0] for name in JOINT_NAMES]
    return model, data, site_id, qpos_adr


def check_limits(model) -> None:
    for i, name in enumerate(JOINT_NAMES):
        joint_range = model.joint(name).range
        if not np.allclose(joint_range, [Q_MIN[i], Q_MAX[i]]):
            raise ValueError(f"Joint {name} range {joint_range} does not match Q_MIN/Q_MAX.")


def sim_tip(model, data, site_id, qpos_adr, q) -> np.ndarray:
    for i, q_value in enumerate(q):
        data.qpos[qpos_adr[i]] = q_value
    mujoco.mj_forward(model, data)
    return np.copy(data.site_xpos[site_id])


def make_targets(n=8, seed=0):
    rng = np.random.default_rng(seed)
    targets = []
    for _ in range(n):
        q = rng.uniform(Q_MIN, Q_MAX)
        targets.append(forward_kinematics(q)[:3, 3])
    targets.append(np.array([0.2, 0.0, 0.1]))  # Hand-picked point
    return targets


def run_validation(model, data, site_id, qpos_adr, targets):
    q0 = np.clip(np.zeros(5), Q_MIN, Q_MAX)
    distances = []
    for target in targets:
        q, converged, iterations = solve_ik_restarts(target, q0)
        sim_position = sim_tip(model, data, site_id, qpos_adr, q)
        distance_mm = np.linalg.norm(sim_position - target) * 1000
        distances.append(distance_mm)
        print(f"Converged: {converged}, Iterations: {iterations}, Distance (mm): {distance_mm:.3f}")
    return distances


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FIGURE = PROJECT_ROOT / "artifacts/figures/planning/ik_convergence.png"


def plot_convergence(target, q0, path=DEFAULT_FIGURE):
    history_damping_005 = []
    history_damping_05 = []
    solve_ik(target, q0, damping=0.05, history=history_damping_005)
    solve_ik(target, q0, damping=0.5, history=history_damping_05)
    plt.figure()
    plt.semilogy(np.array(history_damping_005) * 1000, label="Damping 0.05")
    plt.semilogy(np.array(history_damping_05) * 1000, label="Damping 0.5")
    plt.xlabel("Iteration")
    plt.ylabel("Position Error (mm)")
    plt.title("Convergence of DLS IK")
    plt.legend()
    plt.savefig(path)
    plt.close()
    return history_damping_005, history_damping_05

def main():
    model, data, site_id, qpos_adr = load_sim()
    check_limits(model)
    targets = make_targets()
    distances = run_validation(model, data, site_id, qpos_adr, targets)
    worst_case_error = max(distances)
    print(f"Worst-case error (mm): {worst_case_error:.3f}")
    q0 = np.clip(np.zeros(5), Q_MIN, Q_MAX)
    plot_convergence(targets[1], q0)
    return 0


if __name__ == "__main__":
    main()
