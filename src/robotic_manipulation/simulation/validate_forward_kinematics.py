import os
"""
Validate so101_fk.forward_kinematics against an ACTUAL MuJoCo simulation run
(mj_forward), as distinct from validate_fk.py's hand-rolled MJCF XML parser.
This is the "Simulation Validation" step the project instructions call for.

Also reports the poses tested on real hardware today (home, pan+-20 deg) so
the simulated and measured numbers can be compared side by side.

Usage: python mujoco_validate.py /path/to/SO-ARM100/Simulation/SO101
"""
from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np
from robotic_manipulation.kinematics.forward_kinematics import fk_pos_rot

SIM_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    os.environ.get("SO101_SIM_DIR", "SO-ARM100/Simulation/SO101")
)

POSES = {
    "home (zero)": [0, 0, 0, 0, 0],
    "pan +20 deg": [20, 0, 0, 0, 0],
    "pan -20 deg": [-20, 0, 0, 0, 0],
    "lift +45 deg": [0, 45, 0, 0, 0],
    "elbow +45 deg": [0, 0, 45, 0, 0],
    "general A": [34.4, 28.6, -51.6, 40.1, 63.0],
}


def rot_angle_deg(Ra, Rb):
    A = Ra.T @ Rb
    s = 0.5 * np.linalg.norm([A[2, 1] - A[1, 2], A[0, 2] - A[2, 0], A[1, 0] - A[0, 1]])
    c = (np.trace(A) - 1.0) / 2.0
    return np.degrees(np.arctan2(s, c))


def main():
    model = mujoco.MjModel.from_xml_path(str(SIM_DIR / "so101_new_calib.xml"))
    data = mujoco.MjData(model)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    joint_names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
    qpos_adr = [model.joint(n).qposadr[0] for n in joint_names]

    # Identify the fixed tool-frame offset E between the MJCF site and our
    # URDF-based TCP frame at q=0 (same approach as validate_fk.py).
    def mj_pose(q_deg):
        q = np.deg2rad(q_deg)
        data.qpos[:] = 0.0
        for adr, qi in zip(qpos_adr, q):
            data.qpos[adr] = qi
        mujoco.mj_forward(model, data)
        return data.site_xpos[site_id].copy(), data.site_xmat[site_id].reshape(3, 3).copy()

    p0_mj, R0_mj = mj_pose([0, 0, 0, 0, 0])
    p0_fk, R0_fk = fk_pos_rot(np.zeros(5))
    E = R0_fk.T @ R0_mj

    print(f"{'Pose':20s} {'MuJoCo p [m]':30s} {'dp [mm]':>10s} {'dR [deg]':>10s}")
    worst_p = worst_r = 0.0
    for name, q_deg in POSES.items():
        p_mj, R_mj = mj_pose(q_deg)
        p_fk, R_fk = fk_pos_rot(np.deg2rad(q_deg))
        dp = np.linalg.norm(p_mj - p_fk) * 1000
        dr = rot_angle_deg(R_fk @ E, R_mj)
        worst_p, worst_r = max(worst_p, dp), max(worst_r, dr)
        p_str = "[" + ", ".join(f"{v:.4f}" for v in p_mj) + "]"
        print(f"{name:20s} {p_str:30s} {dp:10.4f} {dr:10.4f}")

    print(f"\nWorst case over {len(POSES)} poses: dp={worst_p:.4f} mm, dR={worst_r:.4f} deg")
    print("PASS" if worst_p < 0.05 and worst_r < 0.01 else "FAIL")


if __name__ == "__main__":
    main()
