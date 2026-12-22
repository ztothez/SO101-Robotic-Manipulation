import os
"""
Validation of so101_fk.forward_kinematics against independent references.

Reference A  URDF chain      : product of <joint><origin> transforms and Rz(q)
Reference B  MJCF chain      : product of <body pos quat> transforms and Rz(q)
Reference C  planar analytic : hand-derivable closed form for pan = roll = 0
Property checks              : R in SO(3), pan-axis symmetry, joint limits

Usage:  python3 validate_fk.py [path/to/SO101_dir]
Writes: artifacts/reports/kinematics_validation.md and artifacts/figures/kinematics/forward_kinematics_validation.png
"""
from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from robotic_manipulation.kinematics.forward_kinematics import JOINT_NAMES, M, Q_MAX, Q_MIN, SCREW_AXES, exp_twist, forward_kinematics

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ARTIFACTS = PROJECT_ROOT / "artifacts/figures/kinematics"
RESULTS = PROJECT_ROOT / "artifacts/reports"
SIM_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ.get("SO101_SIM_DIR", "SO-ARM100/Simulation/SO101"))
POS_TOL_MM = 0.05  # 50 micrometres
ROT_TOL_DEG = 0.01
ARM_JOINTS = JOINT_NAMES  # 5 joints; gripper jaw does not move the TCP frame


# ---------------------------------------------------------------- helpers ---
def Rz(a):
    c, s = np.cos(a), np.sin(a)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    return T


def rpy_to_R(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def quat_to_R(w, x, y, z):
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def homog(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def rot_angle_deg(Ra, Rb):
    A = Ra.T @ Rb  # atan2 form: accurate for tiny angles, unlike arccos
    s = 0.5 * np.linalg.norm([A[2, 1] - A[1, 2], A[0, 2] - A[2, 0], A[1, 0] - A[0, 1]])
    c = (np.trace(A) - 1.0) / 2.0
    return np.degrees(np.arctan2(s, c))


# -------------------------------------------------------- reference A: URDF --
def load_urdf_chain(path):
    root = ET.parse(path).getroot()
    joints = {j.get("name"): j for j in root.findall("joint")}

    def origin(name):
        o = joints[name].find("origin")
        return homog(rpy_to_R(*map(float, o.get("rpy").split())), np.array(list(map(float, o.get("xyz").split()))))

    return [origin(n) for n in ARM_JOINTS], origin


def fk_urdf(q, origins, tcp_origin_fn):
    """The TCP frame is gripper_frame_link, a fixed child of gripper_link."""
    T = np.eye(4)
    for A, qi in zip(origins, q):
        T = T @ A @ Rz(qi)
    return T @ tcp_origin_fn("gripper_frame_joint")


# -------------------------------------------------------- reference B: MJCF --
def load_mjcf_chain(path):
    root = ET.parse(path).getroot()
    bodies = {}

    def walk(el):
        for b in el.findall("body"):
            bodies[b.get("name")] = b
            walk(b)

    walk(root.find("worldbody"))
    # joint name -> body that carries it
    jb = {}
    for b in bodies.values():
        for j in b.findall("joint"):
            jb[j.get("name")] = b

    def body_T(b):
        pos = np.array(list(map(float, b.get("pos", "0 0 0").split())))
        quat = list(map(float, b.get("quat", "1 0 0 0").split()))
        return homog(quat_to_R(*quat), pos)

    chain = [body_T(jb[n]) for n in ARM_JOINTS]
    gripper_body = jb["wrist_roll"]
    site = [s for s in gripper_body.findall("site") if s.get("name") == "gripperframe"][0]
    site_T = homog(quat_to_R(*map(float, site.get("quat").split())), np.array(list(map(float, site.get("pos").split()))))
    return chain, site_T


def fk_mjcf(q, chain, site_T):
    T = np.eye(4)
    for A, qi in zip(chain, q):
        T = T @ A @ Rz(qi)
    return T @ site_T


# ------------------------------------------------- reference C: planar form --
def fk_planar(q):
    """
    pan = 0, roll = 0. Then lift, elbow and wrist_flex all rotate about +y
    and the arm is a planar chain. Rotation about +y by a maps
    (x, z) -> (x cos a + z sin a, -x sin a + z cos a).
    Link vectors are differences of the q = 0 joint points (Table 1 in the report).
    """
    P_lift = np.array([0.0692345, -0.0182778, 0.1166])
    P_elbow = np.array([0.0972345, -0.0182778, 0.22917])
    P_wrist = np.array([0.2321345, -0.0182778, 0.23437])
    P_tcp = M[:3, 3]

    def Ry(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

    _, q2, q3, q4, _ = q
    p = P_lift + Ry(q2) @ ((P_elbow - P_lift) + Ry(q3) @ ((P_wrist - P_elbow) + Ry(q4) @ (P_tcp - P_wrist)))
    R = Ry(q2 + q3 + q4) @ M[:3, :3]
    return p, R


# -------------------------------------------------------------- the checks ---
NAMED = {
    "zero (upper arm up, forearm forward)": [0, 0, 0, 0, 0],
    "pan +45 deg": [np.pi / 4, 0, 0, 0, 0],
    "pan -90 deg": [-np.pi / 2, 0, 0, 0, 0],
    "lift +45 deg": [0, np.pi / 4, 0, 0, 0],
    "elbow +90 deg": [0, 0, np.pi / 2, 0, 0],
    "wrist_flex -45 deg": [0, 0, 0, -np.pi / 4, 0],
    "wrist_roll +90 deg": [0, 0, 0, 0, np.pi / 2],
    "folded / rest-like": [0, -1.70, 1.60, 1.20, 0],
    "reach up": [0.0, -1.2, 0.2, -0.3, 0.0],
    "general A": [0.6, 0.5, -0.9, 0.7, 1.1],
    "general B": [-1.2, -0.8, 1.3, -1.0, -2.0],
    "general C": [1.5, 1.2, 0.4, 0.9, 2.5],
}


def main():
    urdf_origins, origin_fn = load_urdf_chain(SIM_DIR / "so101_new_calib.urdf")
    mj_chain, mj_site = load_mjcf_chain(SIM_DIR / "so101_new_calib.xml")

    # The MJCF <site gripperframe> is oriented differently from the URDF
    # gripper_frame_link (a fixed tool-frame rotation E). Position is the same.
    # We identify E once at q = 0 and then require that it is the SAME for every q.
    E = forward_kinematics(np.zeros(5))[:3, :3].T @ fk_mjcf(np.zeros(5), mj_chain, mj_site)[:3, :3]
    E_angle = rot_angle_deg(np.eye(3), E)
    E_axis = np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
    E_axis = E_axis / np.linalg.norm(E_axis) if np.linalg.norm(E_axis) > 1e-9 else E_axis

    def mj_R_aligned(R_poe):
        return R_poe @ E

    rows = []
    worst = {"urdf_p": 0, "urdf_r": 0, "mjcf_p": 0, "mjcf_r": 0}

    def compare(label, q):
        q = np.asarray(q, float)
        T = forward_kinematics(q)
        Tu = fk_urdf(q, urdf_origins, origin_fn)
        Tm = fk_mjcf(q, mj_chain, mj_site)
        du = np.linalg.norm(T[:3, 3] - Tu[:3, 3]) * 1e3
        ru = rot_angle_deg(T[:3, :3], Tu[:3, :3])
        dm = np.linalg.norm(T[:3, 3] - Tm[:3, 3]) * 1e3
        rm = rot_angle_deg(mj_R_aligned(T[:3, :3]), Tm[:3, :3])
        for k, v in zip(worst, (du, ru, dm, rm)):
            worst[k] = max(worst[k], v)
        rows.append((label, q, T[:3, 3], du, ru, dm, rm))

    for name, q in NAMED.items():
        compare(name, q)

    rng = np.random.default_rng(101)
    N = 2000
    Q = rng.uniform(Q_MIN, Q_MAX, size=(N, 5))
    for q in Q:
        T = forward_kinematics(q)
        Tu = fk_urdf(q, urdf_origins, origin_fn)
        Tm = fk_mjcf(q, mj_chain, mj_site)
        worst["urdf_p"] = max(worst["urdf_p"], np.linalg.norm(T[:3, 3] - Tu[:3, 3]) * 1e3)
        worst["urdf_r"] = max(worst["urdf_r"], rot_angle_deg(T[:3, :3], Tu[:3, :3]))
        worst["mjcf_p"] = max(worst["mjcf_p"], np.linalg.norm(T[:3, 3] - Tm[:3, 3]) * 1e3)
        worst["mjcf_r"] = max(worst["mjcf_r"], rot_angle_deg(mj_R_aligned(T[:3, :3]), Tm[:3, :3]))

    # Reference C: planar closed form (pan = roll = 0)
    planar_worst_p = planar_worst_r = 0.0
    for q2, q3, q4 in rng.uniform(Q_MIN[1:4], Q_MAX[1:4], size=(500, 3)):
        q = np.array([0.0, q2, q3, q4, 0.0])
        p, R = fk_planar(q)
        T = forward_kinematics(q)
        planar_worst_p = max(planar_worst_p, np.linalg.norm(T[:3, 3] - p) * 1e3)
        planar_worst_r = max(planar_worst_r, rot_angle_deg(T[:3, :3], R))

    # Property: R in SO(3)
    so3_err = 0.0
    for q in Q[:500]:
        R = forward_kinematics(q)[:3, :3]
        so3_err = max(so3_err, np.linalg.norm(R.T @ R - np.eye(3)), abs(np.linalg.det(R) - 1.0))

    # Property: pan symmetry. FK(pan=a, rest) = Rot_pan(a) * FK(pan=0, rest)
    sym_err = 0.0
    for q in Q[:200]:
        a = q[0]
        q0 = q.copy(); q0[0] = 0.0
        lhs = forward_kinematics(q)
        rhs = exp_twist(SCREW_AXES[:, 0], a) @ forward_kinematics(q0)
        sym_err = max(sym_err, np.linalg.norm(lhs - rhs))

    # Property: roll about its own axis does not move a point on the axis
    # (the roll axis point P_roll is invariant under the roll rotation)
    P_roll = np.array([0.2932345, -0.0001778, 0.23437, 1.0])
    roll_err = np.linalg.norm(exp_twist(SCREW_AXES[:, 4], 1.234) @ P_roll - P_roll)

    # Link length check against well-known SO-101 dimensions (116 mm, 135 mm)
    L_upper = np.linalg.norm(np.array([0.0972345, 0.22917]) - np.array([0.0692345, 0.1166]))
    L_fore = np.linalg.norm(np.array([0.2321345, 0.23437]) - np.array([0.0972345, 0.22917]))

    # ---------------------------------------------------------- reporting ---
    ok = (
        worst["urdf_p"] < POS_TOL_MM and worst["mjcf_p"] < POS_TOL_MM
        and worst["urdf_r"] < ROT_TOL_DEG and worst["mjcf_r"] < ROT_TOL_DEG
        and planar_worst_p < 1e-6 and planar_worst_r < 1e-6
        and so3_err < 1e-12 and sym_err < 1e-12 and roll_err < 1e-12
    )

    L = []
    L.append("# Forward-kinematics validation results\n")
    L.append(f"Tolerance: position < {POS_TOL_MM} mm, rotation < {ROT_TOL_DEG} deg.\n")
    L.append("## Named configurations (PoE vs URDF chain, PoE vs MJCF chain)\n")
    L.append("| Configuration | q [rad] | TCP position [m] | URDF dp [mm] | URDF dR [deg] | MJCF dp [mm] | MJCF dR [deg] |")
    L.append("|---|---|---|---|---|---|---|")
    for label, q, p, du, ru, dm, rm in rows:
        qs = "[" + ", ".join(f"{v:.3f}" for v in q) + "]"
        ps = "[" + ", ".join(f"{v:.4f}" for v in p) + "]"
        L.append(f"| {label} | {qs} | {ps} | {du:.4f} | {ru:.4f} | {dm:.4f} | {rm:.4f} |")
    L.append(f"\n## Random configurations inside joint limits (N = {N})\n")
    L.append(f"Note: the MJCF `gripperframe` site is rotated by a fixed {E_angle:.2f} deg about tool axis "
             f"[{E_axis[0]:.2f}, {E_axis[1]:.2f}, {E_axis[2]:.2f}] relative to the URDF `gripper_frame_link`. "
             "MJCF rotation errors below are computed after removing this single constant offset; "
             "it must be configuration independent, which is what the check tests.\n")
    L.append("| Reference | max position error [mm] | max rotation error [deg] |")
    L.append("|---|---|---|")
    L.append(f"| URDF chain | {worst['urdf_p']:.4f} | {worst['urdf_r']:.4f} |")
    L.append(f"| MJCF chain | {worst['mjcf_p']:.4f} | {worst['mjcf_r']:.4f} |")
    L.append(f"| Planar closed form (pan = roll = 0, N = 500) | {planar_worst_p:.2e} | {planar_worst_r:.2e} |")
    L.append("\n## Property checks\n")
    L.append(f"- max |R^T R - I| and |det R - 1| over 500 samples: {so3_err:.2e}")
    L.append(f"- pan symmetry FK(q) = exp([S1] q1) FK(q with q1 = 0), max error: {sym_err:.2e}")
    L.append(f"- point on roll axis invariant under roll: {roll_err:.2e}")
    L.append(f"- shoulder_lift to elbow_flex axis distance: {L_upper*1e3:.2f} mm (nominal SO-101: 116 mm)")
    L.append(f"- elbow_flex to wrist_flex axis distance: {L_fore*1e3:.2f} mm (nominal SO-101: 135 mm)")
    L.append(f"\n**Overall: {'PASS' if ok else 'FAIL'}**")
    out = "\n".join(L) + "\n"
    (RESULTS / "kinematics_validation.md").write_text(out)
    print(out)

    make_figure()
    if not ok:
        sys.exit(1)


# ---------------------------------------------------------------- figure ---
def joint_points(q):
    """Positions of pan, lift, elbow, wrist_flex, roll points and TCP in {0}."""
    from robotic_manipulation.kinematics.forward_kinematics import _JOINTS
    pts = []
    T = np.eye(4)
    for i, (p, _) in enumerate(_JOINTS):
        pts.append((T @ np.append(p, 1.0))[:3])
        T = T @ exp_twist(SCREW_AXES[:, i], q[i])
    pts.append((T @ M)[:3, 3])
    return np.array(pts)


def make_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    poses = [
        ("q = 0", [0, 0, 0, 0, 0]),
        ("lift +45, elbow +90", [0, np.pi / 4, np.pi / 2, 0, 0]),
        ("general A", NAMED["general A"]),
        ("folded / rest-like", NAMED["folded / rest-like"]),
    ]
    fig = plt.figure(figsize=(12, 3.6))
    for k, (name, q) in enumerate(poses):
        ax = fig.add_subplot(1, 4, k + 1, projection="3d")
        P = joint_points(np.asarray(q, float))
        P = np.vstack([[P[0][0], P[0][1], 0.0], P])  # base plate point under pan axis
        ax.plot(P[:, 0], P[:, 1], P[:, 2], "-o", lw=2, ms=4)
        T = forward_kinematics(q)
        for col, c in zip(range(3), "rgb"):
            ax.quiver(*T[:3, 3], *(0.05 * T[:3, col]), color=c)
        ax.set_title(name, fontsize=9)
        ax.set_xlim(-0.1, 0.4); ax.set_ylim(-0.25, 0.25); ax.set_zlim(0, 0.4)
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
        ax.view_init(22, -60)
    fig.suptitle("SO-101 PoE forward kinematics, skeleton and TCP frame (R,G,B = x,y,z)", fontsize=10)
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "forward_kinematics_validation.png", dpi=140)


if __name__ == "__main__":
    main()
