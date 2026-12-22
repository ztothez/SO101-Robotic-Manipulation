import os
"""MuJoCo simulation demonstration for the Phase 3 Cartesian controller.

Validates CartesianController missions (small, circle, square, and extra-mile
shapes) in MuJoCo BEFORE deploying them to the physical SO-101 arm.

Usage (from the repository root):
    python -m robotic_manipulation.simulation.mujoco_demo --shape circle
    python -m robotic_manipulation.simulation.mujoco_demo --shape square --sim-dir /path/to/SO101
    python -m robotic_manipulation.simulation.mujoco_demo --shape circle --viewer

Units: meters and radians.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import mujoco
import numpy as np

from robotic_manipulation.control.robot_control import CartesianController
from robotic_manipulation.hardware.lerobot_demo import DEFAULT_DELAY, mission_steps, run_mission
from robotic_manipulation.kinematics.forward_kinematics import (
    JOINT_NAMES,
    Q_MAX,
    Q_MIN,
    forward_kinematics,
)

DEFAULT_SIM_DIR = Path(os.environ.get("SO101_SIM_DIR", "SO-ARM100/Simulation/SO101"))
SITE_NAME = "gripperframe"
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FIG_DIR = PROJECT_ROOT / "artifacts/figures/planning"


def load_mujoco_model(sim_dir: Path = DEFAULT_SIM_DIR):
    """Load the SO-101 MuJoCo model and return (model, data, site_id, qpos_adr)."""
    model = mujoco.MjModel.from_xml_path(str(Path(sim_dir) / "so101_new_calib.xml"))
    data = mujoco.MjData(model)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, SITE_NAME)
    qpos_adr = [model.joint(name).qposadr[0] for name in JOINT_NAMES]
    return model, data, site_id, qpos_adr


class MuJoCoBackend:
    """Controller backend that drives the SO-101 inside MuJoCo.

    Implements the same two-method interface as SimBackend and HardwareBackend:
        send(q) -> apply joint vector q (5,) [rad] in MuJoCo and record the TCP site position
        read()  -> return the current 5 joint angles [rad] from data.qpos
    """

    def __init__(self, model, data, site_id: int, qpos_adr: list[int], q_start: np.ndarray):
        self.model = model
        self.data = data
        self.site_id = site_id
        self.qpos_adr = qpos_adr
        self.commands: list[np.ndarray] = []
        self.sim_tips: list[np.ndarray] = []
        self._set_q(q_start)

    def _set_q(self, q: np.ndarray) -> None:
        for i, q_i in enumerate(q):
            self.data.qpos[self.qpos_adr[i]] = q_i
        mujoco.mj_forward(self.model, self.data)

    def send(self, q: np.ndarray) -> None:
        self._set_q(q)
        self.commands.append(q.copy())
        self.sim_tips.append(self.data.site_xpos[self.site_id].copy())
        
    def read(self) -> np.ndarray:
        """Return the current 5 joint angles [rad] from data.qpos."""
        return np.array([self.data.qpos[adr] for adr in self.qpos_adr], dtype=np.float64)

    def set_gripper(self, value_pct: float) -> float:
        """Optional gripper actuation in MuJoCo (0=closed .. 100=open)."""
        if not np.isfinite(value_pct) or not 5.0 <= value_pct <= 95.0:
            raise ValueError("gripper target must be finite and between 5 and 95 percent")
        try:
            adr = self.model.joint("gripper").qposadr[0]
            jmin, jmax = self.model.joint("gripper").range
            self.data.qpos[adr] = jmin + (np.clip(value_pct, 0.0, 100.0) / 100.0) * (jmax - jmin)
            mujoco.mj_forward(self.model, self.data)
            return float(100.0 * (self.data.qpos[adr] - jmin) / (jmax - jmin))
        except KeyError:
            raise RuntimeError("MuJoCo model has no gripper joint") from None


class LiveMuJoCoMirror:
    """Real-time MuJoCo digital twin that mirrors live physical encoder angles."""

    def __init__(self, sim_dir: Path = DEFAULT_SIM_DIR):
        import mujoco.viewer

        self.model, self.data, _, self.qpos_adr = load_mujoco_model(sim_dir)
        self.viewer = mujoco.viewer.launch_passive(self.model, self.data)

    def update(self, q_rad: np.ndarray, gripper_pct: float | None = None) -> None:
        if self.viewer is None or not self.viewer.is_running():
            return
        for adr, qi in zip(self.qpos_adr, q_rad):
            self.data.qpos[adr] = float(qi)
        if gripper_pct is not None:
            try:
                adr = self.model.joint("gripper").qposadr[0]
                jmin, jmax = self.model.joint("gripper").range
                self.data.qpos[adr] = jmin + (np.clip(gripper_pct, 0.0, 100.0) / 100.0) * (jmax - jmin)
            except KeyError:
                pass
        mujoco.mj_forward(self.model, self.data)
        self.viewer.sync()

    def close(self) -> None:
        if self.viewer is not None and self.viewer.is_running():
            self.viewer.close()
        self.viewer = None


def run_sim_mission(sim_dir: Path, shape: str) -> dict:
    """Run a full CartesianController mission in MuJoCo and return tracking stats.
    """
    model, data, site_id, qpos_adr = load_mujoco_model(sim_dir)
    q_home = np.zeros(5)
    home_tip = forward_kinematics(q_home)[:3, 3]
    backend = MuJoCoBackend(model, data, site_id, qpos_adr, q_home)
    controller = CartesianController(backend, q_home)
    steps = mission_steps(shape, home_tip)
    run_mission(controller, steps)
    fk_tips = np.array([forward_kinematics(q)[:3, 3] for q in backend.commands])
    sim_tips = np.array(backend.sim_tips)
    tip_err_mm = np.linalg.norm(fk_tips - sim_tips, axis=1) * 1000
    mean_err_mm = np.mean(tip_err_mm)
    max_err_mm = np.max(tip_err_mm)
    in_limits = np.all([np.all(q >= Q_MIN) and np.all(q <= Q_MAX) for q in backend.commands])
    return {
        "commands": np.array(backend.commands),
        "sim_tips": sim_tips,
        "fk_tips": fk_tips,
        "mean_err_mm": mean_err_mm,
        "max_err_mm": max_err_mm,
        "in_limits": in_limits,
    }


def plot_sim_mission(fk_tips: np.ndarray, sim_tips: np.ndarray, shape: str, out_path: Path) -> Path:
    """Save a YZ-plane comparison plot of commanded FK vs MuJoCo simulated tip path."""
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 6))
    plt.plot(fk_tips[:, 1] * 1000, fk_tips[:, 2] * 1000, "r-", lw=2, label="Controller FK")
    plt.plot(sim_tips[:, 1] * 1000, sim_tips[:, 2] * 1000, "b--", lw=1.5, label="MuJoCo TCP")
    plt.axis("equal")
    plt.xlabel("Y [mm]")
    plt.ylabel("Z [mm]")
    plt.title(f"MuJoCo Cartesian Controller Validation: {shape}")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    return out_path


def playback_in_viewer(sim_dir: Path, missions: list[tuple[str, np.ndarray]], dt: float = DEFAULT_DELAY) -> None:
    """Interactive MuJoCo viewer playback: Enter for next shape, then repeat or quit."""
    import mujoco.viewer

    model, data, _, qpos_adr = load_mujoco_model(sim_dir)

    def set_pose(q):
        for adr, qi in zip(qpos_adr, q):
            data.qpos[adr] = qi
        mujoco.mj_forward(model, data)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        set_pose(np.zeros(len(qpos_adr)))
        viewer.sync()
        idx = 0
        while viewer.is_running():
            shape, commands = missions[idx]
            try:
                ans = input(f"\nReady for '{shape}' ({len(commands)} steps). Press Enter to start (q to quit): ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                break
            if ans == "q":
                break

            for q in commands:
                if not viewer.is_running():
                    return
                set_pose(q)
                viewer.sync()
                time.sleep(dt)

            if not viewer.is_running():
                break

            has_next = idx + 1 < len(missions)
            prompt = (
                f"Finished '{shape}'. [Enter] next ('{missions[idx + 1][0]}'), [r]epeat, or [q]uit: "
                if has_next
                else f"Finished '{shape}'. [r]epeat or [q]uit: "
            )
            try:
                choice = input(prompt).strip().lower()
            except (EOFError, KeyboardInterrupt):
                break
            if choice == "r":
                continue
            if choice == "q" or not has_next:
                break
            idx += 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sim-dir", type=Path, default=DEFAULT_SIM_DIR, help="Path to SO101 MuJoCo XML directory")
    parser.add_argument(
        "--shape",
        nargs="+",
        default=["circle"],
        help="One or more mission shapes (small, circle, square, figure8, star, utu)",
    )
    parser.add_argument("--dt", type=float, default=DEFAULT_DELAY, help="Seconds per frame in viewer playback")
    parser.add_argument("--viewer", action="store_true", help="Open interactive MuJoCo viewer after validation")
    args = parser.parse_args()

    missions: list[tuple[str, np.ndarray]] = []
    for shape in args.shape:
        result = run_sim_mission(args.sim_dir, shape)
        print(
            f"MuJoCo '{shape}': {len(result['commands'])} steps, "
            f"mean err = {result['mean_err_mm']:.3f} mm, "
            f"max err = {result['max_err_mm']:.3f} mm, "
            f"in_limits = {result['in_limits']}"
        )
        fig_path = plot_sim_mission(
            result["fk_tips"],
            result["sim_tips"],
            shape,
            DEFAULT_FIG_DIR / f"mujoco_{shape}.png",
        )
        print(f"Saved plot to {fig_path}")
        missions.append((shape, result["commands"]))

    if args.viewer:
        playback_in_viewer(args.sim_dir, missions, dt=args.dt)


if __name__ == "__main__":
    main()
