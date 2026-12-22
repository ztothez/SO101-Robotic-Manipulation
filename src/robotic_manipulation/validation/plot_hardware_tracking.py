"""Hardware tracking analysis and figure generation for the final technical report.

Reads a tracking CSV saved by lerobot_demo.py (e.g. data/tracking_circle.csv),
computes commanded vs. measured joint errors and FK Cartesian tip errors, prints
summary statistics for the report table, and saves figures under
artifacts/figures/hardware/.

Usage (from the repository root):
    python -m robotic_manipulation.validation.plot_hardware_tracking data/tracking_circle.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from robotic_manipulation.kinematics.forward_kinematics import JOINT_NAMES, forward_kinematics

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT_DIR = PROJECT_ROOT / "artifacts/figures/hardware"
# Default saved L-pose readings [deg] from the calibrated arm (override with --home if needed).
DEFAULT_HOME_DEG = np.array([-8.9, 2.2, 4.7, 2.4, 0.0])


def load_tracking_csv(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load waypoint indices, commanded degrees (N, 5), and measured degrees (N, 5).
    """
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    if data.ndim == 1:
        data = np.atleast_2d(data)
    waypoints = data[:, 0].astype(int)
    cmd_deg = data[:, 1:6]
    meas_deg = data[:, 6:11]
    return waypoints, cmd_deg, meas_deg


def compute_tip_trajectories(
    cmd_deg: np.ndarray,
    meas_deg: np.ndarray,
    home_deg: np.ndarray = DEFAULT_HOME_DEG,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert commanded and measured servo degrees to Cartesian tip positions [m] via FK.
    """
    cmd_q = np.deg2rad(cmd_deg - home_deg)
    meas_q = np.deg2rad(meas_deg - home_deg)
    cmd_xyz = np.array([forward_kinematics(q)[:3, 3] for q in cmd_q])
    meas_xyz = np.array([forward_kinematics(q)[:3, 3] for q in meas_q])
    return cmd_xyz, meas_xyz


def compute_metrics(
    cmd_deg: np.ndarray,
    meas_deg: np.ndarray,
    cmd_xyz: np.ndarray,
    meas_xyz: np.ndarray,
) -> dict:
    """Compute summary accuracy metrics for the technical report.
    """
    joint_mae_deg = np.mean(np.abs(cmd_deg - meas_deg), axis=0)
    joint_max_deg = np.max(np.abs(cmd_deg - meas_deg), axis=0)
    tip_err_mm = np.linalg.norm(cmd_xyz - meas_xyz, axis=1) * 1000
    tip_mean_mm = np.mean(tip_err_mm)
    tip_rmse_mm = np.sqrt(np.mean(tip_err_mm ** 2))
    tip_max_mm = np.max(tip_err_mm)

    return {
        "joint_mae_deg": joint_mae_deg,
        "joint_max_deg": joint_max_deg,
        "tip_err_mm": tip_err_mm,
        "tip_mean_mm": tip_mean_mm,
        "tip_rmse_mm": tip_rmse_mm,
        "tip_max_mm": tip_max_mm,
    }


def plot_tracking_report(
    waypoints: np.ndarray,
    cmd_deg: np.ndarray,
    meas_deg: np.ndarray,
    cmd_xyz: np.ndarray,
    meas_xyz: np.ndarray,
    metrics: dict,
    out_dir: Path,
    stem: str,
) -> list[Path]:
    """Generate and save report figures (YZ Cartesian path + tip error + joint tracking)."""
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    cart_path = out_dir / f"{stem}_cartesian.png"
    fig, (ax_yz, ax_err) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax_yz.plot(cmd_xyz[:, 1] * 1000, cmd_xyz[:, 2] * 1000, "o-", label="Commanded")
    ax_yz.plot(meas_xyz[:, 1] * 1000, meas_xyz[:, 2] * 1000, "s-", label="Measured")
    ax_yz.set_aspect("equal")
    ax_yz.set_xlabel("Y [mm]")
    ax_yz.set_ylabel("Z [mm]")
    ax_yz.set_title("Cartesian Path")
    ax_yz.grid(True)
    ax_yz.legend()
    ax_err.plot(waypoints, metrics["tip_err_mm"], "o-", label="Error")
    ax_err.axhline(metrics["tip_mean_mm"], color="r", linestyle="--", label=f"Mean: {metrics['tip_mean_mm']:.2f} mm")
    ax_err.set_xlabel("Waypoint")
    ax_err.set_ylabel("Error [mm]")
    ax_err.grid(True)
    ax_err.legend()
    fig.tight_layout()
    fig.savefig(cart_path, dpi=150)
    plt.close(fig)
    saved.append(cart_path)
    joints_path = out_dir / f"{stem}_joints.png"
    fig, axes = plt.subplots(5, 1, figsize=(9, 10), sharex=True)
    for i, name in enumerate(JOINT_NAMES):
        axes[i].plot(waypoints, cmd_deg[:, i], "o-", label="cmd")
        axes[i].plot(waypoints, meas_deg[:, i], "s-", label="meas")
        axes[i].set_ylabel(f"{name}\n[deg]")
        axes[i].grid(True)
        if i == 0:
            axes[i].legend()
    axes[-1].set_xlabel("Waypoint")
    fig.suptitle("Joint Tracking")
    fig.tight_layout()
    fig.savefig(joints_path, dpi=150)
    plt.close(fig)
    saved.append(joints_path)
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv_path", type=Path, help="Tracking CSV produced by lerobot_demo.py")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--home",
        type=float,
        nargs=5,
        default=DEFAULT_HOME_DEG.tolist(),
        help="Calibration L-pose readings [deg] for the 5 joints",
    )
    args = parser.parse_args()

    waypoints, cmd_deg, meas_deg = load_tracking_csv(args.csv_path)
    cmd_xyz, meas_xyz = compute_tip_trajectories(cmd_deg, meas_deg, np.asarray(args.home, float))
    metrics = compute_metrics(cmd_deg, meas_deg, cmd_xyz, meas_xyz)

    print(f"Summary for {args.csv_path.name} ({len(waypoints)} waypoints):")
    print(f"  Joint names  : {JOINT_NAMES}")
    print(f"  Joint MAE deg: {np.round(metrics['joint_mae_deg'], 2)}")
    print(f"  Joint MAX deg: {np.round(metrics['joint_max_deg'], 2)}")
    print(
        f"  Tip error mm : mean={metrics['tip_mean_mm']:.2f}, "
        f"rmse={metrics['tip_rmse_mm']:.2f}, max={metrics['tip_max_mm']:.2f}"
    )

    saved = plot_tracking_report(
        waypoints, cmd_deg, meas_deg, cmd_xyz, meas_xyz, metrics, args.out_dir, args.csv_path.stem
    )
    for p in saved:
        print(f"Saved figure: {p}")


if __name__ == "__main__":
    main()
