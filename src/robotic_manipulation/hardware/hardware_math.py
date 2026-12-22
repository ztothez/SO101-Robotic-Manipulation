"""Pure math for turning the simulated joint path into servo commands.

No robot code lives here, so it can be tested without hardware.

Two angle conventions meet here, and mixing them up is how arms get hurt:
  model angles    q   radians, 0 = the L pose. This is what IK produces.
  servo readings  deg degrees, as the LeRobot bus reports them. The L pose
                      reads `home` (a different number for each joint).
The conversion is: reading = degrees(q) + home.
"""
import numpy as np

MAX_STEP_DEG = 3.0  # per waypoint, about the simulated 0.05 rad gate


def load_path(path) -> np.ndarray:
    return np.loadtxt(path, delimiter=',', skiprows=1)


def to_readings(qs, home) -> np.ndarray:
    return np.rad2deg(qs) + home

def check_path_safe(readings, low, high, max_step_deg=MAX_STEP_DEG) -> list:
    problems = []
    if not np.all(np.isfinite(readings)):
        problems.append("the path contains NaN or inf values")
    if not np.all((low <= readings) & (readings <= high)):
        for i in range(5):
            if not np.all((low[i] <= readings[:, i]) & (readings[:, i] <= high[i])):
                problems.append(f"joint {i} has values outside [{low[i]:.1f}, {high[i]:.1f}]")
    if not np.all(np.abs(np.diff(readings, axis=0)) <= max_step_deg):
        for i in range(5):
            diff = np.diff(readings[:, i])
            if np.any(np.abs(diff) > max_step_deg):
                problems.append(f"joint {i} changes by more than {max_step_deg:.1f} degrees between consecutive rows")
    return problems
