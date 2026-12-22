# Development and Run Guide

Run all commands from the repository root after installing dependencies:

```bash
python -m pip install -r requirements.txt
python -c "import robotic_manipulation; print(robotic_manipulation.__file__)"
```

The requirements file includes `-e .`, which installs the project package from `src/`.
Run this command from the project root using the same Python environment you will use
for execution. For hardware, activate the configured LeRobot environment first and
install the project there with `python -m pip install -e .`. The SDK and saved calibration
are separate prerequisites. `--help` works without the SDK or a connected robot.

If you see `No module named robotic_manipulation`, check the active interpreter:

```bash
python -c "import sys; print(sys.executable)"
python -m pip --version
python -m pip install -e .
```

## 1. Automated Tests

```bash
python -m pytest
```

Tests are organized by module under `tests/kinematics`, `tests/planning`, `tests/control`, and `tests/hardware`.

## 2. Kinematics & MuJoCo Simulation Validation

Provide the path to your local SO-101 MuJoCo model directory (`so101_new_calib.xml`):

```bash
python -m robotic_manipulation.validation.compare_kinematics /path/to/SO101
python -m robotic_manipulation.simulation.validate_forward_kinematics /path/to/SO101
python -m robotic_manipulation.simulation.validate_inverse_kinematics /path/to/SO101
python -m robotic_manipulation.planning.validate_cartesian_path /path/to/SO101
python -m robotic_manipulation.simulation.mujoco_demo --sim-dir /path/to/SO101 --shape circle --viewer
```

Generated reports and plots are saved under `artifacts/`.

## 3. Physical SO-101 Hardware Demonstration

Always run a dry run (omit `--execute`) first to verify joint ranges and step limits against the saved calibration:

```bash
# Dry run
python -m robotic_manipulation.hardware.lerobot_demo --port /dev/ttyACM0 --id my_follower --shape circle

# Live hardware execution (press q or Ctrl+C to abort immediately)
python -m robotic_manipulation.hardware.lerobot_demo --port /dev/ttyACM0 --id my_follower --shape small --execute
python -m robotic_manipulation.hardware.lerobot_demo --port /dev/ttyACM0 --id my_follower --shape circle --execute
python -m robotic_manipulation.hardware.lerobot_demo --port /dev/ttyACM0 --id my_follower --shape square --execute
```

Tracking logs are saved to `data/tracking_<shape>.csv`. Generate report metrics and figures with:

```bash
python -m robotic_manipulation.validation.plot_hardware_tracking data/tracking_circle.csv
```

### Cartesian target verification

The controller reads the current joint configuration before planning each move or trace.
It evaluates the measured endpoint through FK using a 2 mm position tolerance. A missed
endpoint is held for up to 25 additional sends, using the same target and existing
bounded compensation. If it still misses, the mission stops and reports the error;
later waypoints and gripper steps are not executed. Settling sends are included in
new CSV logs, so row counts can exceed the nominal trajectory lengths.

The complete nominal joint plan is checked against calibrated ranges before execution,
including commands from the interactive CLI. Compensation is restricted to the same
ranges, and individual command increments are at most 3 degrees. `q` is immediate
during both scripted and interactive motion; terminal settings are restored afterward.

After updating the controller, first validate in MuJoCo, then perform the supervised
`small` hardware test before the full demonstration. The report figures were regenerated
from the bundled recordings on December 10. Run-specific offsets are stored in
`data/tracking_calibrations.json`, and full-precision metrics are in
`artifacts/reports/hardware_tracking_summary.csv`. Baseline and revised recordings
come from different sessions and calibrations; their comparison is descriptive.

For report-consistent plots, pass the matching calibration explicitly. For example:

```bash
# Earlier uncompensated calibration
python -m robotic_manipulation.validation.plot_hardware_tracking data/tracking_circle.csv --home 30.6813 -0.4835 6.4176 -1.2308 -0.044
# December 10 compensated calibration
python -m robotic_manipulation.validation.plot_hardware_tracking data/tracking_circle_comp.csv --home -8.8791208791 2.1978021978 4.7032967033 2.3736263736 -0.0439560440
```

The first commanded row of a revised run is the measured start, not the calibration zero.

### Gripper verification

Test the unloaded jaw before pick-and-place:

```bash
python -m robotic_manipulation.hardware.lerobot_demo --port /dev/ttyACM0 --id my_follower --interactive --compensate --execute
# At cartesian> enter these one at a time:
# grip open
# grip close
# q
```

`grip open` targets 85%, `grip close` targets 10%, and numeric targets must lie in
5–95%. Each goal is at most 3 percentage points ahead of the latest measured opening.
The gripper waits for an encoder error of at most 2 percentage points, with an 8-second
timeout and a stall check after 20 commands without meaningful progress. On failure it
holds the last measured opening and reports target, measurement and error; the scripted
mission does not advance. The SDK's relative-target cap remains enabled.

A closing stall may indicate object contact, but encoders alone cannot confirm a grasp.
The current pick-and-place mission requires reaching its closure target; a blocked
closure stops rather than lifting an unverified object. Opening/closing percentages
are jaw positions, not force commands or proof of object retention.

Homing closes the gripper to 10% after the arm reaches the L pose, both on startup
and after a completed mission. The interactive `home` command does the same only
after a successful Cartesian home move. Closure uses the same feedback, stall and
timeout checks as `grip close`, and the measured opening is printed.

## 4. Packaging a Clean Submission Archive

Before submitting to Moodle (by **20 December 2026**), exclude `.venv/`, `__pycache__/`, `.pytest_cache/`, and `src/*.egg-info/`:

```bash
zip -r Roosa_Yoruusu_SO101_Final.zip README.md requirements.txt pyproject.toml \
    Roosa_Yoruusu_Final_Technical_Report.pdf src tests docs/design docs/usage.md data artifacts \
    -x "*/__pycache__/*" "*.pyc" "src/*.egg-info/*"
```
