# SO-101 Inverse-Kinematics Cartesian Control System

**Course:** Introduction to Robotic Manipulation (IRM 2026, University of Turku)  
**Team Members:** Roosa Yöruusu

## Project Description

This repository implements an end-to-end inverse-kinematics-based Cartesian control system for the 5-DOF **LeRobot SO-101** robotic arm:

- **Phase 1 — Kinematic Modelling & Forward Kinematics:** Product of Exponentials (PoE) model in the space frame, validated against URDF, MJCF, MuJoCo `mj_forward`, and planar closed-form equations.
- **Phase 2 — Inverse Kinematics & Trajectory Generation:** Space and position Jacobians, Damped Least Squares (DLS) numerical IK with joint-limit clamping, singularity damping, random restarts, and warm-started Cartesian path planning.
- **Phase 3 — Cartesian Control, Simulation & Hardware Deployment:** Safety-gated [`CartesianController`](src/robotic_manipulation/control/robot_control.py) with minimum-jerk trajectories, MuJoCo simulation validation, interactive Cartesian control, extra-mile geometric/letter tracing, and physical SO-101 execution via the LeRobot SDK.

---

## Repository Structure & Main Files

```text
.
├── README.md                                            Project overview and run instructions
├── requirements.txt                                     Python dependencies
├── pyproject.toml                                       Package and pytest configuration
├── src/robotic_manipulation/
│   ├── kinematics/
│   │   ├── forward_kinematics.py                        PoE forward kinematics T_0e(q), screw axes, joint limits
│   │   └── jacobian.py                                  Adjoint, 6x5 space Jacobian, 3x5 position Jacobian
│   ├── planning/
│   │   ├── inverse_kinematics.py                        DLS position IK with clamping and random restarts
│   │   ├── trajectory.py                                Warm-started Cartesian line/circle path solver
│   │   ├── extra_shapes.py                              Extra-mile shapes (figure-8, star, multi-stroke letters)
│   │   └── validate_cartesian_path.py                   Phase 2 MuJoCo circle path gate
│   ├── control/
│   │   ├── robot_control.py                             CartesianController, SimBackend, min-jerk, safety gates
│   │   └── interactive_control.py                       Interactive Cartesian CLI (goto, jog, shape, manipulability)
│   ├── simulation/
│   │   ├── validate_forward_kinematics.py               MuJoCo FK validation
│   │   ├── validate_inverse_kinematics.py               MuJoCo IK validation & convergence plots
│   │   └── mujoco_demo.py                               MuJoCo backend & simulation demo for CartesianController
│   ├── hardware/
│   │   ├── hardware_math.py                             Model rad <-> servo deg conversion & path safety checks
│   │   ├── arm_io.py                                    Calibration, homing, sub-stepped sending, CSV logging
│   │   └── lerobot_demo.py                              Physical SO-101 Cartesian demo (dry-run & --execute)
│   └── validation/
│       ├── compare_kinematics.py                        URDF / MJCF / planar cross-check & validation report
│       └── plot_hardware_tracking.py                    Hardware CSV analysis and report figure generator
├── tests/                                               Automated pytest suite (kinematics, planning, control, hardware)
├── docs/
│   ├── design/kinematic_model.md                        Phase 1 kinematic model derivation
│   └── usage.md                                         Detailed command reference
├── data/                                                Recorded hardware tracking logs (CSV)
└── artifacts/                                           Validation reports and generated figures
```

---

## Installation & Setup

Requires **Python 3.10+** (tested on Python 3.12).

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "import robotic_manipulation; print(robotic_manipulation.__file__)"
```

Run installation from the extracted project root, where `pyproject.toml` is located.
The requirements file installs this project in editable mode as well as the dependencies.
Use the same Python environment for installation and execution; installing dependencies
alone or switching back to `/usr/bin/python` does not install the package in that interpreter.

For physical robot execution, activate your configured **LeRobot** environment with a
connected and calibrated SO-101 follower arm. Install this project into that environment:

```bash
python -m pip install -e .
python -c "import sys, robotic_manipulation, lerobot; print(sys.executable); print(robotic_manipulation.__file__)"
python -m robotic_manipulation.hardware.lerobot_demo --help
```

LeRobot and the saved robot calibration are separate hardware prerequisites. The core
requirements install does not install the SDK. No robot is connected by `--help`.

---

## Running Automated Tests

```bash
python -m pytest
```

---

## Running the MuJoCo Simulation

Always validate trajectories in MuJoCo before running on the physical robot. Pass the local path to the SO-101 MuJoCo model directory (`SO-ARM100/Simulation/SO101`):

```bash
# Phase 1: Forward kinematics validation in MuJoCo
python -m robotic_manipulation.simulation.validate_forward_kinematics /path/to/SO101

# Phase 2: Inverse kinematics & circle path validation in MuJoCo
python -m robotic_manipulation.simulation.validate_inverse_kinematics /path/to/SO101
python -m robotic_manipulation.planning.validate_cartesian_path /path/to/SO101

# Phase 3: Full CartesianController simulation demo (add --viewer for live 3D playback)
python -m robotic_manipulation.simulation.mujoco_demo --sim-dir /path/to/SO101 --shape circle square figure8 star utu pick_place --viewer
```

---

## Running the Final Demonstration (Physical SO-101)

Every hardware run automatically executes a **simulated dry run** and checks joint ranges and step limits first.

Cartesian moves start from the measured encoder configuration. At each segment endpoint,
the controller checks the FK-estimated tip against the 2 mm reach tolerance. If needed,
it holds the validated endpoint for at most 25 additional commands (about one second at
the default delay); a persistent miss stops the mission before the next move or grasp.
The terminal reports the measured endpoint error and number of settling holds.
All planned hardware waypoints, including interactive commands, are checked against the
calibrated joint ranges before any are sent. Compensation is saturated at those ranges.
During interactive motion, `q` stops immediately without Enter.

Gripper moves also use encoder feedback: goals advance by at most 3 percentage points
from the measured jaw opening, retaining the SDK relative-target cap. Completion requires
an opening within 2 percentage points of the target and is printed as target plus measured
opening. A stall or timeout stops the task before the next Cartesian move. Object contact
can prevent closure to 10%; such a stop is not automatically classified as a successful grasp.

These are encoder-based checks; they do not measure backlash, link flex, or external
Cartesian ground truth. The bundled CSVs retain the earlier uncompensated baseline
and the December 10 compensated recordings. Per-run calibration offsets are recorded
in `data/tracking_calibrations.json`; figures and report metrics use those offsets.
Cross-session comparisons do not isolate compensation from the other controller changes.

### 1. Dry Run (No Hardware Motion)
```bash
python -m robotic_manipulation.hardware.lerobot_demo \
    --port /dev/ttyACM0 --id my_follower \
    --shape small circle square figure8 star utu pick_place
```

### 2. Execute on the Physical Robot (+ Live MuJoCo Digital Twin & Gravity Compensation)
Press **Enter** to start/advance each shape, **`r`** to repeat, or **`q` / `Ctrl+C`** at any time to stop safely.

```bash
# Full shape + pick-and-place showcase (logs saved to data/tracking_<shape>_comp.csv)
python -m robotic_manipulation.hardware.lerobot_demo \
    --port /dev/ttyACM0 --id my_follower \
    --shape small circle square figure8 star utu pick_place \
    --mirror --compensate --execute

# Live interactive Cartesian control on the physical arm (goto, jog, grip, shape, pos, home)
python -m robotic_manipulation.hardware.lerobot_demo \
    --port /dev/ttyACM0 --id my_follower \
    --interactive --mirror --compensate --execute
```

### 3. Interactive Cartesian Control (Simulation Only)
```bash
python -m robotic_manipulation.control.interactive_control
```

### 4. Generate Hardware Tracking Plots & Accuracy Metrics
```bash
python -m robotic_manipulation.validation.plot_hardware_tracking data/tracking_pick_place_comp.csv
```

See [docs/usage.md](docs/usage.md) for additional options and [docs/design/kinematic_model.md](docs/design/kinematic_model.md) for the kinematic derivation.
