# Phase 1: Kinematic Model of the LeRobot SO-101
**Author:** Roosa Yöruusu  
**Course:** Introduction to Robotic Manipulation

## 1. Scope and Representation
The physical LeRobot SO-101 follower arm consists of 5 revolute joints that control the position and orientation of the end-effector, plus a 6th joint for the gripper jaw. Since opening or closing the jaw does not change the tool center point (TCP) frame, the kinematic chain used for forward kinematics $T_{0e}(\mathbf{q})$ has $n = 5$ degrees of freedom.

For the mathematical model, I chose the Product of Exponentials (PoE) formulation in the space (base) frame rather than Denavit-Hartenberg (DH) parameters. On the SO-101, several joints have lateral offsets and the wrist mount includes a small fixed tilt angle. Using PoE avoids the frame-alignment ambiguities that come with DH on offset geometry and lets me define all joint axes directly in the base frame at the home configuration.

## 2. Robot Geometry and Dimensions
The baseline geometry is extracted from the official SO-ARM100 CAD/URDF model (`Simulation/SO101/so101_new_calib.urdf`) and cross-checked against the physical arm. All coordinates below are in metres, expressed in the base frame $\{0\}$ with the robot in its zero configuration ($\mathbf{q} = \mathbf{0}$).

**Table 1: Joint axis reference points and unit axis directions at $\mathbf{q} = \mathbf{0}$**

| Joint | Name | Point on axis $\mathbf{p}_i$ [m] | Unit axis $\omega_i$ | Joint limits [rad] |
|---|---|---|---|---|
| 1 | `shoulder_pan` | $(0.03884,\ 0.00000,\ 0.06240)$ | $(0,\ 0,\ -1)$ | $-1.920$ to $1.920$ |
| 2 | `shoulder_lift` | $(0.06923,\ -0.01828,\ 0.11660)$ | $(0,\ 1,\ 0)$ | $-1.745$ to $1.745$ |
| 3 | `elbow_flex` | $(0.09723,\ -0.01828,\ 0.22917)$ | $(0,\ 1,\ 0)$ | $-1.690$ to $1.690$ |
| 4 | `wrist_flex` | $(0.23213,\ -0.01828,\ 0.23437)$ | $(0,\ 1,\ 0)$ | $-1.658$ to $1.658$ |
| 5 | `wrist_roll` | $(0.29323,\ -0.00018,\ 0.23437)$ | $(-1,\ 0,\ 0)$ | $-2.744$ to $2.841$ |
| TCP | `gripper_frame` (fixed jaw tip) | $(0.39136,\ 0.00000,\ 0.22647)$ | n/a | n/a |

From the joint axis positions in Table 1, the main link lengths and offsets are:

| Dimension | Value |
|---|---|
| `shoulder_lift` axis to `elbow_flex` axis (upper arm length) | $116.00\text{ mm}$ |
| `elbow_flex` axis to `wrist_flex` axis (forearm length) | $135.00\text{ mm}$ |
| `wrist_flex` axis to `wrist_roll` reference point | $61.1\text{ mm}$ along $x$, $18.1\text{ mm}$ in $y$ |
| `wrist_roll` reference point to TCP | $98.4\text{ mm}$ ($98.1\text{ mm}$ along roll axis, $7.9\text{ mm}$ in $z$) |
| Lateral offset of the lift/elbow/wrist plane from the pan axis | $18.28\text{ mm}$ (in $-y$) |
| Fixed wrist tilt in the roll mount | $0.0487\text{ rad}$ ($2.79^\circ$) |

The $116\text{ mm}$ upper-arm length and $135\text{ mm}$ forearm length match the standard SO-101 link specifications, which served as my first sanity check on the coordinate extraction.

## 3. Coordinate Frames and Zero Configuration
- **Base frame $\{0\}$:** Fixed to `base_link`, with $+x$ pointing forward, $+y$ pointing left, and $+z$ pointing vertically upward (right-handed). Note that the `shoulder_pan` axis passes through $(0.03884, 0, 0.06240)\text{ m}$ rather than the origin of $\{0\}$.
- **Joint axes and sign conventions:** Each joint rotates about its unit vector $\omega_i$ in Table 1 following the right-hand rule. To stay consistent with the URDF and simulator conventions without needing extra sign inversions, `shoulder_pan` uses $\omega_1 = (0, 0, -1)$ and `wrist_roll` uses $\omega_5 = (-1, 0, 0)$.
- **End-effector (TCP) frame $\{e\}$:** Fixed to the tip of the stationary jaw (`gripper_frame_link`). At $\mathbf{q} = \mathbf{0}$, its local $z$-axis points forward along base $+x$, its $x$-axis points downward (near base $-z$, rotated by the $2.79^\circ$ wrist mount tilt), and its $y$-axis aligns with base $+y$.
- **Zero configuration ($\mathbf{q} = \mathbf{0}$):** The upper arm points straight up and the forearm and gripper point horizontally forward in an L-shape. This matches the `so101_new_calib` zero pose as well as the LeRobot mid-range calibration pose used on the physical robot.

**Table 2: Positive joint rotation directions starting from $\mathbf{q} = \mathbf{0}$**

| Joint | Physical motion for $\Delta q_i > 0$ |
|---|---|
| `shoulder_pan` | TCP swings toward $-y$ (clockwise when viewed from above) |
| `shoulder_lift` | Upper arm pitches forward and downward |
| `elbow_flex` | Forearm swings downward |
| `wrist_flex` | Gripper pitches downward |
| `wrist_roll` | Gripper rolls about base $-x$ (right-hand rule) |

## 4. Product of Exponentials (PoE) Derivation
In the space form of PoE, the forward kinematics mapping joint angles $\mathbf{q} = [q_1, q_2, q_3, q_4, q_5]^T$ to the TCP pose is:

$$T_{0e}(\mathbf{q}) = e^{[\mathcal{S}_1]q_1}\, e^{[\mathcal{S}_2]q_2}\, e^{[\mathcal{S}_3]q_3}\, e^{[\mathcal{S}_4]q_4}\, e^{[\mathcal{S}_5]q_5}\, M$$

For each revolute joint $i$ with unit axis direction $\omega_i \in \mathbb{R}^3$ passing through point $\mathbf{p}_i \in \mathbb{R}^3$ at $\mathbf{q} = \mathbf{0}$, the 6D screw axis is $\mathcal{S}_i = (\omega_i, \mathbf{v}_i)$ where $\mathbf{v}_i = -\omega_i \times \mathbf{p}_i$.

Evaluating $\mathbf{v}_i = -\omega_i \times \mathbf{p}_i$ from Table 1 gives the five screw axes in the base frame (columns $\mathcal{S}_1$ through $\mathcal{S}_5$):

| Component | $\mathcal{S}_1$ | $\mathcal{S}_2$ | $\mathcal{S}_3$ | $\mathcal{S}_4$ | $\mathcal{S}_5$ |
|---|---|---|---|---|---|
| $\omega_x$ | $0$ | $0$ | $0$ | $0$ | $-1$ |
| $\omega_y$ | $0$ | $1$ | $1$ | $1$ | $0$ |
| $\omega_z$ | $-1$ | $0$ | $0$ | $0$ | $0$ |
| $v_x$ | $0$ | $-0.11660$ | $-0.22917$ | $-0.23437$ | $0$ |
| $v_y$ | $0.03884$ | $0$ | $0$ | $0$ | $-0.23437$ |
| $v_z$ | $0$ | $0.06923$ | $0.09723$ | $0.23213$ | $-0.00018$ |

The home configuration matrix $M = T_{0e}(\mathbf{0})$ at $\mathbf{q} = \mathbf{0}$ is:

$$M = \begin{bmatrix} 0 & 0 & 1 & 0.39136 \\ \sin\theta_w & \cos\theta_w & 0 & 0 \\ -\cos\theta_w & \sin\theta_w & 0 & 0.22647 \\ 0 & 0 & 0 & 1 \end{bmatrix}, \quad \theta_w = 0.0486795\text{ rad}$$

To compute each matrix exponential $e^{[\mathcal{S}_i]q_i} \in SE(3)$ for a unit-norm rotation axis ($\|\omega_i\| = 1$), I implemented the closed-form Rodrigues formula:

$$e^{[\mathcal{S}]\theta} = \begin{bmatrix} R(\theta) & G(\theta)\mathbf{v} \\ \mathbf{0}^T & 1 \end{bmatrix}$$

where:
- $R(\theta) = I + \sin\theta\,[\omega]_\times + (1 - \cos\theta)[\omega]_\times^2$
- $G(\theta) = I\theta + (1 - \cos\theta)[\omega]_\times + (\theta - \sin\theta)[\omega]_\times^2$

## 5. Implementation and Simulation Validation
The PoE model is implemented in `forward_kinematics.py` (with `so101_fk.py` kept as an alias) with two main functions:
- `forward_kinematics(q)`: returns the $4 \times 4$ homogeneous transformation matrix $T_{0e} \in SE(3)$.
- `fk_pos_rot(q)`: returns the TCP position vector $\mathbf{p} \in \mathbb{R}^3$ and rotation matrix $R \in SO(3)$.

Before testing on the physical robot, I validated the implementation across 12 named robot configurations and 2000 random configurations inside the joint limits in `validate_fk.py` and `mujoco_validate.py`, along with unit tests in `test_fk.py`. Table 3 compares the calculated PoE end-effector poses directly against the MuJoCo (`so101_new_calib.xml`) and URDF (`so101_new_calib.urdf`) reference models across 6 representative configurations.

**Table 3: Comparison of calculated PoE vs. MuJoCo/URDF end-effector poses across sample configurations**

| Configuration | Joint vector $\mathbf{q}$ [rad] | Calculated PoE $\mathbf{p}$ [m] | MuJoCo $\mathbf{p}$ [m] | URDF $\Delta p$ [mm] | MuJoCo $\Delta p$ [mm] | MuJoCo $\Delta R$ [deg] |
|---|---|---|---|---|---|---|
| 1. Zero (`home`) | `[0.000, 0.000, 0.000, 0.000, 0.000]` | `[0.3914, 0.0000, 0.2265]` | `[0.3914, 0.0000, 0.2265]` | $0.0093$ | $0.0115$ | $0.0000$ |
| 2. `pan +45 deg` | `[0.785, 0.000, 0.000, 0.000, 0.000]` | `[0.2881, -0.2493, 0.2265]` | `[0.2881, -0.2493, 0.2265]` | $0.0093$ | $0.0115$ | $0.0000$ |
| 3. `lift +45 deg` | `[0.000, 0.785, 0.000, 0.000, 0.000]` | `[0.3747, 0.0000, -0.0335]` | `[0.3747, 0.0000, -0.0335]` | $0.0088$ | $0.0115$ | $0.0000$ |
| 4. `elbow +90 deg` | `[0.000, 0.000, 1.571, 0.000, 0.000]` | `[0.0945, 0.0000, -0.0650]` | `[0.0945, 0.0000, -0.0650]` | $0.0105$ | $0.0115$ | $0.0000$ |
| 5. `folded` | `[0.000, -1.700, 1.600, 1.200, 0.000]` | `[0.1529, 0.0000, 0.0030]` | `[0.1529, 0.0000, 0.0030]` | $0.0104$ | $0.0115$ | $0.0000$ |
| 6. `general A` | `[0.600, 0.500, -0.900, 0.700, 1.100]` | `[0.3502, -0.2217, 0.2087]` | `[0.3502, -0.2217, 0.2087]` | $0.0109$ | $0.0115$ | $0.0000$ |

![SO-101 PoE forward kinematics skeleton and TCP coordinate frames across four sample configurations](../../artifacts/figures/kinematics/forward_kinematics_validation.png){width=80%}

**Table 4: Summary of validation checks across all configurations**

| Validation Check | Result |
|---|---|
| vs. URDF joint-origin chain across 12 named poses + 2000 random poses | Max error: $0.015\text{ mm}$, $0.0009^\circ$ |
| vs. MJCF body/quaternion chain across the same poses | Max error: $0.012\text{ mm}$, $0.0000^\circ$ |
| vs. Direct MuJoCo simulator engine (`mj_forward` in `mujoco_validate.py`) | Max error: $0.0115\text{ mm}$, $0.0000^\circ$ |
| vs. Hand-derived planar closed-form equation ($\text{pan} = \text{roll} = 0$, 500 poses) | Max error: $2.0 \times 10^{-13}\text{ m}$, $2.9 \times 10^{-14\circ}$ |
| $R \in SO(3)$ orthogonality and determinant check ($\|R^TR - I\|$, $|\det R - 1|$) | Max error: $8.3 \times 10^{-16}$ |
| Pan-axis symmetry and wrist-roll axis invariance | Max error: $< 10^{-15}$ |

The small $\sim 0.01\text{ mm}$ difference between the PoE model and the URDF/MJCF chains comes from floating-point rounding in the URDF file (which writes $\pi/2$ as `1.5708`), whereas my PoE model uses exact orthogonal unit axes.

During validation I also noticed a convention difference between the URDF and MJCF files: the MJCF `gripperframe` site is rotated by a constant $90^\circ$ about the local tool $y$-axis relative to the URDF `gripper_frame_link`, while their positions are identical. After accounting for this fixed constant tool-frame offset at $\mathbf{q} = \mathbf{0}$, the orientation error across all 2000 random configurations is zero. For Phase 2 (inverse kinematics), I am keeping the URDF TCP frame convention used in `forward_kinematics.py`.

## 6. Hardware Setup, Debugging, and Physical Testing
For hardware testing on the physical SO-101 arm, I used two scripts:
1. `fk_live_test.py`: disables servo torque so the arm can be moved by hand while streaming live encoder readings and the FK-predicted TCP coordinates. Recording two poses prints the predicted Euclidean displacement $\|\Delta \mathbf{p}\|$ to compare against ruler measurements.
2. `fk_hw_validate.py`: actively steps the physical robot through small, safe test configurations (`home`, `pan +20 deg`, `pan -20 deg`) using slow linear interpolation and prints the predicted TCP forward distance and height for ruler verification.

During initial hardware bring-up, I ran into and resolved several practical hardware issues:

- **Controller board jumper & motor IDs:** The USB controller board initially failed to communicate with the servos until I diagnosed a jumper configuration issue on the board, assigned the motor IDs individually, and completed the `lerobot-calibrate` sweep.
- **Power supply voltage limitation:** While testing active joint commands, I found that the `shoulder_lift` joint could not reliably hold or lift the arm against gravity and would sag when commanded away from upright. Checking the hardware revealed that the provided power brick outputs $7.5\text{ V}$, whereas the controller board and servos are rated for $9\text{ to }12.6\text{ V}$. Because of the reduced torque under $7.5\text{ V}$, I restricted active scripted movements in `fk_hw_validate.py` to `shoulder_pan` motions (which do not fight gravity) and added prompts to support the forearm by hand during transitions. A properly rated power supply will be needed before running full 3D trajectories in Phase 3.

## 7. AI Assistance Disclosure
Claude (Anthropic) was used as a secondary assistant during Phase 1 as follows:

- **Kinematic derivation and core FK implementation (`so101_fk.py`, `kinematic_model.md`):** I derived and implemented the PoE forward kinematics, screw axes, and transformation functions myself, starting from basic code structure. I used Claude to double-check my math derivations, verify matrix multiplication / frame conventions, and debug calculation mistakes.
- **Validation and hardware test scripts (`validate_fk.py`, `mujoco_validate.py`, `fk_live_test.py`, `fk_hw_validate.py`):** I wrote and adapted the testing workflow and used Claude to help fix bugs in the scripts, structure the MuJoCo `mj_forward` cross-check, and add safety interpolation for the hardware test script.
- **Hardware troubleshooting:** All physical assembly checks, motor ID setup, calibration sweeps (`lerobot-calibrate`), and physical measurements on the SO-101 arm were done by me in the lab. I used Claude as a sounding board while troubleshooting the USB controller jumper setting and diagnosing why the $7.5\text{ V}$ power supply was causing low servo torque on the shoulder lift joint.
