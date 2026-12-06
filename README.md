# Nanoparticles Fabrication

Robotic arm kinematics, orientation analysis, and Arduino-based motion control for the **Lynxmotion AL5D** 4-DOF manipulator (plus gripper), alongside **UR5e** 6-DOF kinematics reference examples and hardware servo calibration notes.

---

## Repository Structure

```text
Nanoparticles_Fabrication/
├── Additional Notes/
│   ├── IAVSServoMotorZeros.txt            # Recorded servo zero / open-gripper values
│   └── NICHEServoMotorZeros.txt           # Recorded servo zero / open-gripper values
├── Arduino/
│   ├── ForwardKinematics/
│   │   └── ForwardKinematics.ino          # AL5D 4-DOF DH forward kinematics & smooth serial controller
│   ├── InverseKinematics/
│   │   └── InverseKinematics.ino          # AL5D closed-form IK & auto-pitch serial controller
│   └── InverseKinematicsPreset/
│       └── InverseKinematicsPreset.ino    # Automated 7-step Pick & Place IK sequence + manual commands
├── Kinematics/
│   ├── AL5D_IK.py                         # Interactive AL5D analytical + damped least-squares IK CLI
│   ├── DHTable.py                         # AL5D standard DH forward kinematics & Euler orientation
│   ├── Eulers.py                          # Analytical ZYX Roll-Pitch-Yaw vs. SciPy Euler verification
│   └── InverseKinematics_Analytical.py    # Standalone AL5D closed-form IK solver & servo angle converter
├── UR5Examples/
│   ├── DH_HR5.py                          # UR5e 6-DOF standard DH forward kinematics example
│   └── UR5_IK.py                          # UR5e 3×6 Jacobian pseudoinverse iterative IK example
└── README.md
```

---

## Lynxmotion AL5D Kinematic Model

All AL5D Python scripts (`Kinematics/`) and Arduino sketches (`Arduino/`) share the same **4-DOF standard Denavit–Hartenberg (DH)** model (meters and radians):

| Joint | Link / Function | $a_i$ (m) | $d_i$ (m) | $\alpha_i$ (rad) | Joint Variable |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 1 | Base rotation | `0.0` | `0.07` | $\pi / 2$ | $\theta_1$ |
| 2 | Shoulder | `0.147` | `0.0` | `0.0` | $\theta_2$ |
| 3 | Elbow | `0.17255` | `0.0` | `0.0` | $\theta_3$ |
| 4 | Wrist pitch | `0.088` | `0.0` | `0.0` | $\theta_4$ |

- **Maximum reach from shoulder `(0, 0, 0.07)` m**: $R_{\max} = a_2 + a_3 + a_4 = 0.40755\text{ m}$
- **Minimum shoulder-to-wrist reach** (as defined in `InverseKinematics.ino`): $R_{\min} = a_3 - a_2 = 0.02555\text{ m}$
- **Gripper pitch**: $\phi = \theta_2 + \theta_3 + \theta_4$ (angle of the end-effector link relative to the horizontal plane)

### DH-to-Servo Angle Mapping

Physical servo commands (`0`–`180` deg) are computed from DH joint angles ($\theta_i$ in degrees) using:

```text
ServoAngle[i] = SERVO_ZERO[i] + SERVO_DIR[i] * DH_Theta[i]
```

| Joint | Servo Index | `SERVO_ZERO` (deg) | `SERVO_DIR` | Physical Limits (deg) |
| :--- | :---: | :---: | :---: | :---: |
| Base | 0 | `0.0` | `+1.0` | `0` – `180` |
| Shoulder | 1 | `180.0` | `-1.0` | `0` – `180` |
| Elbow | 2 | `180.0` | `+1.0` | `0` – `180` |
| Wrist | 3 | `90.0` | `+1.0` | `0` – `180` |
| Gripper | 4 | `90.0` (Arduino FK/IK default) | — | `0` – `180` |

**Verified Reference Poses** (documented in the Arduino sketches):
- **Horizontal forward**: DH `[0, 0, 0, 0]` deg $\rightarrow$ Servos `[0, 180, 180, 90, 90]` deg $\rightarrow$ TCP `X = 0.4075 m, Y = 0.0000 m, Z = 0.0700 m`
- **Completely vertical** (startup pose): DH `[0, 90, 0, 0]` deg $\rightarrow$ Servos `[0, 90, 180, 90, 90]` deg (`Gripper = 0` deg in `InverseKinematicsPreset.ino`) $\rightarrow$ TCP `X = 0.0000 m, Y = 0.0000 m, Z = 0.4776 m`

### Servo Calibration Notes (`Additional Notes/`)

Both [IAVSServoMotorZeros.txt](Additional%20Notes/IAVSServoMotorZeros.txt) and [NICHEServoMotorZeros.txt](Additional%20Notes/NICHEServoMotorZeros.txt) record the following baseline servo zero / reference values:

| Joint | Recorded Value |
| :--- | :--- |
| Base | `1500` |
| Shoulder | `1710` |
| Elbow | `1250` |
| Wrist | `1650` |
| Gripper | `1000` (Open Gripper condition) |

---

## Arduino Controllers (`Arduino/`)

All three sketches require the standard Arduino `<Servo.h>` library and use identical pin assignments, serial settings, and non-blocking smooth interpolation.

### Hardware Wiring & Serial Settings

| Pin | Servo Channel |
| :---: | :--- |
| `2` | Base Servo (Joint 1) |
| `3` | Shoulder Servo (Joint 2) |
| `4` | Elbow Servo (Joint 3) |
| `5` | Wrist Servo (Joint 4) |
| `6` | Gripper Servo (Joint 5) |

- **Serial Baud Rate**: `115200`
- **Line Ending**: `Both NL & CR` (or `Newline`)
- **Smooth Motion Engine**: Updates every `20 ms` (`50 Hz`) with a default step size of `1.0 deg/step` (`50 deg/s`) to prevent sudden jerking.

### Sketches & Commands

#### 1. [ForwardKinematics.ino](Arduino/ForwardKinematics/ForwardKinematics.ino)
Computes the 4-DOF transformation matrix $T = A_1 A_2 A_3 A_4$ on the microcontroller, moves the arm smoothly to commanded DH angles, and prints DH angles, servo angles, TCP `(x, y, z)` in `m` and `mm`, and the 4×4 matrix `T`.

| Serial Command | Action |
| :--- | :--- |
| `<t1> <t2> <t3> <t4>` | Move to 4 DH joint angles in degrees (space- or comma-separated, e.g., `0 0 0 0`, `90 90 -90 0`) |
| `vert` | Move to vertical pose (`DH [0, 90, 0, 0]`) |
| `g <angle>` | Move gripper servo (`0`–`180` deg, e.g., `g 120`) |
| `speed <deg_per_step>` | Adjust glide speed (`0.1 < speed <= 5.0`, default `1.0`) |

#### 2. [InverseKinematics.ino](Arduino/InverseKinematics/InverseKinematics.ino)
Solves closed-form $O(1)$ 4-DOF analytical IK (`solveIKFixedPitch`) using the elbow-down branch ($\theta_3 \le 0$) to stay within the elbow servo `[0, 180]` deg bounds, validates reachability (`0.5 mm` boundary tolerance) and servo limits (`0.5 deg` tolerance), and verifies each solution with forward kinematics (`FK Verification Position Error` in `mm`).

- **Unit auto-detection**: If any input coordinate exceeds `2.0` in magnitude (`|x| > 2.0`, `|y| > 2.0`, or `|z| > 2.0`), coordinates are treated as **millimeters** and converted to meters.
- **Auto-pitch (`solveIKAuto`)**: When pitch is omitted (`x y z`), searches candidate pitches `[0, -15, -30, -45, -60, -75, -90, 15, 30, 45, 60, 75, 90]` deg for a valid solution within servo limits.

| Serial Command | Action |
| :--- | :--- |
| `<x> <y> <z> <pitch>` | Move TCP to `(x, y, z)` with explicit pitch in degrees (e.g., `0.25 0.10 0.15 0` or `250 100 150 0`) |
| `<x> <y> <z>` | Move TCP to `(x, y, z)` with auto-selected pitch |
| `vert` | Move to vertical pose (`DH [0, 90, 0, 0]`) |
| `horiz` | Move to horizontal forward pose (`DH [0, 0, 0, 0]`) |
| `g <angle>` | Move gripper servo (`0`–`180` deg) |
| `speed <deg_per_step>` | Adjust glide speed (`0.1 <= speed <= 5.0`, default `1.0`) |

#### 3. [InverseKinematicsPreset.ino](Arduino/InverseKinematicsPreset/InverseKinematicsPreset.ino)
Initializes the arm in the vertical pose with the gripper open (`0` deg) and waits for a serial trigger to execute a 7-step Pick & Place routine while still supporting manual commands.

**Automated 7-Step Sequence** (triggered by `start`, `run`, `preset`, or `go`):
1. Move to start upright pose (`DH [0, 90, 0, 0]`, Gripper `0°` open)
2. Move to Pick target (`X = -0.02 m, Y = 0.20 m, Z = 0.01 m, Pitch = -90°`)
3. Close gripper to `150°`
4. Lift back to default upright pose (`DH [0, 90, 0, 0]`, Gripper `150°`)
5. Move to Place target (`X = 0.10 m, Y = 0.10 m, Z = 0.05 m, Pitch = -90°`)
6. Open gripper to `0°`
7. Return to default upright pose (`DH [0, 90, 0, 0]`, Gripper `0°`)

| Serial Command | Action |
| :--- | :--- |
| `start` / `run` / `preset` / `go` | Execute the 7-step Pick & Place sequence |
| `vert` | Move to vertical upright pose with gripper open (`0°`) |
| `<x> <y> <z> [pitch]` | Manual Cartesian move (defaults pitch to `-90.0°` if omitted; auto-converts mm if `> 2.0`) |
| `g <angle>` | Move gripper servo (`0`–`180` deg) |
| `speed <deg_per_step>` | Adjust glide speed (`0.1 <= speed <= 5.0`, default `1.0`) |

---

## Python Kinematics Scripts (`Kinematics/`)

### Prerequisites

Python 3 with `numpy` and `scipy`:

```bash
pip install numpy scipy
```

### Scripts

- **[DHTable.py](Kinematics/DHTable.py)** — Implements `calculate_A(a, alpha, d, theta)` for the AL5D DH table, computes $T = A_1 A_2 A_3 A_4$ for `theta_deg = [0, 90, -90, 0]`, and prints `T`, TCP `(x, y, z)`, rotation matrix `R`, and `'xyz'` extrinsic Euler angles via `scipy.spatial.transform.Rotation`.
  ```bash
  python Kinematics/DHTable.py
  ```
- **[Eulers.py](Kinematics/Eulers.py)** — Implements analytical ZYX Roll-Pitch-Yaw extraction (`rot_to_euler_rpy(R)`) with gimbal-lock handling (`sy < 1e-6`), evaluates `theta_deg = [0, 90, -90, 180]`, and cross-checks against SciPy's `'xyz'` extrinsic Euler representation.
  ```bash
  python Kinematics/Eulers.py
  ```
- **[InverseKinematics_Analytical.py](Kinematics/InverseKinematics_Analytical.py)** — Closed-form elbow-down IK solver (`solve_ik_for_pitch`, `inverse_kinematics`) with auto-pitch scanning from `-90°` to `+90°` (in `5°` increments, prioritizing `0°`) against `[0, 180]` deg physical servo limits. Its `__main__` example solves `x = 0.3195 m, y = 0.0 m, z = 0.158 m` at `desired_pitch = 90°`, printing DH angles, Arduino servo angles, rotation matrix, Euler angles, and FK position error.
  ```bash
  python Kinematics/InverseKinematics_Analytical.py
  ```
- **[AL5D_IK.py](Kinematics/AL5D_IK.py)** — Interactive CLI IK solver combining:
  - Closed-form `analytic_IK(p_goal, pitch_goal, elbow_up, reach_back)` (searches both `elbow_up`/`elbow_down` and `reach_back` branches when pitch is specified)
  - Damped least-squares geometric Jacobian IK (`iterative_IK`, used for position-only targets or fallback across multi-pose seeds)
  - Full FK report (`report(q)`) including a ready-to-paste `theta_deg` array for verification in [DHTable.py](Kinematics/DHTable.py) *(note: output text refers to `AL5D_DHTable.py`, which corresponds to `Kinematics/DHTable.py`)*.
  ```bash
  python Kinematics/AL5D_IK.py
  ```

---

## UR5e Reference Examples (`UR5Examples/`)

Reference scripts modeling the 6-DOF **UR5e** manipulator using standard DH parameters:

```python
a     = [0, -0.425, -0.39225, 0, 0, 0]                 # meters
d     = [0.089159, 0, 0, 0.10915, 0.09465, 0.0823]     # meters
alpha = [pi/2, 0, 0, pi/2, -pi/2, 0]                   # radians
```

- **[DH_HR5.py](UR5Examples/DH_HR5.py)** — Computes 6-DOF forward kinematics (`T`, `(x, y, z)`, `R`, and `'xyz'` Euler angles via `scipy`) for `theta_deg = [0, -90, 90, -90, -90, 0]`.
  ```bash
  python UR5Examples/DH_HR5.py
  ```
- **[UR5_IK.py](UR5Examples/UR5_IK.py)** — Implements `FK`, a 3×6 geometric position `Jacobian`, and pseudoinverse (`np.linalg.pinv`) `iterative_IK` (`numpy` only), starting from `q_start = [0, -pi/2, pi/2, -pi/2, -pi/2, 0]` and solving for a `+0.10 m` X / `+0.05 m` Z displacement.
  ```bash
  python UR5Examples/UR5_IK.py
  ```
