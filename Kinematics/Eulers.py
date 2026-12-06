import numpy as np
from scipy.spatial.transform import Rotation

# Function to calculate Ai using standard DH parameters
def calculate_A(a, alpha, d, theta):
    ca = np.cos(alpha)
    sa = np.sin(alpha)
    ct = np.cos(theta)
    st = np.sin(theta)

    A = np.array([
        [ct, -st*ca,  st*sa, a*ct],
        [st,  ct*ca, -ct*sa, a*st],
        [0,      sa,     ca,    d],
        [0,       0,      0,    1]
    ])

    return A


# Analytical conversion: Rotation Matrix -> Euler Angles (Roll-Pitch-Yaw / ZYX convention)
def rot_to_euler_rpy(R):
    """
    Extracts Euler angles (Roll, Pitch, Yaw) from a 3x3 rotation matrix R.
    Standard Robotics Convention (ZYX):
      - Yaw   (rz): Rotation about Z
      - Pitch (ry): Rotation about Y
      - Roll  (rx): Rotation about X
    """
    sy = np.sqrt(R[0, 0]**2 + R[1, 0]**2)
    is_singular = sy < 1e-6  # Check for Gimbal Lock

    if not is_singular:
        rx = np.arctan2(R[2, 1], R[2, 2])       # Roll  (around X)
        ry = np.arctan2(-R[2, 0], sy)           # Pitch (around Y)
        rz = np.arctan2(R[1, 0], R[0, 0])       # Yaw   (around Z)
    else:
        # Gimbal Lock case (ry is +- 90 deg)
        rx = np.arctan2(-R[1, 2], R[1, 1])
        ry = np.arctan2(-R[2, 0], sy)
        rz = 0.0

    return rx, ry, rz


# AL5D DH parameters (meters and radians)
a = np.array([0, 0.147, 0.17255, 0.088])
d = np.array([0.07, 0, 0, 0])
alpha = np.array([np.pi/2, 0, 0, 0])

# Joint angles in degrees
theta_deg = np.array([0, 90, -90, 180])

# Convert to radians
theta = np.deg2rad(theta_deg)

# Calculate individual transformation matrices
A1 = calculate_A(a[0], alpha[0], d[0], theta[0])
A2 = calculate_A(a[1], alpha[1], d[1], theta[1])
A3 = calculate_A(a[2], alpha[2], d[2], theta[2])
A4 = calculate_A(a[3], alpha[3], d[3], theta[3])

# Transformation from base to end effector
T = A1 @ A2 @ A3 @ A4 

print("End-effector transformation matrix (T):")
print(np.round(T, 4))

# End-effector position
x = T[0, 3]
y = T[1, 3]
z = T[2, 3]

print("\nEnd-effector position (m):")
print(f"x = {x:.4f}")
print(f"y = {y:.4f}")
print(f"z = {z:.4f}")

# End-effector orientation matrix (3x3)
R = T[:3, :3]

print("\nEnd-effector rotation matrix (R):")
print(np.round(R, 4))

# ==============================================================
# 1. Convert Rotation Matrix to Euler Angles (Analytical / atan2)
# ==============================================================
roll_rad, pitch_rad, yaw_rad = rot_to_euler_rpy(R)

roll_deg  = np.rad2deg(roll_rad)
pitch_deg = np.rad2deg(pitch_rad)
yaw_deg   = np.rad2deg(yaw_rad)

print("\n--- Euler Angles (Analytical: Roll-Pitch-Yaw / ZYX) ---")
print(f"Roll  (X-axis): {roll_deg:8.2f}°  ({roll_rad:7.4f} rad)")
print(f"Pitch (Y-axis): {pitch_deg:8.2f}°  ({pitch_rad:7.4f} rad)")
print(f"Yaw   (Z-axis): {yaw_deg:8.2f}°  ({yaw_rad:7.4f} rad)")

# ==============================================================
# 2. Verification using SciPy
# ==============================================================
euler_scipy = Rotation.from_matrix(R).as_euler('xyz', degrees=True)

print("\n--- Verification using SciPy ('xyz' extrinsic) ---")
print(f"Roll  (X): {euler_scipy[0]:.2f}°")
print(f"Pitch (Y): {euler_scipy[1]:.2f}°")
print(f"Yaw   (Z): {euler_scipy[2]:.2f}°")