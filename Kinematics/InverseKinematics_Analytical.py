import numpy as np
from scipy.spatial.transform import Rotation

# =============================================================================
# AL5D DH Parameters (meters and radians, matching DHTable.py)
# =============================================================================
a = np.array([0.0, 0.147, 0.17255, 0.088])
d = np.array([0.07, 0.0, 0.0, 0.0])
alpha = np.array([np.pi / 2.0, 0.0, 0.0, 0.0])

# Servo calibration (matching ForwardKinematics.ino)
SERVO_ZERO = np.array([0.0, 180.0, 180.0, 90.0])
SERVO_DIR  = np.array([1.0, -1.0,   1.0,  1.0])


# =============================================================================
# 1. Standard DH Transformation Matrix & Forward Kinematics
# =============================================================================
def calculate_A(a, alpha, d, theta):
    ca = np.cos(alpha)
    sa = np.sin(alpha)
    ct = np.cos(theta)
    st = np.sin(theta)

    return np.array([
        [ct, -st*ca,  st*sa, a*ct],
        [st,  ct*ca, -ct*sa, a*st],
        [0,      sa,     ca,    d],
        [0,       0,      0,    1]
    ])


def forward_kinematics(theta):
    A1 = calculate_A(a[0], alpha[0], d[0], theta[0])
    A2 = calculate_A(a[1], alpha[1], d[1], theta[1])
    A3 = calculate_A(a[2], alpha[2], d[2], theta[2])
    A4 = calculate_A(a[3], alpha[3], d[3], theta[3])
    T = A1 @ A2 @ A3 @ A4
    return T


# =============================================================================
# 2. Analytical Inverse Kinematics
# =============================================================================
def solve_ik_for_pitch(x, y, z, pitch_rad):
    """Analytically solves joint angles for a given end-effector pitch angle."""
    r = np.hypot(x, y)
    theta1 = np.arctan2(y, x) if r > 1e-6 else 0.0

    # Wrist center position
    rw = r - a[3] * np.cos(pitch_rad)
    zw = (z - d[0]) - a[3] * np.sin(pitch_rad)

    # Law of Cosines for elbow joint (theta3)
    D_sq = rw**2 + zw**2
    cos_theta3 = (D_sq - a[1]**2 - a[2]**2) / (2.0 * a[1] * a[2])

    # Check reachability (allowing 0.2 mm numerical tolerance)
    if cos_theta3 > 1.0 + 2e-4 or cos_theta3 < -1.0 - 2e-4:
        return None

    cos_theta3 = np.clip(cos_theta3, -1.0, 1.0)
    # AL5D physical elbow is elbow-down (theta3 <= 0) to match servo 3 (0-180 deg)
    theta3 = np.arctan2(-np.sqrt(1.0 - cos_theta3**2), cos_theta3)

    # Shoulder joint (theta2)
    k1 = a[1] + a[2] * np.cos(theta3)
    k2 = a[2] * np.sin(theta3)
    theta2 = np.arctan2(k1 * zw - k2 * rw, k1 * rw + k2 * zw)

    # Wrist pitch joint (theta4)
    theta4 = pitch_rad - (theta2 + theta3)

    return np.array([theta1, theta2, theta3, theta4])


def inverse_kinematics(x, y, z, pitch_deg=None):
    """
    Computes the 4 DH joint angles given TCP (x, y, z).
    If pitch_deg is None, automatically finds a pitch angle that fits within
    the physical servo limits [0, 180 deg].
    """
    if pitch_deg is not None:
        q = solve_ik_for_pitch(x, y, z, np.deg2rad(pitch_deg))
        if q is not None:
            return q
        raise ValueError(f"Target position ({x}, {y}, {z}) is unreachable with pitch {pitch_deg}°")

    # Auto-pitch: prioritize natural horizontal (0°), then scan achievable angles
    candidate_pitches = [0.0] + list(np.arange(-90.0, 95.0, 5.0))
    for p in candidate_pitches:
        q = solve_ik_for_pitch(x, y, z, np.deg2rad(p))
        if q is not None:
            # Check servo ranges [0, 180 deg]
            servos = SERVO_ZERO + SERVO_DIR * np.rad2deg(q)
            if np.all((servos >= -0.1) & (servos <= 180.1)):
                return q

    # If no angle in range met strict servo bounds, return the closest geometric solution
    for p in candidate_pitches:
        q = solve_ik_for_pitch(x, y, z, np.deg2rad(p))
        if q is not None:
            return q

    raise ValueError(f"Target position ({x}, {y}, {z}) is out of reach.")


# =============================================================================
# 3. Main Script: Set Target (x, y, z) and Run
# =============================================================================
if __name__ == "__main__":
    # --- Target End-Effector Position in meters ---
    x = 0.3195 
    y = 0.0
    z = 0.158

    # Optional: specify desired pitch angle (deg), or leave None for auto-pitch
    desired_pitch = 90

    print("=" * 60)
    print("      AL5D ROBOTIC ARM - INVERSE KINEMATICS SOLVER")
    print("=" * 60)
    print(f"Target Position:  x = {x:.4f} m,  y = {y:.4f} m,  z = {z:.4f} m")

    # 1. Compute Inverse Kinematics
    theta = inverse_kinematics(x, y, z, pitch_deg=desired_pitch)
    theta_deg = np.rad2deg(theta)

    # 2. Compute Physical Servo Angles (0 - 180 deg)
    servo_deg = SERVO_ZERO + SERVO_DIR * theta_deg

    print("\nCalculated Joint Angles (radians):")
    print(np.round(theta, 4))

    print("\nCalculated Joint Angles (degrees):")
    print(f"  Theta 1 (Base):     {theta_deg[0]:8.2f} deg")
    print(f"  Theta 2 (Shoulder): {theta_deg[1]:8.2f} deg")
    print(f"  Theta 3 (Elbow):    {theta_deg[2]:8.2f} deg")
    print(f"  Theta 4 (Wrist):    {theta_deg[3]:8.2f} deg")

    print("\nPhysical Servo Angles (0 - 180 deg for Arduino):")
    print(f"  Servo 1 (Base):     {servo_deg[0]:8.2f} deg")
    print(f"  Servo 2 (Shoulder): {servo_deg[1]:8.2f} deg")
    print(f"  Servo 3 (Elbow):    {servo_deg[2]:8.2f} deg")
    print(f"  Servo 4 (Wrist):    {servo_deg[3]:8.2f} deg")

    # 3. Compute Forward Kinematics to extract End-Effector Rotation Matrix & Pose
    T = forward_kinematics(theta)
    R = T[:3, :3]
    actual_pos = T[:3, 3]

    print("\nEnd-Effector Rotation Matrix (R):")
    print(np.round(R, 4))

    # 4. Extract Euler Angles (Roll, Pitch, Yaw in 'xyz' extrinsic degrees)
    euler = Rotation.from_matrix(R).as_euler('xyz', degrees=True)
    print("\nEnd-Effector Euler Angles (xyz extrinsic degrees):")
    print(f"  Roll  (X): {euler[0]:8.2f} deg")
    print(f"  Pitch (Y): {euler[1]:8.2f} deg")
    print(f"  Yaw   (Z): {euler[2]:8.2f} deg")

    # 5. Position Verification Check
    pos_error_mm = np.linalg.norm(actual_pos - np.array([x, y, z])) * 1000.0
    print(f"\nFK Verification Position:")
    print(f"  x = {actual_pos[0]:.4f} m, y = {actual_pos[1]:.4f} m, z = {actual_pos[2]:.4f} m")
    print(f"  Position Error: {pos_error_mm:.4f} mm")
    print("=" * 60)
