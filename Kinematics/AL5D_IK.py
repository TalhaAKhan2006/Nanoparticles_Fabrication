
import numpy as np

from scipy.spatial.transform import Rotation

# AL5D DH parameters (meters and radians) -- same table as AL5D_DHTable.py
a = [0, 0.147, 0.17255, 0.088]

d = [0.07, 0, 0, 0]

alpha = [np.pi/2, 0, 0, 0]

N_JOINTS = 4


# 1. Standard DH transformation matrix
def DH(theta, d, a, alpha):

    c = np.cos(theta)
    s = np.sin(theta)
    ca = np.cos(alpha)
    sa = np.sin(alpha)

    A = np.array([
        [c, -s*ca,  s*sa, a*c],
        [s,  c*ca, -c*sa, a*s],
        [0,    sa,    ca,   d],
        [0,     0,     0,   1]
    ])

    return A


# 2. Forward kinematics
def FK(q):

    T = np.eye(4)

    # Store all transformations
    transforms = [T.copy()]

    for i in range(N_JOINTS):
        A = DH(q[i], d[i], a[i], alpha[i])
        T = T @ A
        transforms.append(T.copy())

    return T, transforms


# Gripper pitch: angle of the last link above the horizontal plane.
# Joints 2-4 all rotate about the same (horizontal) axis, so it is their sum.
def pitch(q):
    return q[1] + q[2] + q[3]


def wrap(q):
    # Wrap angles to (-pi, pi]
    return -((-np.asarray(q) + np.pi) % (2*np.pi) - np.pi)


# 3. Geometric Jacobian
#    rows 0-2: end-effector position
#    row 3   : gripper pitch (optional)
def Jacobian(q, use_pitch=False):

    T, transforms = FK(q)

    p_ee = T[:3, 3]

    J = np.zeros((4 if use_pitch else 3, N_JOINTS))

    for i in range(N_JOINTS):

        # z axis of frame i in base coordinates
        z = transforms[i][:3, 2]

        # Origin of frame i in base coordinates
        p = transforms[i][:3, 3]

        # Revolute joint Jacobian column
        J[:3, i] = np.cross(z, p_ee - p)

    if use_pitch:
        J[3, 1:] = 1.0      # d(pitch)/dq = [0, 1, 1, 1]

    return J


# 4. Iterative inverse kinematics (damped least squares)
#    p_goal     : desired end-effector position [x, y, z] in meters
#    pitch_goal : desired gripper pitch in radians (None = position only)
#                 Pitch is measured in the arm's own vertical plane, so it
#                 depends on which side the arm reaches from. For targets
#                 reached "over the top" (behind the base), start from a
#                 q_initial on that side, e.g. q1 = atan2(y, x) + pi.
#    Returns (q, converged)
def iterative_IK(q_initial, p_goal, pitch_goal=None,
                 gain=0.5, damping=0.01,
                 tolerance=0.001, pitch_tolerance=np.deg2rad(0.1),
                 max_step=0.2, max_iterations=500, verbose=True):

    q = np.array(q_initial, dtype=float)
    p_goal = np.asarray(p_goal, dtype=float)
    use_pitch = pitch_goal is not None

    for iteration in range(max_iterations):

        T, _ = FK(q)

        p_current = T[:3, 3]

        error = p_goal - p_current

        pos_ok = np.linalg.norm(error) < tolerance

        if use_pitch:
            pitch_error = wrap(pitch_goal - pitch(q))
            error = np.append(error, pitch_error)
            pitch_ok = abs(pitch_error) < pitch_tolerance
        else:
            pitch_ok = True

        if pos_ok and pitch_ok:
            if verbose:
                print("Converged in", iteration, "iterations")
            return wrap(q), True

        J = Jacobian(q, use_pitch)

        # Damped least squares: stays stable near singularities
        # (arm fully stretched, target on the base axis, ...)
        JJt = J @ J.T + damping**2 * np.eye(J.shape[0])
        dq = gain * J.T @ np.linalg.solve(JJt, error)

        # Limit the step size so far-away / unreachable targets don't make it jump
        step = np.max(np.abs(dq))
        if step > max_step:
            dq *= max_step / step

        q = q + dq

    if verbose:
        print("IK did not converge")
    return wrap(q), False


# 5. Closed-form inverse kinematics (exact, used to cross-check the iterative one)
#    Requires a pitch, since 4 joints need 4 constraints.
#    elbow_up   : choose the elbow-up or elbow-down branch
#    reach_back : rotate the base 180 deg and reach over the top
#                 (pitch is then measured in that flipped arm plane)
#    Returns (q, reachable)
def analytic_IK(p_goal, pitch_goal, elbow_up=True, reach_back=False):

    x, y, z = p_goal

    # Base rotation
    q1 = np.arctan2(y, x)

    # Work in the vertical plane of the arm: r = horizontal reach, s = height
    r = np.hypot(x, y)

    if reach_back:
        q1 = q1 + np.pi
        r = -r
    s = z - d[0]

    # Wrist point = target minus the last link along the pitch direction
    r_w = r - a[3] * np.cos(pitch_goal)
    s_w = s - a[3] * np.sin(pitch_goal)

    # Two-link planar IK (shoulder + elbow), law of cosines
    D = (r_w**2 + s_w**2 - a[1]**2 - a[2]**2) / (2 * a[1] * a[2])

    if abs(D) > 1:
        return None, False

    sin_q3 = np.sqrt(1 - D**2)
    q3 = np.arctan2(-sin_q3 if elbow_up else sin_q3, D)

    q2 = np.arctan2(s_w, r_w) - np.arctan2(a[2] * np.sin(q3),
                                           a[1] + a[2] * np.cos(q3))

    q4 = pitch_goal - q2 - q3

    return wrap([q1, q2, q3, q4]), True


# 6. Solve for a target, trying several approaches so that any reachable
#    point gets an answer.
#    pitch_goal = None -> position only (IK picks the gripper pitch)
#    Returns (q, solved)
MAX_REACH = a[1] + a[2] + a[3]      # distance from the shoulder (0, 0, d1)


def solve(p_goal, pitch_goal=None):

    p_goal = np.asarray(p_goal, dtype=float)
    x, y, z = p_goal

    if np.linalg.norm(p_goal - [0, 0, d[0]]) > MAX_REACH:
        return None, False

    # With a pitch the problem is fully constrained: use the exact solution
    if pitch_goal is not None:
        for reach_back in (False, True):
            for elbow_up in (True, False):
                q, ok = analytic_IK(p_goal, pitch_goal, elbow_up, reach_back)
                if ok:
                    return q, True

    # Position only (or analytic failed): iterate from a few starting poses
    base = np.arctan2(y, x)
    seeds = [
        [base,         np.pi/2, -np.pi/2,  0],          # forearm horizontal
        [base,         np.pi/2, -np.pi/2, -np.pi/2],    # gripper pointing down
        [base,         np.pi/4, -np.pi/2, -np.pi/4],
        [base + np.pi, np.pi/2,  np.pi/2,  0],          # reach over the top
    ]
    for seed in seeds:
        q, ok = iterative_IK(seed, p_goal, pitch_goal, tolerance=1e-7,
                             pitch_tolerance=1e-7, max_iterations=3000,
                             verbose=False)
        if ok:
            return q, True

    return None, False


# 7. Print a solution in the same format as AL5D_DHTable.py
def report(q):

    theta_deg = np.degrees(q)

    print("\nJoint angles (degrees):")
    for i, t in enumerate(theta_deg, start=1):
        print(f"theta{i} = {t:.4f}")

    print("\nTo check in AL5D_DHTable.py:")
    print("theta_deg = np.array([" + ", ".join(f"{t:.4f}" for t in theta_deg) + "])")

    # --- identical to the output section of AL5D_DHTable.py ---
    T, _ = FK(q)

    print("\nEnd-effector transformation matrix:")
    print(np.round(T, 2))

    x = T[0, 3]
    y = T[1, 3]
    z = T[2, 3]

    print("\nEnd-effector position:")
    print("x =", round(x, 4))
    print("y =", round(y, 4))
    print("z =", round(z, 4))

    R = T[:3, :3]

    print("\nEnd-effector rotation matrix:")
    print(np.round(R, 4))

    euler = Rotation.from_matrix(R).as_euler('xyz', degrees = True)

    print("\nEnd-effector rotation (Euler xyz, degrees):")
    print(euler)

    print("\nGripper pitch (degrees):", round(np.degrees(pitch(q)), 4))


# 8. Read numbers from the keyboard
def read_target():

    while True:
        try:
            text = input("\nEnter target x y z in meters (or q to quit): ").strip()
        except EOFError:
            return None

        if text.lower() in ("q", "quit", "exit"):
            return None

        parts = text.replace(",", " ").split()
        if len(parts) != 3:
            print("Please enter exactly three numbers, e.g. 0.2 0.1 0.1")
            continue

        try:
            return np.array([float(v) for v in parts])
        except ValueError:
            print("Could not read those numbers, try again.")


def read_pitch():

    while True:
        try:
            text = input("Gripper pitch in degrees (press Enter to let the IK choose): ").strip()
        except EOFError:
            return None

        if text == "":
            return None

        try:
            return np.deg2rad(float(text))
        except ValueError:
            print("Could not read that number, try again.")


# 9. Main program
if __name__ == "__main__":

    print("AL5D inverse kinematics")
    print(f"Max reach: {MAX_REACH:.4f} m from the shoulder at (0, 0, {d[0]})")

    while True:

        p_goal = read_target()
        if p_goal is None:
            break

        pitch_goal = read_pitch()

        q, ok = solve(p_goal, pitch_goal)

        if not ok:
            print("\nTarget is not reachable", end="")
            print("." if pitch_goal is None else " with that gripper pitch.")
            continue

        report(q)
