
import numpy as np

# DH parameters
a = [0, -0.425, -0.39225, 0, 0, 0]

d = [0.089159, 0, 0, 0.10915, 0.09465, 0.0823]

alpha = [np.pi/2, 0, 0, np.pi/2, -np.pi/2, 0]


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

    for i in range(6):
        A = DH(q[i], d[i], a[i], alpha[i])
        T = T @ A
        transforms.append(T.copy())

    return T, transforms


# 3. Geometric position Jacobian
def Jacobian(q):

    T, transforms = FK(q)

    p_ee = T[:3, 3]

    J = np.zeros((3, 6))

    for i in range(6):

        # z axis of frame i in base coordinates
        z = transforms[i][:3, 2]

        # Origin of frame i in base coordinates
        p = transforms[i][:3, 3]

        # Revolute joint Jacobian column
        J[:, i] = np.cross(z, p_ee - p)

    return J


# 4. Iterative inverse kinematics
def iterative_IK(q_initial, p_goal,
                 gain=0.2, tolerance=0.001,
                 max_iterations=500):

    q = np.array(q_initial, dtype=float)

    for iteration in range(max_iterations):

        T, _ = FK(q)

        p_current = T[:3, 3]

        error = p_goal - p_current

        if np.linalg.norm(error) < tolerance:
            print("Converged in", iteration, "iterations")
            return q

        J = Jacobian(q)

        dq = gain * np.linalg.pinv(J) @ error

        q = q + dq

    print("IK did not converge")
    return q


# 5. Example
q_start = np.array([0, -np.pi/2, np.pi/2,
                    -np.pi/2, -np.pi/2, 0])

T_start, _ = FK(q_start)

p_start = T_start[:3, 3]

# Move end effector 10 cm in X and 5 cm in Z
p_goal = p_start + np.array([0.10, 0, 0.05])

q_goal = iterative_IK(q_start, p_goal)

print("Initial position:", p_start)
print("Desired position:", p_goal)
print("Final joint angles (degrees):", np.degrees(q_goal))

T_final, _ = FK(q_goal)
print("Final position:", T_final[:3, 3])
