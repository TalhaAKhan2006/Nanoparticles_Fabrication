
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


# UR5e DH parameters (meters and radians)
a = np.array([0, -0.425, -0.39225, 0, 0, 0])

d = np.array([0.089159, 0, 0, 0.10915, 0.09465, 0.0823])

alpha = np.array([
    np.pi/2, 0, 0, np.pi/2, -np.pi/2, 0
])

# Joint angles in degrees
theta_deg = np.array([0, -90, 90, -90, -90, 0])

# Convert to radians
theta = np.deg2rad(theta_deg)


# Calculate individual transformation matrices
A1 = calculate_A(a[0], alpha[0], d[0], theta[0])
A2 = calculate_A(a[1], alpha[1], d[1], theta[1])
A3 = calculate_A(a[2], alpha[2], d[2], theta[2])
A4 = calculate_A(a[3], alpha[3], d[3], theta[3])
A5 = calculate_A(a[4], alpha[4], d[4], theta[4])
A6 = calculate_A(a[5], alpha[5], d[5], theta[5])


# Transformation from base to end effector
T = A1 @ A2 @ A3 @ A4 @ A5 @ A6

print("End-effector transformation matrix:")
print(np.round(T, 2))


# End-effector position
x = T[0, 3]
y = T[1, 3]
z = T[2, 3]

print("\nEnd-effector position:")
print("x =", round(x, 4))
print("y =", round(y, 4))
print("z =", round(z, 4))


# End-effector orientation
R = T[:3, :3]

print("\nEnd-effector rotation matrix:")
print(np.round(R, 4))

euler = Rotation.from_matrix(R).as_euler('xyz', degrees = True)

print("\nEuler angles:")
print(euler)
