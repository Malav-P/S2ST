"""
Test script: propagate the SO(3) sphere dynamics and visualize trajectories.

Dynamics (from docs/iLQR.md):
    x_{k+1} = exp(dt * [u_k]_x) @ x_k

where [u]_x is the 3x3 skew-symmetric matrix for u and the matrix exponential
reduces to the Rodrigues rotation formula.

Three scenarios are shown:
  1. Constant angular velocity (circular arc)
  2. Sinusoidal angular velocity (figure-8-like path)
  3. Decaying spiral toward a target
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# SO(3) dynamics primitives
# ---------------------------------------------------------------------------

def skew(v: np.ndarray) -> np.ndarray:
    """3-vector -> 3x3 skew-symmetric matrix."""
    return np.array([
        [ 0,    -v[2],  v[1]],
        [ v[2],  0,    -v[0]],
        [-v[1],  v[0],  0   ],
    ])


def rodrigues(omega: np.ndarray) -> np.ndarray:
    """Rotation matrix via Rodrigues: exp([omega]_x).

    omega: (3,) rotation vector; angle = ||omega||, axis = omega/||omega||
    Returns: (3, 3) rotation matrix
    """
    theta = np.linalg.norm(omega)
    if theta < 1e-12:
        return np.eye(3)
    K = skew(omega / theta)
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)


def step(x: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
    """Single dynamics step: x_{k+1} = exp(dt * [u]_x) @ x_k."""
    R = rodrigues(dt * u)
    return R @ x


def rollout(x0: np.ndarray, controls: np.ndarray, dt: float) -> np.ndarray:
    """Propagate dynamics from x0 under a sequence of controls.

    x0:       (3,) initial unit vector
    controls: (T, 3) angular velocity sequence
    dt:       timestep size

    Returns: (T+1, 3) trajectory of unit vectors
    """
    T = len(controls)
    traj = np.empty((T + 1, 3))
    traj[0] = x0
    for k, u in enumerate(controls):
        traj[k + 1] = step(traj[k], u, dt)
    return traj


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------

dt = 0.1
T  = 60

x0 = np.array([0.0, 0.0, 1.0])   # north pole

# 1. Constant angular velocity — circular arc at fixed tilt
u_const = np.tile([0.8, 0.6, 0.0], (T, 1))
traj1 = rollout(x0, u_const, dt)

# 2. Sinusoidal control — oscillating yaw+pitch produces a figure-8-like path
t = np.arange(T)
u_sin = np.column_stack([
    0.5 * np.sin(2 * np.pi * t / T),
    0.5 * np.cos(2 * np.pi * t / T),
    np.zeros(T),
])
traj2 = rollout(x0, u_sin, dt)

# 3. Spiral toward a target: proportional controller drives x toward x_goal
x_goal = np.array([1.0, 0.0, 0.0])   # equatorial target
traj3 = np.empty((T + 1, 3))
traj3[0] = x0
x = x0.copy()
gain = 2.0
for k in range(T):
    # u = gain * (x × x_goal): rotates around the axis perpendicular to the
    # geodesic plane, which moves x toward x_goal along the great circle.
    u = gain * np.cross(x, x_goal)
    x = step(x, u, dt)
    traj3[k + 1] = x


# ---------------------------------------------------------------------------
# Verify unit norm
# ---------------------------------------------------------------------------

for name, traj in [("Constant", traj1), ("Sinusoidal", traj2), ("Spiral", traj3)]:
    norms = np.linalg.norm(traj, axis=-1)
    max_err = np.max(np.abs(norms - 1.0))
    print(f"{name:12s}  max |norm - 1| = {max_err:.2e}")


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def sphere_mesh(n: int = 40):
    u = np.linspace(0, 2 * np.pi, n)
    v = np.linspace(0, np.pi, n)
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones(n), np.cos(v))
    return x, y, z


def plot_trajectory(ax, traj, label, color):
    ax.plot(traj[:, 0], traj[:, 1], traj[:, 2],
            "o-", color=color, markersize=3, linewidth=1.5, label=label)
    ax.scatter(*traj[0],  color="green",  s=60, zorder=5)
    ax.scatter(*traj[-1], color="black",  s=60, zorder=5, marker="*")


fig = plt.figure(figsize=(15, 5))
titles  = ["Constant angular velocity", "Sinusoidal control", "Spiral to target"]
trajs   = [traj1, traj2, traj3]
colors  = ["crimson", "steelblue", "darkorange"]
xs, ys, zs = sphere_mesh()

for i, (title, traj, color) in enumerate(zip(titles, trajs, colors)):
    ax = fig.add_subplot(1, 3, i + 1, projection="3d")
    ax.plot_surface(xs, ys, zs, alpha=0.07, color="lightblue", linewidth=0)

    # reference circles
    phi = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(phi), np.sin(phi), np.zeros(200),
            "--", color="gray", linewidth=0.8, alpha=0.4)
    ax.plot(np.cos(phi), np.zeros(200), np.sin(phi),
            "--", color="gray", linewidth=0.8, alpha=0.4)

    if i == 2:
        ax.scatter(*x_goal, color="limegreen", s=80, zorder=6, marker="^", label="target")

    plot_trajectory(ax, traj, label="trajectory", color=color)

    ax.set_title(title, fontsize=10)
    ax.set_box_aspect([1, 1, 1])
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, fontsize=7, loc="upper left")

fig.suptitle(
    r"$x_{k+1} = \exp(\Delta t\,[u_k]_\times)\,x_k$ on $\mathbb{S}^2$   "
    r"  $\bullet$ = start,  $\star$ = end",
    fontsize=11,
)
plt.tight_layout()
out = "sphere_dynamics.png"
plt.savefig(out, dpi=150)
print(f"Saved {out}")
plt.show()
