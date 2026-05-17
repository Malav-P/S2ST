"""
MPPI offline optimization demo — equatorial target tracking.

Optimizes a pointing schedule from x0 = north pole [0, 0, 1].
The target is a point moving along the equator at constant angular speed,
completing one full revolution over the planning horizon.

Plots:
  1. 3D sphere — pointing trajectory vs. target track (should follow the equator)
  2. Tracking error vs. timestep — geodesic distance to target at each step
  3. Best rollout cost per MPPI iteration (convergence)
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import matplotlib.pyplot as plt

from mppi_st import MPPIConfig, optimize, simulate_open_loop
from mppi_st.cost import slew_cost, tracking_cost


def make_target_trajectory(T: int, revolutions: float = 1.0) -> np.ndarray:
    """Generate a target sequence moving along a path

    T:           planning horizon (number of steps)
    revolutions: number of full circles completed over the horizon

    Returns: (T+1, 3) trajectory of target
    """
    t = np.arange(T + 1)
    omega = 2 * np.pi * revolutions / T
    return np.column_stack([np.cos(omega * t), np.sin(omega * t), np.sin(2*omega * t)])


def sphere_surface(n: int = 40):
    u = np.linspace(0, 2 * np.pi, n)
    v = np.linspace(0, np.pi, n)
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones(n), np.cos(v))
    return x, y, z


def main():
    rng = np.random.default_rng(42)

    cfg = MPPIConfig(K=16, T=20, sigma=0.05, lambda_mppi=0.3)
    x0 = np.array([1, 0, 0.0])  # equatorial start

    targets = make_target_trajectory(cfg.T, revolutions=1.0)  # (T+1, 3)

    def cost_fn(trajectories):
        return tracking_cost(trajectories, targets/np.linalg.norm(targets, axis=-1, keepdims=True)) +  0.01*slew_cost(trajectories)

    print(f"Tracking equatorial target: K={cfg.K}, T={cfg.T}, sigma={cfg.sigma}")
    result = optimize(x0, cfg, cost_fn, n_iter=500, rng=rng)
    print(f"Initial cost: {result.cost_history[0]:.4f}")
    print(f"Final cost:   {result.cost_history[-1]:.4f}")

    sim = simulate_open_loop(result.x_nominal)
    pointing = sim.pointing  # (T+1, 3)

    # Tracking error: geodesic distance to target at each timestep
    dots = np.sum(pointing * targets, axis=-1)
    tracking_error = np.arccos(np.clip(dots, -1.0, 1.0))  # radians

    print(f"Mean tracking error: {np.degrees(tracking_error.mean()):.2f} deg")
    print(f"Max  tracking error: {np.degrees(tracking_error.max()):.2f} deg")

    norms = np.linalg.norm(pointing, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-12), "Unit norm violated!"

    fig = plt.figure(figsize=(15, 4))

    # 1. 3D trajectory on sphere
    ax1 = fig.add_subplot(131, projection="3d")
    xs, ys, zs = sphere_surface()
    ax1.plot_surface(xs, ys, zs, alpha=0.06, color="steelblue")
    theta = np.linspace(0, 2 * np.pi, 200)
    ax1.plot(np.cos(theta), np.sin(theta), np.zeros(200),
             "--", color="gray", linewidth=1, alpha=0.4, label="equator")
    ax1.plot(targets[:, 0], targets[:, 1], targets[:, 2],
             "s--", color="limegreen", markersize=4, linewidth=1, label="target")
    ax1.plot(pointing[:, 0], pointing[:, 1], pointing[:, 2],
             "o-", color="crimson", markersize=4, linewidth=1.5, label="pointing")
    ax1.scatter(*x0, color="green", s=80, zorder=5, label="start")
    ax1.set_box_aspect([1, 1, 1])
    ax1.set_title("Pointing vs. equatorial target")
    ax1.legend(fontsize=7)

    # 2. Tracking error vs timestep
    ax2 = fig.add_subplot(132)
    ax2.plot(np.degrees(tracking_error), "o-", color="crimson", markersize=4)
    ax2.set_xlabel("Timestep")
    ax2.set_ylabel("Tracking error (deg)")
    ax2.set_title("Geodesic distance to target")
    ax2.axhline(0, color="gray", linestyle="--", linewidth=1)

    # 3. Convergence
    ax3 = fig.add_subplot(133)
    ax3.plot(result.cost_history, color="darkorange")
    ax3.set_xlabel("MPPI iteration")
    ax3.set_ylabel("Best rollout cost")
    ax3.set_title("Convergence")

    plt.tight_layout()
    plt.savefig("mppi_demo.png", dpi=150)
    print("Saved mppi_demo.png")
    plt.show()


if __name__ == "__main__":
    main()
