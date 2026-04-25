"""
MPPI offline optimization demo — equator proximity cost.

Optimizes a pointing schedule from x0 = north pole [0, 0, 1].
The cost rewards trajectories that move toward the equatorial plane (z = 0).

Plots:
  1. 3D sphere — pointing trajectory (should move away from pole toward equator)
  2. |z| vs timestep — should decrease along the trajectory
  3. Best rollout cost per MPPI iteration (convergence)
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import matplotlib.pyplot as plt

from mppi_st import MPPIConfig, optimize, simulate_open_loop
from mppi_st.cost import slew_cost, equator_proximity_cost, geodesic_distance_cost

target = np.random.standard_normal(3)
target /= np.linalg.norm(target)  # random target point on S²

def cost_fn(trajectories, controls):
    return slew_cost(controls) + 5.0 * geodesic_distance_cost(trajectories, target=target)

def sphere_surface(n: int = 40):
    u = np.linspace(0, 2 * np.pi, n)
    v = np.linspace(0, np.pi, n)
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones(n), np.cos(v))
    return x, y, z


def main():
    rng = np.random.default_rng(42)

    cfg = MPPIConfig(K=256, T=20, sigma=0.12, lambda_mppi=0.5)
    x0 = np.array([0.0, 0.0, 1.0])  # north pole

    print(f"Optimizing from north pole: K={cfg.K}, T={cfg.T}, sigma={cfg.sigma}")
    result = optimize(x0, cfg, cost_fn, n_iter=100, rng=rng)
    print(f"Initial cost: {result.cost_history[0]:.4f}")
    print(f"Final cost:   {result.cost_history[-1]:.4f}")

    sim = simulate_open_loop(x0, result.u_nominal)
    pointing = sim.pointing           # (T+1, 3)
    controls = sim.controls_applied   # (T, 3)

    print(f"Initial |z|: {abs(x0[2]):.4f}")
    print(f"Final   |z|: {abs(pointing[-1, 2]):.4f}")

    norms = np.linalg.norm(pointing, axis=-1)
    print(f"Pointing norms — min: {norms.min():.15f}, max: {norms.max():.15f}")
    assert np.allclose(norms, 1.0, atol=1e-12), f"Unit norm violated! Max deviation: {np.abs(norms - 1.0).max()}"
    print("All pointing directions are unit vectors. ✓")

    fig = plt.figure(figsize=(15, 4))

    # 1. 3D trajectory on sphere
    ax1 = fig.add_subplot(131, projection="3d")
    xs, ys, zs = sphere_surface()
    ax1.plot_surface(xs, ys, zs, alpha=0.08, color="steelblue")
    # Draw equator ring
    theta = np.linspace(0, 2 * np.pi, 100)
    ax1.plot(np.cos(theta), np.sin(theta), np.zeros(100),
             "--", color="gray", linewidth=1, alpha=0.5, label="equator")
    ax1.plot(pointing[:, 0], pointing[:, 1], pointing[:, 2],
             "o-", color="crimson", markersize=4, linewidth=1.5, label="trajectory")
    ax1.scatter(*x0, color="green", s=80, zorder=5, label="start")
    ax1.scatter(*pointing[-1], color="orange", s=80, zorder=5, label="end")
    ax1.set_title("Pointing trajectory on S²")
    ax1.legend(fontsize=7)

    # 2. |z| vs timestep
    ax2 = fig.add_subplot(132)
    ax2.plot(np.abs(pointing[:, 2]), "o-", color="steelblue", markersize=4)
    ax2.axhline(0, color="gray", linestyle="--", linewidth=1, label="equator (z=0)")
    ax2.set_xlabel("Timestep")
    ax2.set_ylabel("|z|  (0 = equator, 1 = pole)")
    ax2.set_title("|z| along trajectory")
    ax2.set_ylim(-0.05, 1.05)
    ax2.legend(fontsize=8)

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
