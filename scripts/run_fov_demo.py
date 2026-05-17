"""
MPPI FOV tracking demo — NRHO observer, DRO target.

Observer satellite is on an NRHO orbit; one target satellite is on a DRO orbit.
The pointing trajectory is optimized to maximize time-on-target while keeping
the target's apparent magnitude below the sensor's limiting magnitude.

Orbits are loaded from data/orbits.csv and propagated via the CR3BP Taylor
integrator. The sun moves in the synodic frame at its apparent angular speed.

Units throughout: LU (Earth-Moon distance ~384,400 km), TU (~375,190 s).
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from mppi_st import MPPIConfig, optimize, simulate_open_loop
from mppi_st.cost import slew_cost, fov_visibility_cost
from mppi_st.dynamics import (
    CR3BP_MU, CR3BP_LU, CR3BP_TU,
    build_taylor_cr3bp, gen_state_history, get_sun_trajectory,
)

# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------
AU_KM   = 149_597_870.0          # 1 AU in km
AU_LU   = AU_KM / CR3BP_LU       # 1 AU in LU  (~389 LU)

S_PER_YEAR = 365.25 * 24 * 3600  # seconds per year
TU_PER_YEAR = S_PER_YEAR / CR3BP_TU

# Sun's angular speed in the synodic frame (rad/TU).
# In the inertial frame the Sun has n_sun = 2π/year; the synodic frame
# rotates at n_EM = 1 rad/TU, so ws = n_sun - n_EM (retrograde).
WS = 2 * np.pi / TU_PER_YEAR - 1.0   # ~-0.925 rad/TU

SUN_PARAMS = {
    "ws":  WS,
    "AU":  AU_LU,
}

# Optical parameters for the DRO target satellite (1 m diameter sphere).
# Reflection coefficients from https://arxiv.org/pdf/2302.09732.pdf p.13.
D_TARGET_M  = 1.0                        # target diameter, metres
D_TARGET_LU = D_TARGET_M / (CR3BP_LU * 1e3)  # convert m → LU
OPTICAL_PARAMS = {
    "ms":    -26.74,   # apparent magnitude of the sun
    "aspec":   0.0,   # specular reflection coefficient
    "adiff":   0.2,   # diffuse reflection coefficient
    "d":     D_TARGET_LU,
}

FOV_HALF_ANGLE = np.radians(30.0)  # half-angle of sensor FOV (rad)
MAG_LIMIT      = 18.0              # limiting apparent magnitude of sensor


# ---------------------------------------------------------------------------
# Load orbit initial conditions
# ---------------------------------------------------------------------------
def load_ic(csv_path: str, name: str) -> tuple[np.ndarray, float]:
    """Return (ic, period_TU) for the named orbit from orbits.csv."""
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    row = df[df["Name"].str.strip() == name].iloc[0]
    ic = row[["x0 (LU)", "y0 (LU)", "z0 (LU)",
              "vx0 (LU/TU)", "vy0 (LU/TU)", "vz0 (LU/TU)"]].to_numpy(dtype=float)
    period = float(row["Period (TU)"])
    return ic, period


def main():
    rng = np.random.default_rng(0)

    csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "orbits.csv")
    nrho_ic, nrho_period = load_ic(csv_path, "NRHO")
    dro_ic,  dro_period  = load_ic(csv_path, "DRO")

    print(f"NRHO period: {nrho_period:.4f} TU  ({nrho_period * CR3BP_TU / 86400:.2f} days)")
    print(f"DRO  period: {dro_period:.4f}  TU  ({dro_period  * CR3BP_TU / 86400:.2f} days)")

    # Planning horizon: T steps of dt TU each, spanning ~an NRHO period
    T  = 30
    dt = nrho_period / (1 * T)
    t_horizon = dt * T
    tspan = np.linspace(0.0, t_horizon, T + 1)  # (T+1,)

    print(f"\nPlanning horizon: {t_horizon:.4f} TU  ({t_horizon * CR3BP_TU / 3600:.1f} h)")
    print(f"Timestep dt:      {dt:.4f} TU  ({dt * CR3BP_TU / 3600:.2f} h)")

    # ---------------------------------------------------------------------------
    # Propagate orbits
    # ---------------------------------------------------------------------------
    ta = build_taylor_cr3bp(CR3BP_MU, batched=True)

    _, nrho_hist = gen_state_history(ta, nrho_ic, time=t_horizon, n_points=T + 1)
    _, dro_hist  = gen_state_history(ta, dro_ic,  time=t_horizon, n_points=T + 1)

    sat_positions    = nrho_hist[0, :, :3]   # (T+1, 3)
    target_positions = dro_hist[0, :, :3][np.newaxis]  # (1, T+1, 3)

    # ---------------------------------------------------------------------------
    # Sun trajectory
    # ---------------------------------------------------------------------------
    sun_traj     = get_sun_trajectory(phase=0.0, tspan=tspan, params=SUN_PARAMS)
    sun_positions = sun_traj[:, :3]           # (T+1, 3)

    # ---------------------------------------------------------------------------
    # Cost function (closure over precomputed geometry)
    # ---------------------------------------------------------------------------
    def cost_fn(trajectories):
        return (
            0.1 * slew_cost(trajectories)
            + fov_visibility_cost(
                trajectories,
                sat_positions,
                target_positions,
                sun_positions,
                OPTICAL_PARAMS,
                FOV_HALF_ANGLE,
                MAG_LIMIT,
            )
        )

    # ---------------------------------------------------------------------------
    # Initial pointing: toward DRO target from NRHO at t=0
    # ---------------------------------------------------------------------------
    # init_dir = target_positions[0, 0] - sat_positions[0]
    # init_dir /= np.linalg.norm(init_dir)
    init_dir = np.array([0, 0, 1])  # point "up" (away from Earth-Moon plane) as a simple baseline
    x_init = np.tile(init_dir, (T + 1, 1))  # stationary nominal toward target

    # ---------------------------------------------------------------------------
    # Run MPPI
    # ---------------------------------------------------------------------------
    cfg = MPPIConfig(K=512, T=T, sigma=0.2, lambda_mppi=1.0)

    print(f"\nRunning MPPI: K={cfg.K}, T={cfg.T}, sigma={cfg.sigma}")
    result = optimize(
        x0=init_dir, cfg=cfg, cost_fn=cost_fn,
        n_iter=110, rng=rng, x_init=x_init,
    )
    print(f"Initial cost: {result.cost_history[0]:.2f}")
    print(f"Final cost:   {result.cost_history[-1]:.2f}")

    sim      = simulate_open_loop(result.x_nominal)
    pointing = sim.pointing   # (T+1, 3)

    # Compute per-timestep visibility and apparent magnitude of the nominal trajectory
    rOT = target_positions[0] - sat_positions                   # (T+1, 3) sat→target
    rST = target_positions[0] - sun_positions                   # (T+1, 3) sun→target
    zeta = np.linalg.norm(rOT, axis=-1)                         # (T+1,)
    target_dirs = rOT / zeta[:, np.newaxis]                     # (T+1, 3) unit vectors

    psi = np.arctan2(
        np.linalg.norm(np.cross(rOT, rST), axis=-1),
        np.sum(rOT * rST, axis=-1),
    )
    pdiff = (2 / (3 * np.pi)) * (np.sin(psi) + (np.pi - psi) * np.cos(psi))
    d_opt = OPTICAL_PARAMS["d"]
    apparent_mag = (
        OPTICAL_PARAMS["ms"]
        - 2.5 * np.log10(
            (d_opt**2 / zeta**2)
            * (OPTICAL_PARAMS["aspec"] / 4 + OPTICAL_PARAMS["adiff"] * pdiff)
        )
    )                                                            # (T+1,)

    in_fov = np.sum(pointing * target_dirs, axis=-1) > np.cos(FOV_HALF_ANGLE)  # (T+1,)
    print(f"\nTimesteps with target in FOV: {in_fov.sum()} / {T+1}")
    print(f"Apparent magnitude range: {apparent_mag.min():.2f} to {apparent_mag.max():.2f}")

    # ---------------------------------------------------------------------------
    # Plot
    # ---------------------------------------------------------------------------
    fig = plt.figure(figsize=(16, 4))

    # 1. 3D orbits and pointing
    ax1 = fig.add_subplot(141, projection="3d")
    ax1.plot(*nrho_hist[0, :, :3].T, color="steelblue", lw=1.5, label="NRHO (obs)")
    ax1.plot(*dro_hist[0,  :, :3].T, color="darkorange", lw=1.5, label="DRO (target)")
    ax1.scatter(*sat_positions[0],    color="steelblue", s=40, zorder=5)
    ax1.scatter(*target_positions[0, 0], color="darkorange", s=40, zorder=5)
    ax1.set_title("Orbits (CR3BP)")
    ax1.set_xlabel("x (LU)"); ax1.set_ylabel("y (LU)"); ax1.set_zlabel("z (LU)")
    ax1.set_box_aspect([1, 1, 1])
    ax1.legend(fontsize=7)

    # 2. Pointing trajectory on the unit sphere
    u = np.linspace(0, 2 * np.pi, 40)
    v = np.linspace(0, np.pi, 40)
    sx = np.outer(np.cos(u), np.sin(v))
    sy = np.outer(np.sin(u), np.sin(v))
    sz = np.outer(np.ones(40), np.cos(v))

    ax2 = fig.add_subplot(142, projection="3d")
    ax2.plot_surface(sx, sy, sz, alpha=0.06, color="steelblue")
    ax2.plot(*pointing.T, "o-", color="crimson", markersize=3, lw=1.5, label="pointing")
    ax2.scatter(*pointing[0],  color="green",  s=40, zorder=5, label="start")
    ax2.scatter(*pointing[-1], color="orange", s=40, zorder=5, label="end")
    # Mark target directions on the sphere
    ax2.scatter(*target_dirs.T, marker="x", color="darkorange", s=20, zorder=5, label="target dir")
    ax2.set_box_aspect([1, 1, 1])
    ax2.set_title("Pointing on S²")
    ax2.legend(fontsize=7)

    # 3. FOV containment and apparent magnitude over time
    ax3 = fig.add_subplot(143)
    ax3.step(tspan, in_fov.astype(float), where="mid", color="crimson", lw=2, label="In FOV")
    ax3.axhline(0.5, color="crimson", lw=0.5, linestyle=":")
    ax3.set_xlabel("Time (TU)")
    ax3.set_ylabel("In FOV", color="crimson")
    ax3.set_yticks([0, 1]); ax3.set_yticklabels(["No", "Yes"])
    ax3.set_ylim(-0.1, 1.4)
    ax3.tick_params(axis="y", labelcolor="crimson")

    ax3b = ax3.twinx()
    ax3b.plot(tspan, apparent_mag, color="steelblue", lw=1.5, label="Apparent mag")
    ax3b.axhline(MAG_LIMIT, color="steelblue", lw=1, linestyle="--", label=f"Limit ({MAG_LIMIT})")
    ax3b.set_ylabel("Apparent magnitude", color="steelblue")
    ax3b.tick_params(axis="y", labelcolor="steelblue")
    ax3b.invert_yaxis()   # lower mag = brighter, plot brighter at top

    ax3.set_title(f"Visibility ({in_fov.sum()}/{T+1} steps in FOV)")

    # 4. Cost convergence
    ax4 = fig.add_subplot(144)
    ax4.plot(result.cost_history, color="darkorange")
    ax4.set_xlabel("MPPI iteration")
    ax4.set_ylabel("Best rollout cost")
    ax4.set_title("Convergence")

    plt.tight_layout()
    plt.savefig("fov_demo.png", dpi=150)
    print("\nSaved fov_demo.png")
    plt.show()


if __name__ == "__main__":
    main()
