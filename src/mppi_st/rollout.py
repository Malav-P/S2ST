"""
Trajectory perturbation engine for trajectory-space MPPI on S².

Instead of propagating dynamics from a control sequence, we optimize a
pointing trajectory X = [x0, x1, ..., xT] directly. Each point is perturbed
independently via exp_map with tangent-space noise sampled at the nominal point.
"""

import numpy as np

from .config import MPPIConfig
from .geometry import exp_map, project_to_tangent


def perturb_trajectory(
    x_nominal: np.ndarray,
    cfg: MPPIConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample K perturbed trajectories from the nominal waypoint sequence.

    For each t in 0..T, independently samples tangent-space noise at
    x_nominal[t] and maps it to S² via exp_map. All T+1 points (including
    x0) are perturbed — the full trajectory is the optimization variable.

    Noise is projected onto the tangent space of the nominal point (not the
    perturbed point), enabling full vectorization over K at each timestep.

    x_nominal: (T+1, 3) nominal waypoint sequence (unit vectors)
    cfg:       MPPIConfig
    rng:       numpy random Generator

    Returns:
        trajectories: (K, T+1, 3) — perturbed waypoints, all unit vectors
        epsilon:      (K, T+1, 3) — tangent-space noise; epsilon[:, t, :] ⊥ x_nominal[t]
    """
    K, T = cfg.K, cfg.T
    epsilon = np.empty((K, T + 1, 3))
    trajectories = np.empty((K, T + 1, 3))

    for t in range(T + 1):
        xt = x_nominal[t]                           # (3,) nominal point
        w = rng.normal(0.0, cfg.sigma, (K, 3))
        eps_t = project_to_tangent(xt, w)           # (K, 3), each ⊥ xt
        epsilon[:, t, :] = eps_t
        trajectories[:, t, :] = exp_map(xt, eps_t) # (K, 3), xt broadcasts over K
    return trajectories, epsilon
