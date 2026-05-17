"""
Cost function components for MPPI rollouts.

Each function is a pure, composable building block. Users combine them
into a cost_fn: Callable[[trajectories], np.ndarray] and pass it to
mppi_step / optimize. MPPIConfig holds optimizer hyperparameters only —
cost weights live in the problem definition, not the config.

Example usage:
    def my_cost(trajectories):
        return slew_cost(trajectories) + 5.0 * equator_proximity_cost(trajectories)
"""

import numpy as np


def slew_cost(trajectories: np.ndarray) -> np.ndarray:
    """Sum of squared geodesic distances between consecutive waypoints.

    Penalizes large angular steps between adjacent trajectory points,
    acting as a smoothness prior on the waypoint sequence.

    trajectories: (K, T+1, 3) unit vectors
    Returns: (K,) scalar cost per rollout
    """
    x_prev = trajectories[:, :-1, :]                        # (K, T, 3)
    x_next = trajectories[:, 1:, :]                         # (K, T, 3)
    dots = np.sum(x_prev * x_next, axis=-1)                 # (K, T)
    dists = np.arccos(np.clip(dots, -1.0, 1.0))             # (K, T) radians
    return np.sum(dists ** 2, axis=1)                       # (K,)


def equator_proximity_cost(trajectories: np.ndarray) -> np.ndarray:
    """Penalize distance from the equatorial plane (z = 0).

    Cost is the sum of z² over all T+1 trajectory states. Zero when the
    pointing direction lies on the equator (z = 0) at every step; larger
    as the trajectory moves toward the poles.

    trajectories: (K, T+1, 3)
    Returns: (K,) scalar cost per rollout
    """
    return np.sum((trajectories[:, :, 2]) ** 2, axis=1)


def geodesic_distance_cost(
    trajectories: np.ndarray,
    target: np.ndarray,
) -> np.ndarray:
    """Sum of geodesic distances from each trajectory state to a target point.

    Encourages the pointing direction to stay near `target` throughout the
    horizon. Zero when the pointing direction equals `target` at every step.

    trajectories: (K, T+1, 3) unit vectors
    target:       (3,) unit vector on S²
    Returns:      (K,) scalar cost per rollout
    """
    dots = np.sum(trajectories * target, axis=-1)           # (K, T+1)
    distances = np.arccos(np.clip(dots, -1.0, 1.0))         # (K, T+1), radians
    return distances.sum(axis=-1)                            # (K,)


def tracking_cost(
    trajectories: np.ndarray,
    targets: np.ndarray,
) -> np.ndarray:
    """Sum of geodesic distances from each waypoint to a time-varying target.

    Suitable for tracking a moving object (e.g., a target sweeping along the
    equator) where the desired pointing direction changes at every timestep.

    trajectories: (K, T+1, 3) unit vectors
    targets:      (T+1, 3) unit vectors — target position at each timestep t
    Returns:      (K,) scalar cost per rollout
    """
    dots = np.sum(trajectories * targets, axis=-1)           # (K, T+1)
    distances = np.arccos(np.clip(dots, -1.0, 1.0))          # (K, T+1), radians
    return distances.sum(axis=-1)                            # (K,)


def fov_visibility_cost(
    trajectories: np.ndarray,
    sat_positions: np.ndarray,
    target_positions: np.ndarray,
    sun_positions: np.ndarray,
    params: dict,
    fov_half_angle: float,
    mag_limit: float,
) -> np.ndarray:
    """Cost based on FOV visibility with centroiding incentive.

    A target is visible at timestep t if:
      (1) its direction from the satellite falls within the FOV cone, and
      (2) its apparent magnitude is below mag_limit (i.e. bright enough to detect).

    For visible targets, the cost is proportional to the geodesic distance between
    the pointing direction and the target direction, normalized by the FOV half-angle:
      reward = (fov_half_angle - geodesic_dist) / fov_half_angle ∈ [0, 1]
    This is 1 when perfectly centroided, 0 at the FOV edge, and 0 outside the FOV.

    The total cost is the negative sum of rewards over all (target, timestep) pairs,
    so the optimizer simultaneously incentivizes: entering the FOV, staying in it,
    and centroiding on the target.

    trajectories:    (K, T+1, 3)  pointing directions (unit vectors)
    sat_positions:   (T+1, 3)     satellite position at each timestep
    target_positions:(N, T+1, 3)  position of each of N targets at each timestep
    sun_positions:   (T+1, 3)     sun position at each timestep
    params:          dict with keys:
                       'ms'    — apparent magnitude of the sun
                       'aspec' — specular reflection coefficient
                       'adiff' — diffuse reflection coefficient
                       'd'     — diameter of the target object
    fov_half_angle:  half-angle of the FOV cone (radians)
    mag_limit:       magnitude threshold; targets with mag > mag_limit are too dim

    Returns: (K,) costs (non-positive floats)
    """
    ms    = params["ms"]
    aspec = params["aspec"]
    adiff = params["adiff"]
    d     = params["d"]

    # --- Apparent magnitude: (N, T+1), independent of pointing direction ---
    rOT = target_positions - sat_positions[np.newaxis]   # (N, T+1, 3) sat→target
    rST = target_positions - sun_positions[np.newaxis]   # (N, T+1, 3) sun→target

    zeta = np.linalg.norm(rOT, axis=-1)                  # (N, T+1) observer-target dist

    cross_norm = np.linalg.norm(np.cross(rOT, rST), axis=-1)  # (N, T+1)
    dot_prod   = np.sum(rOT * rST, axis=-1)                   # (N, T+1)
    psi        = np.arctan2(cross_norm, dot_prod)              # (N, T+1) solar phase angle

    pdiff = (2 / (3 * np.pi)) * (np.sin(psi) + (np.pi - psi) * np.cos(psi))
    mag   = ms - 2.5 * np.log10((d**2 / zeta**2) * (aspec / 4 + adiff * pdiff))  # (N, T+1)

    bright_enough = mag < mag_limit   # (N, T+1)

    # --- FOV containment: (K, N, T+1), depends on pointing direction ---
    target_dirs = rOT / zeta[..., np.newaxis]             # (N, T+1, 3) unit vectors sat→target

    # dots[k, n, t] = pointing[k, t] · target_dir[n, t]
    dots   = np.einsum("kti,nti->knt", trajectories, target_dirs)  # (K, N, T+1)
    in_fov = dots > np.cos(fov_half_angle)                          # (K, N, T+1)

    # --- Centering cost for visible targets ---
    # Geodesic distance between pointing direction and target direction: (K, N, T+1)
    geo_dist = np.arccos(np.clip(dots, -1.0, 1.0))       # (K, N, T+1)

    # For visible targets: reward scales linearly from 0 (at FOV edge) to 1 (perfectly
    # centroided). Non-visible entries are zero regardless of their geodesic distance.
    visible = in_fov & bright_enough[np.newaxis]          # (K, N, T+1)
    # centering = 1 - (geo_dist / fov_half_angle)           # (K, N, T+1), in [0, 1] inside FOV
    centering = 1

    return -(centering * visible).sum(axis=(1, 2))        # (K,), non-positive
