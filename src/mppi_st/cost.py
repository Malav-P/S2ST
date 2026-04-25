"""
Cost function components for MPPI rollouts.

Each function is a pure, composable building block. Users combine them
into a cost_fn: Callable[[trajectories, controls], np.ndarray] and pass
it to mppi_step / optimize. MPPIConfig holds optimizer hyperparameters
only — cost weights live in the problem definition, not the config.

Example usage:
    def my_cost(trajectories, controls):
        return slew_cost(controls) + 5.0 * equator_proximity_cost(trajectories)
"""

import numpy as np


def slew_cost(controls: np.ndarray) -> np.ndarray:
    """Sum of squared control norms over the planning horizon.

    controls: (K, T, 3)
    Returns: (K,) scalar cost per rollout
    """
    return np.sum(controls ** 2, axis=(1, 2))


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


def coverage_reward(K: int) -> np.ndarray:
    """Stub: returns zero reward for all rollouts.

    Will be replaced by a real visibility-based count once orbit and
    FOV modules are added.

    Returns: (K,) zeros
    """
    return np.zeros(K)
