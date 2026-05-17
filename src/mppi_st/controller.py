"""
MPPI controller: weight computation, trajectory update, and full step.
"""

from collections.abc import Callable

import numpy as np

from .config import MPPIConfig
from .geometry import normalize
from .rollout import perturb_trajectory

CostFn = Callable[[np.ndarray], np.ndarray]
"""cost_fn(trajectories: (K, T+1, 3)) -> (K,) costs"""


def mppi_weights(costs: np.ndarray, lambda_mppi: float) -> np.ndarray:
    """Compute normalized MPPI importance weights from rollout costs.

    Numerically stable: costs are shifted by their minimum before exponentiation,
    preventing overflow when costs are large. This does not change the weights
    (the shift cancels in the normalization) but is mandatory in practice.

    costs:       (K,) scalar cost per rollout
    lambda_mppi: temperature (lower = more weight on best rollout)

    Returns: (K,) non-negative weights summing to 1.
    """
    shifted = costs - costs.min()
    log_w = -shifted / lambda_mppi
    w = np.exp(log_w)
    return w / w.sum()


def mppi_update(
    x_nominal: np.ndarray,
    epsilon: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Update the nominal trajectory via weighted noise blending.

    Applies the OG MPPI additive update in trajectory space: adds the
    weighted noise to each waypoint, then normalizes back onto S².

    x_nominal: (T+1, 3) current nominal trajectory
    epsilon:   (K, T+1, 3) tangent-space noise samples
    weights:   (K,) MPPI weights

    Returns: (T+1, 3) updated nominal trajectory (unit vectors)
    """
    weighted_eps = (weights[:, np.newaxis, np.newaxis] * epsilon).sum(axis=0)  # (T+1, 3)
    return normalize(x_nominal + weighted_eps)


def mppi_step(
    x_nominal: np.ndarray,
    cfg: MPPIConfig,
    rng: np.random.Generator,
    cost_fn: CostFn,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Execute one full MPPI iteration in trajectory space.

    Perturbs all T+1 waypoints independently, evaluates costs on the
    perturbed trajectories, then updates the nominal via weighted blending.

    x_nominal: (T+1, 3) current nominal pointing trajectory
    cfg:       MPPIConfig
    rng:       numpy random Generator
    cost_fn:   cost_fn(trajectories: (K, T+1, 3)) -> (K,) costs

    Returns:
        x_updated:    (T+1, 3) updated nominal trajectory
        trajectories: (K, T+1, 3) all K rollout trajectories
        info:         dict with keys 'costs', 'weights', 'epsilon'
    """
    trajectories, epsilon = perturb_trajectory(x_nominal, cfg, rng)
    costs = cost_fn(trajectories)
    weights = mppi_weights(costs, cfg.lambda_mppi)
    x_updated = mppi_update(x_nominal, epsilon, weights)

    info = {"costs": costs, "weights": weights, "epsilon": epsilon}
    return x_updated, trajectories, info
