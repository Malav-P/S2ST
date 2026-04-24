"""
MPPI controller: weight computation, control update, and full step.
"""

from collections.abc import Callable

import numpy as np

from .config import MPPIConfig
from .rollout import rollout_and_sample

CostFn = Callable[[np.ndarray, np.ndarray], np.ndarray]
"""cost_fn(trajectories: (K,T+1,3), controls: (K,T,3)) -> (K,) costs"""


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
    u_nominal: np.ndarray,
    epsilon: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Update the nominal control sequence via weighted noise blending.

    u_nominal: (T, 3) current nominal controls
    epsilon:   (K, T, 3) noise samples used in rollouts
    weights:   (K,) MPPI weights

    Returns: (T, 3) updated nominal controls
    """
    weighted_eps = (weights[:, np.newaxis, np.newaxis] * epsilon).sum(axis=0)
    return u_nominal + weighted_eps


def mppi_step(
    x0: np.ndarray,
    u_nominal: np.ndarray,
    cfg: MPPIConfig,
    rng: np.random.Generator,
    cost_fn: CostFn,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Execute one full MPPI iteration.

    Noise sampling and rollout are interleaved (see rollout_and_sample):
    at each step t, noise is projected against the actual perturbed state,
    so it lies in the correct tangent space by construction.

    x0:        (3,) current pointing direction
    u_nominal: (T, 3) current nominal control sequence
    cfg:       MPPIConfig
    rng:       numpy random Generator
    cost_fn:   cost_fn(trajectories, applied_controls) -> (K,) costs

    Returns:
        u_updated:    (T, 3) updated nominal control sequence
        trajectories: (K, T+1, 3) all K rollout trajectories
        info:         dict with keys 'costs', 'weights', 'epsilon'
    """
    # Sample noise and roll out — interleaved so noise is always tangent
    trajectories, epsilon, applied_controls = rollout_and_sample(
        x0, u_nominal, cfg, rng
    )

    costs = cost_fn(trajectories, applied_controls)
    weights = mppi_weights(costs, cfg.lambda_mppi)
    u_updated = mppi_update(u_nominal, epsilon, weights)

    info = {"costs": costs, "weights": weights, "epsilon": epsilon}
    return u_updated, trajectories, info
