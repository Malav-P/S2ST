"""
Offline MPPI optimization and open-loop trajectory simulation.

In trajectory-space MPPI, the optimization variable is the full pointing
trajectory X = [x0, x1, ..., xT]. The optimized nominal trajectory is
the output — it is the execution plan itself.
"""

from dataclasses import dataclass

import numpy as np

from .config import MPPIConfig
from .controller import mppi_step, CostFn


@dataclass
class OptimizationResult:
    x_nominal: np.ndarray        # (T+1, 3) optimized nominal trajectory
    cost_history: np.ndarray     # (n_iter,) best rollout cost per iteration
    best_trajectory: np.ndarray  # (T+1, 3) — alias for x_nominal


@dataclass
class SimResult:
    pointing: np.ndarray  # (T+1, 3) pointing states


def optimize(
    x0: np.ndarray,
    cfg: MPPIConfig,
    cost_fn: CostFn,
    n_iter: int,
    rng: np.random.Generator,
    x_init: np.ndarray | None = None,
) -> OptimizationResult:
    """Run MPPI offline to find the optimal nominal pointing trajectory.

    Iterates MPPI n_iter times, updating the full trajectory each step.

    x0:     (3,) initial pointing direction; determines x_init[0]
    cfg:    MPPIConfig
    cost_fn: cost_fn(trajectories: (K, T+1, 3)) -> (K,) costs
    n_iter: number of MPPI iterations
    rng:    numpy random Generator
    x_init: (T+1, 3) initial nominal trajectory; defaults to stationary
            (all waypoints equal to x0)

    Returns: OptimizationResult
    """
    if x_init is None:
        x_nominal = np.tile(x0, (cfg.T + 1, 1))
    else:
        x_nominal = x_init.copy()

    cost_history = np.empty(n_iter)

    for i in range(n_iter):
        x_nominal, _, info = mppi_step(x_nominal, cfg, rng, cost_fn)
        cost_history[i] = info["costs"].min()

    return OptimizationResult(
        x_nominal=x_nominal,
        cost_history=cost_history,
        best_trajectory=x_nominal,
    )


def simulate_open_loop(x_nominal: np.ndarray) -> SimResult:
    """Return the pointing trajectory implied by the nominal waypoint sequence.

    In trajectory-space MPPI, the nominal trajectory IS the execution plan.
    This function exists for API consistency.

    x_nominal: (T+1, 3)
    Returns: SimResult
    """
    return SimResult(pointing=x_nominal.copy())
