"""
Offline MPPI optimization and open-loop trajectory simulation.

The optimization runs entirely on the ground:
  - MPPI iterates from a fixed initial state x0 to refine the nominal
    control sequence u_nominal until convergence.
  - The converged sequence is the output (to be uplinked to the satellite).

Open-loop execution then simulates what the satellite will actually do
when it applies that sequence.
"""

from dataclasses import dataclass

import numpy as np

from .config import MPPIConfig
from .controller import mppi_step, CostFn
from .rollout import rollout_trajectories  # single-trajectory open-loop rollout


@dataclass
class OptimizationResult:
    u_nominal: np.ndarray        # (T, 3) optimized control sequence
    cost_history: np.ndarray     # (n_iter,) best rollout cost per iteration
    best_trajectory: np.ndarray  # (T+1, 3) trajectory under u_nominal from x0


@dataclass
class SimResult:
    pointing: np.ndarray         # (T+1, 3) pointing states (includes x0)
    controls_applied: np.ndarray # (T, 3) control sequence applied


def optimize(
    x0: np.ndarray,
    cfg: MPPIConfig,
    cost_fn: CostFn,
    n_iter: int,
    rng: np.random.Generator,
    u_init: np.ndarray | None = None,
) -> OptimizationResult:
    """Run MPPI offline to find the optimal open-loop control sequence.

    Iterates MPPI n_iter times from the fixed initial state x0.
    Each iteration samples K rollouts, evaluates costs, and updates
    u_nominal. The final u_nominal is the sequence to uplink.

    x0:       (3,) initial pointing direction (unit vector)
    cfg:      MPPIConfig
    cost_fn:  cost_fn(trajectories, controls) -> (K,) costs
    n_iter:   number of MPPI iterations
    rng:      numpy random Generator
    u_init:   (T, 3) initial nominal sequence; defaults to zeros (no motion)

    Returns: OptimizationResult
    """
    u_nominal = np.zeros((cfg.T, 3)) if u_init is None else u_init.copy()
    cost_history = np.empty(n_iter)

    for i in range(n_iter):
        u_nominal, _, info = mppi_step(x0, u_nominal, cfg, rng, cost_fn)
        cost_history[i] = info["costs"].min()

    return OptimizationResult(
        u_nominal=u_nominal,
        cost_history=cost_history,
        best_trajectory=rollout_trajectories(x0, u_nominal),
    )


def simulate_open_loop(x0: np.ndarray, u_nominal: np.ndarray) -> SimResult:
    """Execute the optimized control sequence open-loop from x0.

    This mirrors what the satellite will do after receiving the uplinked
    control sequence.

    x0:        (3,) initial pointing direction
    u_nominal: (T, 3) control sequence

    Returns: SimResult with full pointing trajectory and applied controls.
    """
    T = u_nominal.shape[0]
    pointing = np.empty((T + 1, 3))
    pointing[0] = x0
    x = x0.copy()
    traj = rollout_trajectories(x0, u_nominal)
    return SimResult(pointing=traj, controls_applied=u_nominal.copy())
