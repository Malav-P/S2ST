"""
Batched trajectory rollout engine.

All K rollouts are propagated simultaneously using vectorized NumPy ops.
The inner loop is over T (horizon length), not K, so each iteration is
a vectorized op on (K, 3) arrays — fast even for K=1000.
"""

import numpy as np

from .config import MPPIConfig  # used by rollout_and_sample
from .geometry import exp_map, project_to_tangent


def rollout_and_sample(
    x0: np.ndarray,
    u_nominal: np.ndarray,
    cfg: MPPIConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample K noise sequences and roll out all trajectories simultaneously.

    Noise sampling and rollout are interleaved: at each step t, Gaussian
    noise is projected against the *actual perturbed state* x_t^(k) for
    each rollout k — not the nominal state. This guarantees the noise lies
    in the correct tangent space T_{x_t^(k)}S² by construction, avoiding
    the cross-iteration tangent-space accumulation problem.

    x0:        (3,) initial pointing direction
    u_nominal: (T, 3) current nominal control sequence
    cfg:       MPPIConfig
    rng:       numpy random Generator

    Returns:
        trajectories:     (K, T+1, 3) pointing states for all K rollouts
        epsilon:          (K, T, 3)   noise applied at each step
        applied_controls: (K, T+1, 3) actual controls applied
                          = project_to_tangent(x_t, u_nominal[t]) + epsilon_t
    """
    K, T = cfg.K, cfg.T
    trajectories = np.empty((K, T + 1, 3))
    epsilon = np.empty((K, T, 3))
    applied_controls = np.empty((K, T, 3))

    x = np.broadcast_to(x0, (K, 3)).copy()
    trajectories[:, 0, :] = x0

    for t in range(T):
        # Project nominal control onto tangent space of each current state
        u_nom_t = project_to_tangent(x, u_nominal[t])   # (K, 3), each ⊥ x[k]

        # Sample noise directly in the tangent space of each current state
        w = rng.normal(0.0, cfg.sigma, (K, 3))
        eps_t = project_to_tangent(x, w)                 # (K, 3), each ⊥ x[k]
        epsilon[:, t, :] = eps_t

        # Both terms are ⊥ x[k], so their sum is too
        u_t = u_nom_t + eps_t
        applied_controls[:, t, :] = u_t

        x = exp_map(x, u_t)
        trajectories[:, t + 1, :] = x

    return trajectories, epsilon, applied_controls


def rollout_trajectories(
    x0: np.ndarray,
    u_nominal: np.ndarray,
) -> np.ndarray:
    """Propagate a single nominal control sequence forward (no noise).

    Used for open-loop trajectory inspection (e.g. best_trajectory in
    OptimizationResult). Projects each control to the tangent space of
    the current state before applying.

    x0:        (3,) initial pointing direction
    u_nominal: (T, 3) control sequence

    Returns: (T+1, 3) pointing states
    """
    T = u_nominal.shape[0]
    trajectory = np.empty((T + 1, 3))
    trajectory[0] = x0
    x = x0.copy()
    for t in range(T):
        u = project_to_tangent(x, u_nominal[t])
        x = exp_map(x, u)
        trajectory[t + 1] = x
    return trajectory
