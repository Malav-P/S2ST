"""
Pure S² geometry primitives.

All functions are vectorized over leading batch dimensions and use only
operations present in both numpy and jax.numpy for future JAX compatibility.
"""

import numpy as np

_EPS = 1e-9


def normalize(v: np.ndarray, eps: float = _EPS) -> np.ndarray:
    """Safe L2 normalize along last axis.

    v: (..., 3) -> (..., 3)
    """
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(norm < eps, eps, norm)


def exp_map(x: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Geodesic update on S²: x_{t+1} = exp_x(u).

    x: (..., 3) unit vectors (current pointing direction)
    u: (..., 3) tangent vectors at x (control inputs, u ⊥ x)
    Returns: (..., 3) unit vectors

    Closed form: cos(||u||) * x + sin(||u||) * (u / ||u||)

    Norm is exactly preserved because x and u/||u|| are orthonormal
    (u lies in T_x S², so u·x = 0) and cos²θ + sin²θ = 1.

    The ||u||=0 singularity is handled by guarding the denominator;
    the second term vanishes safely as sin(||u||) -> 0.
    """
    norm = np.linalg.norm(u, axis=-1, keepdims=True)   # (..., 1)
    safe_norm = np.where(norm < _EPS, _EPS, norm)       # avoid 0/0
    return np.cos(norm) * x + np.sin(norm) * (u / safe_norm)


def project_to_tangent(x: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Project ambient vector v onto the tangent space T_x S².

    Result satisfies: dot(result, x) = 0 (perpendicular to x).

    x: (..., 3) unit vectors
    v: (..., 3) ambient vectors
    Returns: (..., 3) tangent vectors
    """
    dot = np.sum(v * x, axis=-1, keepdims=True)  # (..., 1)
    return v - dot * x


def geodesic_distance(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Great-circle (geodesic) distance between unit vectors on S².

    x: (..., 3), y: (..., 3) unit vectors
    Returns: (...,) angles in radians in [0, pi]
    """
    dot = np.sum(x * y, axis=-1)
    return np.arccos(np.clip(dot, -1.0, 1.0))
