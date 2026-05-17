"""Tests for the MPPI controller."""

import numpy as np
import pytest
from mppi_st.config import MPPIConfig
from mppi_st.controller import mppi_weights, mppi_update, mppi_step
from mppi_st.cost import slew_cost, equator_proximity_cost
from mppi_st.geometry import geodesic_distance

RNG = np.random.default_rng(2)
CFG = MPPIConfig(K=32, T=8, sigma=0.1, lambda_mppi=1.0)


def _make_nominal(T: int) -> np.ndarray:
    """Random unit-vector trajectory of length T+1."""
    rng = np.random.default_rng(42)
    x = rng.standard_normal((T + 1, 3))
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def zero_cost(trajectories):
    return np.zeros(trajectories.shape[0])


def equator_cost(trajectories):
    return slew_cost(trajectories) + 5.0 * equator_proximity_cost(trajectories)


class TestMPPIWeights:
    def test_sum_to_one(self):
        costs = RNG.uniform(0, 10, size=CFG.K)
        w = mppi_weights(costs, CFG.lambda_mppi)
        np.testing.assert_allclose(w.sum(), 1.0, atol=1e-12)

    def test_non_negative(self):
        costs = RNG.uniform(0, 10, size=CFG.K)
        w = mppi_weights(costs, CFG.lambda_mppi)
        assert np.all(w >= 0.0)

    def test_equal_costs_give_uniform_weights(self):
        costs = np.ones(CFG.K) * 5.0
        w = mppi_weights(costs, CFG.lambda_mppi)
        np.testing.assert_allclose(w, 1.0 / CFG.K, atol=1e-12)

    def test_lowest_cost_gets_most_weight(self):
        costs = np.ones(CFG.K) * 5.0
        costs[7] = 0.0
        w = mppi_weights(costs, CFG.lambda_mppi)
        assert w[7] == w.max()

    def test_stable_with_large_cost_spread(self):
        costs = np.array([0.0, 1e6])
        w = mppi_weights(costs, 1.0)
        assert np.all(np.isfinite(w))
        np.testing.assert_allclose(w.sum(), 1.0, atol=1e-12)


class TestMPPIUpdate:
    def test_zero_epsilon_unchanged(self):
        x_nom = _make_nominal(CFG.T)
        epsilon = np.zeros((CFG.K, CFG.T + 1, 3))
        weights = np.ones(CFG.K) / CFG.K
        x_new = mppi_update(x_nom, epsilon, weights)
        np.testing.assert_allclose(x_new, x_nom, atol=1e-12)

    def test_output_shape(self):
        x_nom = _make_nominal(CFG.T)
        epsilon = RNG.standard_normal((CFG.K, CFG.T + 1, 3))
        weights = np.ones(CFG.K) / CFG.K
        assert mppi_update(x_nom, epsilon, weights).shape == (CFG.T + 1, 3)

    def test_output_unit_norm(self):
        x_nom = _make_nominal(CFG.T)
        epsilon = RNG.standard_normal((CFG.K, CFG.T + 1, 3)) * 0.1
        weights = np.ones(CFG.K) / CFG.K
        x_new = mppi_update(x_nom, epsilon, weights)
        norms = np.linalg.norm(x_new, axis=-1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-12)

    def test_update_moves_in_noise_direction(self):
        # Single-point trajectory; all weight on rollout 0
        x_nom = np.array([[0.0, 0.0, 1.0]])       # (1, 3) — T=0
        epsilon = np.zeros((CFG.K, 1, 3))
        epsilon[0, 0] = [0.1, 0.0, 0.0]           # tangent to +z: push toward +x
        weights = np.zeros(CFG.K)
        weights[0] = 1.0
        x_new = mppi_update(x_nom, epsilon, weights)
        # x_new[0] should have moved toward +x relative to +z
        assert x_new[0, 0] > 0.0


class TestMPPIStep:
    def test_output_shapes(self):
        x_nom = _make_nominal(CFG.T)
        x_new, trajs, info = mppi_step(x_nom, CFG, RNG, zero_cost)
        assert x_new.shape == (CFG.T + 1, 3)
        assert trajs.shape == (CFG.K, CFG.T + 1, 3)
        assert info["costs"].shape == (CFG.K,)
        assert info["weights"].shape == (CFG.K,)
        assert info["epsilon"].shape == (CFG.K, CFG.T + 1, 3)

    def test_output_unit_norm(self):
        x_nom = _make_nominal(CFG.T)
        x_new, _, _ = mppi_step(x_nom, CFG, RNG, zero_cost)
        norms = np.linalg.norm(x_new, axis=-1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-12)

    def test_weights_sum_to_one(self):
        x_nom = _make_nominal(CFG.T)
        _, _, info = mppi_step(x_nom, CFG, RNG, zero_cost)
        np.testing.assert_allclose(info["weights"].sum(), 1.0, atol=1e-12)

    def test_no_nan_or_inf(self):
        x_nom = _make_nominal(CFG.T)
        for _ in range(20):
            x_nom, trajs, info = mppi_step(x_nom, CFG, RNG, equator_cost)
        assert np.all(np.isfinite(x_nom))
        assert np.all(np.isfinite(trajs))
        assert np.all(np.isfinite(info["costs"]))
        assert np.all(np.isfinite(info["weights"]))


class TestEquatorConvergence:
    """Verify the optimizer actually moves the pointing toward the equator."""

    def test_converges_toward_equator_from_pole(self):
        # Start at north pole [0, 0, 1]; equator cost should drive z toward 0
        cfg = MPPIConfig(K=256, T=20, sigma=0.15, lambda_mppi=0.5)
        x0 = np.array([0.0, 0.0, 1.0])
        rng = np.random.default_rng(99)

        x_nominal = np.tile(x0, (cfg.T + 1, 1))
        for _ in range(100):
            x_nominal, _, _ = mppi_step(x_nominal, cfg, rng, equator_cost)

        # Mean |z| of the optimized trajectory should be lower than initial
        final_mean_z = np.abs(x_nominal[:, 2]).mean()
        initial_z = abs(x0[2])  # = 1.0
        assert final_mean_z < initial_z, (
            f"Optimizer should move toward equator: "
            f"initial |z|={initial_z:.3f}, mean final |z|={final_mean_z:.3f}"
        )
