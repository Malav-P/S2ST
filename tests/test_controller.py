"""Tests for the MPPI controller."""

import numpy as np
import pytest
from mppi_st.config import MPPIConfig
from mppi_st.controller import mppi_weights, mppi_update, mppi_step
from mppi_st.cost import slew_cost, equator_proximity_cost
from mppi_st.geometry import geodesic_distance

RNG = np.random.default_rng(2)
CFG = MPPIConfig(K=32, T=8, sigma=0.1, lambda_mppi=1.0)


def zero_cost(trajectories, controls):
    return np.zeros(controls.shape[0])


def equator_cost(trajectories, controls):
    return slew_cost(controls) + 5.0 * equator_proximity_cost(trajectories)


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
        u = RNG.standard_normal((CFG.T, 3)) * 0.1
        epsilon = np.zeros((CFG.K, CFG.T, 3))
        weights = np.ones(CFG.K) / CFG.K
        u_new = mppi_update(u, epsilon, weights)
        np.testing.assert_allclose(u_new, u, atol=1e-12)

    def test_output_shape(self):
        u = np.zeros((CFG.T, 3))
        epsilon = RNG.standard_normal((CFG.K, CFG.T, 3))
        weights = np.ones(CFG.K) / CFG.K
        assert mppi_update(u, epsilon, weights).shape == (CFG.T, 3)

    def test_weighted_update(self):
        u = np.zeros((CFG.T, 3))
        epsilon = np.zeros((CFG.K, CFG.T, 3))
        epsilon[0] = 0.5
        weights = np.zeros(CFG.K)
        weights[0] = 1.0
        u_new = mppi_update(u, epsilon, weights)
        np.testing.assert_allclose(u_new, 0.5, atol=1e-12)


class TestMPPIStep:
    def test_output_shapes(self):
        x0 = np.array([0.0, 0.0, 1.0])
        u_nominal = np.zeros((CFG.T, 3))
        u_new, trajs, info = mppi_step(x0, u_nominal, CFG, RNG, zero_cost)
        assert u_new.shape == (CFG.T, 3)
        assert trajs.shape == (CFG.K, CFG.T + 1, 3)
        assert info["costs"].shape == (CFG.K,)
        assert info["weights"].shape == (CFG.K,)

    def test_weights_sum_to_one(self):
        x0 = np.array([0.0, 0.0, 1.0])
        u_nominal = np.zeros((CFG.T, 3))
        _, _, info = mppi_step(x0, u_nominal, CFG, RNG, zero_cost)
        np.testing.assert_allclose(info["weights"].sum(), 1.0, atol=1e-12)

    def test_no_nan_or_inf(self):
        x0 = np.array([0.0, 0.0, 1.0])
        u_nominal = np.zeros((CFG.T, 3))
        for _ in range(20):
            u_nominal, trajs, info = mppi_step(x0, u_nominal, CFG, RNG, equator_cost)
        assert np.all(np.isfinite(u_nominal))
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

        u_nominal = np.zeros((cfg.T, 3))
        for _ in range(100):
            u_nominal, trajs, _ = mppi_step(x0, u_nominal, cfg, rng, equator_cost)

        # The final trajectory under u_nominal should end closer to equator than it started
        from mppi_st.rollout import rollout_trajectories
        traj = rollout_trajectories(x0, u_nominal)  # (T+1, 3)

        final_z = abs(traj[-1, 2])
        initial_z = abs(x0[2])  # = 1.0
        assert final_z < initial_z, (
            f"Optimizer should move toward equator: "
            f"initial |z|={initial_z:.3f}, final |z|={final_z:.3f}"
        )
