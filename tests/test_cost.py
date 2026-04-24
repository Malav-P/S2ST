"""Tests for cost function components."""

import numpy as np
import pytest
from mppi_st.config import MPPIConfig
from mppi_st.cost import slew_cost, equator_proximity_cost, coverage_reward

K, T = 8, 5


class TestSlewCost:
    def test_zero_controls(self):
        controls = np.zeros((K, T, 3))
        np.testing.assert_allclose(slew_cost(controls), 0.0)

    def test_known_value(self):
        # all-ones controls: ||u_t||² = 3 per step, T steps → cost = 3*T
        controls = np.ones((K, T, 3))
        np.testing.assert_allclose(slew_cost(controls), 3.0 * T)

    def test_output_shape(self):
        controls = np.random.standard_normal((K, T, 3))
        assert slew_cost(controls).shape == (K,)

    def test_non_negative(self):
        controls = np.random.standard_normal((K, T, 3))
        assert np.all(slew_cost(controls) >= 0.0)


class TestEquatorProximityCost:
    def test_on_equator_is_zero(self):
        # Pointing along +x (equatorial): z = 0 at every step
        traj = np.zeros((K, T + 1, 3))
        traj[:, :, 0] = 1.0  # x=1, y=0, z=0
        np.testing.assert_allclose(equator_proximity_cost(traj), 0.0)

    def test_at_north_pole_is_maximum(self):
        # Pointing at north pole: z = 1 at every step, cost = T+1 per rollout
        traj = np.zeros((K, T + 1, 3))
        traj[:, :, 2] = 1.0
        np.testing.assert_allclose(equator_proximity_cost(traj), float(T + 1))

    def test_output_shape(self):
        traj = np.random.standard_normal((K, T + 1, 3))
        assert equator_proximity_cost(traj).shape == (K,)

    def test_non_negative(self):
        traj = np.random.standard_normal((K, T + 1, 3))
        assert np.all(equator_proximity_cost(traj) >= 0.0)

    def test_partial_z(self):
        # z = 0.5 at every step: cost = 0.25 * (T+1) per rollout
        traj = np.zeros((K, T + 1, 3))
        traj[:, :, 2] = 0.5
        np.testing.assert_allclose(equator_proximity_cost(traj), 0.25 * (T + 1))

    def test_rollout_ordering(self):
        # Rollout 0 closer to equator than rollout 1 → lower cost
        traj = np.zeros((2, T + 1, 3))
        traj[0, :, 2] = 0.1  # near equator
        traj[1, :, 2] = 0.9  # near pole
        costs = equator_proximity_cost(traj)
        assert costs[0] < costs[1]


class TestCoverageReward:
    def test_output_shape(self):
        assert coverage_reward(K).shape == (K,)

    def test_all_zeros_stub(self):
        np.testing.assert_array_equal(coverage_reward(K), 0.0)
