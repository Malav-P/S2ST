"""Tests for cost function components."""

import numpy as np
import pytest
from mppi_st.config import MPPIConfig
from mppi_st.cost import slew_cost, equator_proximity_cost, geodesic_distance_cost

K, T = 8, 5


class TestSlewCost:
    def test_stationary_trajectory_zero_cost(self):
        # All waypoints the same → geodesic distance = 0 at every step
        traj = np.zeros((K, T + 1, 3))
        traj[:, :, 0] = 1.0  # constant pointing at +x
        np.testing.assert_allclose(slew_cost(traj), 0.0, atol=1e-12)

    def test_known_value(self):
        # Consecutive waypoints always pi/2 apart → cost = T * (pi/2)²
        traj = np.zeros((K, T + 1, 3))
        for i in range(T + 1):
            if i % 2 == 0:
                traj[:, i, 0] = 1.0  # +x
            else:
                traj[:, i, 1] = 1.0  # +y, geodesic distance = pi/2
        expected = T * (np.pi / 2) ** 2
        np.testing.assert_allclose(slew_cost(traj), expected, atol=1e-10)

    def test_output_shape(self):
        traj = np.random.default_rng(0).standard_normal((K, T + 1, 3))
        traj /= np.linalg.norm(traj, axis=-1, keepdims=True)
        assert slew_cost(traj).shape == (K,)

    def test_non_negative(self):
        traj = np.random.default_rng(0).standard_normal((K, T + 1, 3))
        traj /= np.linalg.norm(traj, axis=-1, keepdims=True)
        assert np.all(slew_cost(traj) >= 0.0)

    def test_more_slew_higher_cost(self):
        # Trajectory with larger angular steps should have higher slew cost
        traj_small = np.zeros((1, T + 1, 3))
        traj_large = np.zeros((1, T + 1, 3))
        # Small steps: alternate between +x and a nearby point
        angle_small = 0.1
        angle_large = 1.0
        for i in range(T + 1):
            if i % 2 == 0:
                traj_small[:, i, 0] = 1.0
                traj_large[:, i, 0] = 1.0
            else:
                traj_small[:, i, 0] = np.cos(angle_small)
                traj_small[:, i, 1] = np.sin(angle_small)
                traj_large[:, i, 0] = np.cos(angle_large)
                traj_large[:, i, 1] = np.sin(angle_large)
        assert slew_cost(traj_small)[0] < slew_cost(traj_large)[0]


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


class TestGeodesicDistanceCost:
    target = np.array([1.0, 0.0, 0.0])  # +x axis

    def test_at_target_is_zero(self):
        traj = np.zeros((K, T + 1, 3))
        traj[:, :, 0] = 1.0  # every state = target
        np.testing.assert_allclose(geodesic_distance_cost(traj, self.target), 0.0, atol=1e-12)

    def test_orthogonal_to_target(self):
        # Every state is [0, 1, 0]: geodesic distance = pi/2 per step
        traj = np.zeros((K, T + 1, 3))
        traj[:, :, 1] = 1.0
        expected = (np.pi / 2) * (T + 1)
        np.testing.assert_allclose(geodesic_distance_cost(traj, self.target), expected, atol=1e-12)

    def test_antipodal_to_target(self):
        # Every state is [-1, 0, 0]: geodesic distance = pi per step
        traj = np.zeros((K, T + 1, 3))
        traj[:, :, 0] = -1.0
        expected = np.pi * (T + 1)
        np.testing.assert_allclose(geodesic_distance_cost(traj, self.target), expected, atol=1e-12)

    def test_output_shape(self):
        traj = np.random.default_rng(0).standard_normal((K, T + 1, 3))
        traj /= np.linalg.norm(traj, axis=-1, keepdims=True)
        assert geodesic_distance_cost(traj, self.target).shape == (K,)

    def test_non_negative(self):
        traj = np.random.default_rng(0).standard_normal((K, T + 1, 3))
        traj /= np.linalg.norm(traj, axis=-1, keepdims=True)
        assert np.all(geodesic_distance_cost(traj, self.target) >= 0.0)

    def test_closer_rollout_has_lower_cost(self):
        traj = np.zeros((2, T + 1, 3))
        traj[0, :, 0] = np.cos(0.1); traj[0, :, 1] = np.sin(0.1)  # 0.1 rad away
        traj[1, :, 0] = np.cos(1.0); traj[1, :, 1] = np.sin(1.0)  # 1.0 rad away
        costs = geodesic_distance_cost(traj, self.target)
        assert costs[0] < costs[1]


