"""Tests for the rollout engine."""

import numpy as np
from mppi_st.config import MPPIConfig
from mppi_st.geometry import project_to_tangent
from mppi_st.rollout import rollout_trajectories, rollout_and_sample

RNG = np.random.default_rng(1)
CFG = MPPIConfig(K=16, T=8, sigma=0.2)


class TestRolloutTrajectories:
    """Single-trajectory deterministic rollout."""

    def test_output_shape(self):
        x0 = np.array([0.0, 0.0, 1.0])
        u = np.zeros((CFG.T, 3))
        assert rollout_trajectories(x0, u).shape == (CFG.T + 1, 3)

    def test_initial_state_is_x0(self):
        x0 = np.array([0.0, 0.0, 1.0])
        u = np.zeros((CFG.T, 3))
        traj = rollout_trajectories(x0, u)
        np.testing.assert_allclose(traj[0], x0, atol=1e-12)

    def test_zero_controls_stationary(self):
        x0 = np.array([1.0, 0.0, 0.0])
        traj = rollout_trajectories(x0, np.zeros((CFG.T, 3)))
        np.testing.assert_allclose(traj, np.broadcast_to(x0, traj.shape), atol=1e-12)

    def test_unit_norm_at_all_steps(self):
        x0 = np.array([0.0, 1.0, 0.0])
        # Build controls that are tangent at each sequential state
        x = x0.copy()
        controls = np.empty((CFG.T, 3))
        for t in range(CFG.T):
            w = RNG.standard_normal(3) * 0.2
            u = project_to_tangent(x, w)
            controls[t] = u
            from mppi_st.geometry import exp_map
            x = exp_map(x, u)
        traj = rollout_trajectories(x0, controls)
        norms = np.linalg.norm(traj, axis=-1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-12)

    def test_known_quarter_circle(self):
        x0 = np.array([0.0, 0.0, 1.0])
        u = np.zeros((1, 3))
        u[0] = [np.pi / 2, 0.0, 0.0]  # tangent at e_z
        traj = rollout_trajectories(x0, u)
        np.testing.assert_allclose(traj[1], [1.0, 0.0, 0.0], atol=1e-12)


class TestRolloutAndSample:
    """Batched stochastic rollout with interleaved noise sampling."""

    def test_output_shapes(self):
        x0 = np.array([0.0, 0.0, 1.0])
        u = np.zeros((CFG.T, 3))
        trajs, eps, ctrl = rollout_and_sample(x0, u, CFG, RNG)
        assert trajs.shape == (CFG.K, CFG.T + 1, 3)
        assert eps.shape == (CFG.K, CFG.T, 3)
        assert ctrl.shape == (CFG.K, CFG.T, 3)

    def test_initial_state_is_x0(self):
        x0 = np.array([0.0, 0.0, 1.0])
        trajs, _, _ = rollout_and_sample(x0, np.zeros((CFG.T, 3)), CFG, RNG)
        np.testing.assert_allclose(trajs[:, 0, :], np.tile(x0, (CFG.K, 1)), atol=1e-12)

    def test_unit_norm_at_all_steps(self):
        x0 = np.array([0.0, 1.0, 0.0])
        trajs, _, _ = rollout_and_sample(x0, np.zeros((CFG.T, 3)), CFG, RNG)
        norms = np.linalg.norm(trajs, axis=-1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-12,
                                   err_msg="all trajectory states must be unit vectors")

    def test_noise_tangent_to_perturbed_state(self):
        """Epsilon at each step must be perpendicular to the actual state at that step."""
        x0 = np.array([0.0, 0.0, 1.0])
        trajs, eps, _ = rollout_and_sample(x0, np.zeros((CFG.T, 3)), CFG, RNG)
        # trajs[:, t, :] is x_t^(k); eps[:, t, :] must be ⊥ x_t^(k)
        for t in range(CFG.T):
            dots = np.sum(trajs[:, t, :] * eps[:, t, :], axis=-1)  # (K,)
            np.testing.assert_allclose(dots, 0.0, atol=1e-12,
                                       err_msg=f"epsilon at t={t} must be ⊥ state")

    def test_zero_sigma_no_noise(self):
        cfg = MPPIConfig(K=CFG.K, T=CFG.T, sigma=0.0)
        x0 = np.array([0.0, 0.0, 1.0])
        u_nom = np.zeros((CFG.T, 3))
        trajs, eps, ctrl = rollout_and_sample(x0, u_nom, cfg, RNG)
        np.testing.assert_allclose(eps, 0.0, atol=1e-12)
        # All K rollouts should be identical to the zero-control trajectory
        np.testing.assert_allclose(trajs, np.broadcast_to(x0, trajs.shape), atol=1e-12)

    def test_applied_controls_tangent_to_state(self):
        """Applied controls must be ⊥ to the state they were applied at."""
        x0 = np.array([1.0, 0.0, 0.0])
        trajs, _, ctrl = rollout_and_sample(x0, np.zeros((CFG.T, 3)), CFG, RNG)
        for t in range(CFG.T):
            dots = np.sum(trajs[:, t, :] * ctrl[:, t, :], axis=-1)
            np.testing.assert_allclose(dots, 0.0, atol=1e-12,
                                       err_msg=f"applied control at t={t} must be ⊥ state")
