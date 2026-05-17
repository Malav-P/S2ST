"""Tests for the trajectory perturbation engine."""

import numpy as np
from mppi_st.config import MPPIConfig
from mppi_st.rollout import perturb_trajectory

RNG = np.random.default_rng(1)
CFG = MPPIConfig(K=16, T=8, sigma=0.2)


class TestPerturbTrajectory:
    """Pointwise stochastic perturbation of a nominal trajectory."""

    def _make_nominal(self, T: int) -> np.ndarray:
        """Random unit-vector trajectory of length T+1."""
        rng = np.random.default_rng(0)
        x = rng.standard_normal((T + 1, 3))
        return x / np.linalg.norm(x, axis=-1, keepdims=True)

    def test_output_shapes(self):
        x_nom = self._make_nominal(CFG.T)
        trajs, eps = perturb_trajectory(x_nom, CFG, RNG)
        assert trajs.shape == (CFG.K, CFG.T + 1, 3)
        assert eps.shape == (CFG.K, CFG.T + 1, 3)

    def test_unit_norm_at_all_steps(self):
        x_nom = self._make_nominal(CFG.T)
        trajs, _ = perturb_trajectory(x_nom, CFG, RNG)
        norms = np.linalg.norm(trajs, axis=-1)  # (K, T+1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-12,
                                   err_msg="all perturbed waypoints must be unit vectors")

    def test_all_points_perturbed_including_x0(self):
        """All T+1 points including x0 should be perturbed (not fixed)."""
        x_nom = self._make_nominal(CFG.T)
        cfg = MPPIConfig(K=CFG.K, T=CFG.T, sigma=0.3)
        trajs, _ = perturb_trajectory(x_nom, cfg, RNG)
        # With sigma=0.3 and K=16, at least some rollouts should differ from x_nom[0]
        diffs = np.linalg.norm(trajs[:, 0, :] - x_nom[0], axis=-1)
        assert diffs.max() > 1e-6, "x0 should be perturbed (sigma > 0)"

    def test_epsilon_tangent_to_nominal_point(self):
        """Epsilon at each t must be perpendicular to x_nominal[t], not the perturbed point."""
        x_nom = self._make_nominal(CFG.T)
        _, eps = perturb_trajectory(x_nom, CFG, RNG)
        for t in range(CFG.T + 1):
            dots = np.sum(eps[:, t, :] * x_nom[t], axis=-1)  # (K,)
            np.testing.assert_allclose(dots, 0.0, atol=1e-12,
                                       err_msg=f"epsilon at t={t} must be ⊥ x_nominal[t]")

    def test_zero_sigma_no_perturbation(self):
        cfg = MPPIConfig(K=CFG.K, T=CFG.T, sigma=0.0)
        x_nom = self._make_nominal(CFG.T)
        trajs, eps = perturb_trajectory(x_nom, cfg, RNG)
        np.testing.assert_allclose(eps, 0.0, atol=1e-12)
        # All K rollouts should equal the nominal trajectory
        for k in range(CFG.K):
            np.testing.assert_allclose(trajs[k], x_nom, atol=1e-12)
