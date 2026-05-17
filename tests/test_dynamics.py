"""Tests for CR3BP dynamics and state history generation."""

import numpy as np
import pytest

# Skip the entire module if heyoka is not installed
pytest.importorskip("heyoka")

from mppi_st.dynamics import CR3BP_MU, build_taylor_cr3bp, gen_state_history


def jacobi_constant(states: np.ndarray, mu: float) -> np.ndarray:
    """Compute the Jacobi constant C_J for one or more CR3BP states.

    states: (..., 6) with columns [x, y, z, vx, vy, vz]
    Returns: (...,) Jacobi constant values
    """
    x, y, z, vx, vy, vz = np.moveaxis(states, -1, 0)
    r1 = np.sqrt((x + mu)**2 + y**2 + z**2)
    r2 = np.sqrt((x - 1 + mu)**2 + y**2 + z**2)
    return x**2 + y**2 + 2*(1 - mu)/r1 + 2*mu/r2 - (vx**2 + vy**2 + vz**2)


# Simple initial condition used as the default in build_taylor_cr3bp
IC = np.array([1.0, 0.0, 0.1, 0.0, 1.0, 0.0])


@pytest.fixture(scope="module")
def ta():
    return build_taylor_cr3bp(CR3BP_MU, batched=True)


class TestGenStateHistory:

    def test_output_shapes_single_ic(self, ta):
        n_points = 50
        tt, outs = gen_state_history(ta, IC, time=1.0, n_points=n_points)
        assert tt.shape == (1, n_points)
        assert outs.shape == (1, n_points, 6)

    def test_initial_state_preserved(self, ta):
        _, outs = gen_state_history(ta, IC, time=1.0, n_points=20)
        np.testing.assert_allclose(outs[0, 0], IC, atol=1e-10,
                                   err_msg="first point of state history must equal the IC")

    def test_jacobi_constant_conserved(self, ta):
        """The Jacobi constant must be preserved along the trajectory."""
        _, outs = gen_state_history(ta, IC, time=2.0, n_points=200)
        traj = outs[0]  # (n_points, 6)
        C = jacobi_constant(traj, CR3BP_MU)
        np.testing.assert_allclose(C, C[0], atol=1e-8,
                                   err_msg="Jacobi constant must be conserved")

    def test_output_shapes_batch_ic(self, ta):
        B, n_points = 4, 30
        ics = np.tile(IC, (B, 1))
        ics[:, 0] += np.linspace(0.0, 0.01, B)   # small x offsets
        tt, outs = gen_state_history(ta, ics, time=1.0, n_points=n_points)
        assert tt.shape == (B, n_points)
        assert outs.shape == (B, n_points, 6)

    def test_batch_jacobi_constant_conserved(self, ta):
        """Jacobi constant must be conserved for each IC in a batch."""
        B = 3
        ics = np.tile(IC, (B, 1))
        ics[:, 2] += np.linspace(0.0, 0.05, B)   # small z offsets
        _, outs = gen_state_history(ta, ics, time=1.0, n_points=100)
        for b in range(B):
            C = jacobi_constant(outs[b], CR3BP_MU)
            np.testing.assert_allclose(C, C[0], atol=1e-8,
                                       err_msg=f"Jacobi constant drift in rollout {b}")
