"""Tests for S² geometry primitives."""

import numpy as np
import pytest
from mppi_st.geometry import exp_map, project_to_tangent, normalize, geodesic_distance

RNG = np.random.default_rng(0)
N = 500  # number of random samples for property-based checks


def random_unit_vectors(n: int) -> np.ndarray:
    v = RNG.standard_normal((n, 3))
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def random_tangent_vectors(x: np.ndarray, sigma: float = 0.5) -> np.ndarray:
    """Random vectors in the tangent space of each x."""
    w = RNG.standard_normal(x.shape)
    return project_to_tangent(x, w) * sigma


class TestNormalize:
    def test_unit_output(self):
        v = RNG.standard_normal((N, 3))
        out = normalize(v)
        norms = np.linalg.norm(out, axis=-1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-12)

    def test_zero_safe(self):
        out = normalize(np.zeros(3))
        assert np.all(np.isfinite(out))


class TestExpMap:
    def test_unit_norm_preserved(self):
        x = random_unit_vectors(N)
        u = random_tangent_vectors(x)
        out = exp_map(x, u)
        norms = np.linalg.norm(out, axis=-1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-12,
                                   err_msg="exp_map must preserve unit norm")

    def test_zero_control_is_identity(self):
        x = random_unit_vectors(N)
        u = np.zeros_like(x)
        out = exp_map(x, u)
        np.testing.assert_allclose(out, x, atol=1e-12,
                                   err_msg="exp_map with zero control must return x")

    def test_known_geodesic_quarter_circle(self):
        # exp_{e_z}([pi/2, 0, 0]) should give e_x (quarter circle toward x)
        x = np.array([0.0, 0.0, 1.0])
        u = np.array([np.pi / 2, 0.0, 0.0])
        out = exp_map(x, u)
        np.testing.assert_allclose(out, [1.0, 0.0, 0.0], atol=1e-12)

    def test_known_geodesic_half_circle(self):
        # exp_{e_z}([pi, 0, 0]) should give -e_z (half circle = antipode)
        x = np.array([0.0, 0.0, 1.0])
        u = np.array([np.pi, 0.0, 0.0])
        out = exp_map(x, u)
        np.testing.assert_allclose(out, [0.0, 0.0, -1.0], atol=1e-12)

    def test_batched_shapes(self):
        K, T = 32, 10
        x = random_unit_vectors(K * T).reshape(K, T, 3)
        u = random_tangent_vectors(x.reshape(-1, 3)).reshape(K, T, 3) * 0.1
        out = exp_map(x, u)
        assert out.shape == (K, T, 3)


class TestProjectToTangent:
    def test_perpendicular_to_x(self):
        x = random_unit_vectors(N)
        v = RNG.standard_normal((N, 3))
        t = project_to_tangent(x, v)
        dots = np.sum(t * x, axis=-1)
        np.testing.assert_allclose(dots, 0.0, atol=1e-12,
                                   err_msg="projection must be perpendicular to x")

    def test_already_tangent_unchanged(self):
        x = random_unit_vectors(N)
        v = random_tangent_vectors(x)  # already in tangent space
        t = project_to_tangent(x, v)
        np.testing.assert_allclose(t, v, atol=1e-12,
                                   err_msg="tangent vector unchanged by projection")

    def test_radial_vector_becomes_zero(self):
        x = random_unit_vectors(N)
        t = project_to_tangent(x, x)  # x projected onto its own tangent space = 0
        np.testing.assert_allclose(t, 0.0, atol=1e-12)


class TestGeodesicDistance:
    def test_self_distance_zero(self):
        x = random_unit_vectors(N)
        d = geodesic_distance(x, x)
        # arccos(x·x) has ~1e-8 FP error because x·x is not exactly 1.0
        np.testing.assert_allclose(d, 0.0, atol=1e-7)

    def test_orthogonal_vectors_pi_over_2(self):
        d = geodesic_distance(
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
        )
        np.testing.assert_allclose(d, np.pi / 2, atol=1e-12)

    def test_antipodal_vectors_pi(self):
        x = random_unit_vectors(N)
        d = geodesic_distance(x, -x)
        np.testing.assert_allclose(d, np.pi, atol=1e-12)

    def test_range_0_to_pi(self):
        x = random_unit_vectors(N)
        y = random_unit_vectors(N)
        d = geodesic_distance(x, y)
        assert np.all(d >= 0.0)
        assert np.all(d <= np.pi + 1e-12)
