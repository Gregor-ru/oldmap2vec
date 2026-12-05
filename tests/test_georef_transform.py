# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
import numpy as np
import pytest

from oldmap2vec.georef.transform import fit_transform

rng = np.random.default_rng(1)
SRC = rng.uniform(0, 4000, (12, 2))


def test_affine_exact():
    A = np.array([[2.5, 0.1], [-0.2, -2.4]])
    dst = SRC @ A.T + [500000, 6700000]
    t = fit_transform(SRC, dst, "affine")
    assert t.rmse < 1e-6
    assert np.allclose(t.apply(SRC), dst, atol=1e-6)
    assert t.residuals.shape == (12,)


def test_poly2_exact():
    x, y = SRC[:, 0], SRC[:, 1]
    dst = np.c_[1 + 2 * x + 3 * y + 1e-4 * x * y + 2e-5 * x**2, 5 - y + 1e-5 * y**2]
    t = fit_transform(SRC, dst, "poly2")
    assert t.rmse < 1e-6


def test_tps_interpolates():
    dst = SRC + rng.normal(0, 5, SRC.shape)
    t = fit_transform(SRC, dst, "tps")
    assert np.allclose(t.apply(SRC), dst, atol=1e-6)


def test_noise_rmse():
    dst = SRC * 2 + rng.normal(0, 1.0, SRC.shape)
    t = fit_transform(SRC, dst, "affine")
    assert 0.3 < t.rmse < 2.0


@pytest.mark.parametrize("method,n", [("affine", 2), ("poly2", 5)])
def test_too_few_points(method, n):
    with pytest.raises(ValueError):
        fit_transform(SRC[:n], SRC[:n], method)
