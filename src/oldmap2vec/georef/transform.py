# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""Преобразования по опорным точкам: affine (≥3), poly2 (≥6), tps (≥3)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

_MIN_POINTS = {"affine": 3, "poly1": 3, "poly2": 6, "tps": 3}


@dataclass
class FittedTransform:
    method: str
    rmse: float  # в единицах dst
    residuals: np.ndarray  # (N,) длины невязок
    _fn: Optional[Callable[[np.ndarray], np.ndarray]] = field(default=None, repr=False)

    def apply(self, pts: Any) -> np.ndarray:
        a = np.asarray(pts, dtype=float)
        single = a.ndim == 1
        a = a.reshape(-1, 2)
        if self._fn is None:
            raise RuntimeError("преобразование не обучено")
        out = self._fn(a)
        return out[0] if single else out


def _design(p: np.ndarray, method: str) -> np.ndarray:
    x, y = p[:, 0], p[:, 1]
    one = np.ones_like(x)
    if method == "poly2":
        return np.column_stack([one, x, y, x * y, x * x, y * y])
    return np.column_stack([one, x, y])


def fit_transform(src: Any, dst: Any, method: str = "affine") -> FittedTransform:
    """Подгоняет преобразование src (пиксели) → dst (карта). ValueError при нехватке точек."""
    if method not in _MIN_POINTS:
        raise ValueError(f"неизвестный метод «{method}», есть: affine, poly2, tps")
    s = np.asarray(src, dtype=float).reshape(-1, 2)
    d = np.asarray(dst, dtype=float).reshape(-1, 2)
    if len(s) != len(d):
        raise ValueError("число исходных и целевых точек различается")
    if len(s) < _MIN_POINTS[method]:
        raise ValueError(f"для {method} нужно минимум {_MIN_POINTS[method]} точек, дано {len(s)}")

    # нормировка для устойчивости (пиксели ~1e3, координаты карты ~1e6)
    s0 = s.mean(axis=0)
    ss = float(np.abs(s - s0).max()) or 1.0
    d0 = d.mean(axis=0)
    sn = (s - s0) / ss

    if method == "tps":
        from scipy.interpolate import RBFInterpolator

        rbf = RBFInterpolator(sn, d - d0, kernel="thin_plate_spline", smoothing=0.0)

        def fn(p: np.ndarray) -> np.ndarray:
            return rbf((p - s0) / ss) + d0

    else:
        coef, *_ = np.linalg.lstsq(_design(sn, method), d - d0, rcond=None)

        def fn(p: np.ndarray) -> np.ndarray:
            return _design((p - s0) / ss, method) @ coef + d0

    res = np.linalg.norm(fn(s) - d, axis=1)
    rmse = float(np.sqrt(np.mean(res**2)))
    return FittedTransform("affine" if method == "poly1" else method, rmse, res, fn)
