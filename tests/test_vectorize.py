# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
import numpy as np
from affine import Affine

from oldmap2vec.vectorize import polygonize


def test_polygonize_areas_and_speck():
    labels = np.zeros((200, 300), np.uint16)
    labels[10:110, 10:110] = 1  # 100x100
    labels[50:150, 150:290] = 2  # 100x140
    labels[180:183, 5:8] = 1  # соринка 9 пикселей
    gdf = polygonize(labels, Affine.identity(), min_area=50)
    assert set(gdf["value"]) == {1, 2}
    a = gdf.dissolve("value").area
    assert abs(a[1] - 10000) < 300 and abs(a[2] - 14000) < 300
    assert gdf.is_valid.all()


def test_polygonize_georeferenced():
    labels = np.zeros((100, 100), np.uint16)
    labels[:, :50] = 3
    t = Affine(10, 0, 500000, 0, -10, 6700000)  # 10 м пиксель
    gdf = polygonize(labels, t, min_area=0)
    assert abs(gdf.area.sum() - 50 * 100 * 100) < 1
    minx, miny, maxx, maxy = gdf.total_bounds
    assert minx == 500000 and maxy == 6700000


def test_simplify_reduces_vertices():
    yy, xx = np.mgrid[:400, :400]
    labels = (((yy - 200) ** 2 + (xx - 200) ** 2) < 150**2).astype(np.uint16)
    raw = polygonize(labels, Affine.identity(), min_area=0, simplify=0)
    simp = polygonize(labels, Affine.identity(), min_area=0, simplify=2)
    n = lambda g: sum(len(p.exterior.coords) for p in g.geometry)
    assert n(simp) < n(raw) / 3
    assert abs(simp.area.sum() - raw.area.sum()) / raw.area.sum() < 0.01
