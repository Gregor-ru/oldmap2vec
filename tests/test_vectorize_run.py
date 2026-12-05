# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Этап vectorize: classes.tif → raw.gpkg (без привязки и с аффинной привязкой)."""
import geopandas as gpd
import numpy as np
from shapely.geometry import shape
from shapely.ops import unary_union
from test_segment_run import NAMES, make_wd

from oldmap2vec import contracts as c
from oldmap2vec import segment, vectorize


def _truth_geom(mask):
    from rasterio.features import shapes

    m = mask.astype(np.uint8)
    return unary_union([shape(g) for g, v in shapes(m, mask=m.astype(bool)) if v == 1])


def _check_iou(gdf, truth, f=lambda g: g):
    for n in NAMES:
        got = gdf[gdf["src_class"] == n]
        assert len(got), n
        assert (got["cls_source"] == "legend").all()
        u = unary_union(list(got.geometry))
        t = f(_truth_geom(truth[n]))
        inter = u.intersection(t).area
        assert inter / (u.area + t.area - inter) > 0.85, n


def test_vectorize_no_georef(tmp_path):
    wd, truth = make_wd(tmp_path)
    segment.run(wd)
    vectorize.run(wd)
    areas = gpd.read_file(wd.raw_gpkg, layer="areas")
    assert set(areas["src_class"]) == set(NAMES)
    assert set(areas["symbol_id"]) == {f"L{i:02d}" for i in range(1, 5)}
    assert areas.crs is None
    assert areas.is_valid.all()
    _check_iou(areas, truth)
    sheet = gpd.read_file(wd.raw_gpkg, layer="sheet")
    assert len(sheet) == 1
    assert abs(sheet.geometry.iloc[0].area - 1200 * 900) < 1


def test_vectorize_georef_affine(tmp_path):
    wd, truth = make_wd(tmp_path)
    segment.run(wd)
    # 2 м на пиксель, y вверх
    gcps = [c.GCP(px=px, py=py, x=500000 + 2 * px, y=6000000 - 2 * py) for px, py in [(0, 0), (1700, 0), (1700, 1150), (0, 1150)]]
    wd.write_model(wd.georef_json, c.GeorefResult(crs="EPSG:28413", method="affine", gcps=gcps))
    try:
        vectorize.run(wd)
    except ImportError:  # georef.transform ещё не реализован
        import pytest

        pytest.skip("georef.transform.fit_transform недоступен")
    areas = gpd.read_file(wd.raw_gpkg, layer="areas")
    assert areas.crs is not None and areas.crs.to_epsg() == 28413
    from shapely.affinity import affine_transform

    _check_iou(areas, truth, lambda g: affine_transform(g, [2, 0, 0, -2, 500000, 6000000]))
