# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Этап georef: номенклатура + рамка → GCP; готовый GeoTIFF; ручные GCP; нет данных."""
import numpy as np
import pytest

from oldmap2vec import contracts as c
from oldmap2vec.georef import run
from oldmap2vec.georef.nomenclature import parse_nomenclature
from oldmap2vec.georef.transform import fit_transform
from oldmap2vec.workdir import WorkDir

pytestmark = pytest.mark.geo

W, H = 800, 600


def _make_wd(tmp_path, scan_file="missing.png", nomenclature=None, frame=None, bounds_deg=None):
    import rasterio
    from rasterio.transform import from_origin

    wd = WorkDir(tmp_path / "sheet")
    wd.image.parent.mkdir(parents=True)
    rng = np.random.default_rng(0)
    data = rng.integers(0, 255, (3, H, W), dtype=np.uint8)
    with rasterio.open(wd.image, "w", driver="GTiff", width=W, height=H, count=3, dtype="uint8",
                       transform=from_origin(0, 0, 1, 1)) as dst:
        dst.write(data)
    wd.write_model(wd.sheet_json, c.SheetInfo(sheet_id="t", scan_file=str(scan_file), width=W, height=H))
    if frame is not None:
        wd.write_model(wd.layout_json, c.Layout(map_body=frame, frame_corners=frame))
    if nomenclature or bounds_deg:
        wd.write_model(wd.meta_json, c.SheetMeta(nomenclature=nomenclature, bounds_deg=bounds_deg))
    return wd


FRAME = [(40.0, 30.0), (760.0, 35.0), (755.0, 570.0), (45.0, 565.0)]  # слегка повёрнутая рамка


def _check_corners(wd, bounds):
    from pyproj import Transformer

    res = wd.read_model(wd.georef_json, c.GeorefResult)
    assert res.source == "nomenclature" and res.crs.startswith("EPSG:284")
    assert res.rmse_m is not None and res.rmse_m < 5
    t = fit_transform([[g.px, g.py] for g in res.gcps], [[g.x, g.y] for g in res.gcps], res.method)
    back = Transformer.from_crs(res.crs, "EPSG:4284", always_xy=True)
    w, s, e, n = bounds
    for (px, py), (lon, lat) in zip(FRAME, [(w, n), (e, n), (e, s), (w, s)]):
        x, y = t.apply([px, py])
        lo, la = back.transform(x, y)
        assert lo == pytest.approx(lon, abs=1e-4)
        assert la == pytest.approx(lat, abs=1e-4)
    return res


@pytest.mark.parametrize("nom", ["P-43-115,116", "N-37-56-А-б", "E-43-VII"])
def test_nomenclature(tmp_path, nom):
    wd = _make_wd(tmp_path, nomenclature=nom, frame=FRAME)
    run(wd)
    res = _check_corners(wd, parse_nomenclature(nom).bounds)
    assert [g.source for g in res.gcps[:4]] == ["nomenclature"] * 4
    assert wd.has_georef


def test_bounds_deg_instead_of_nomenclature(tmp_path):
    wd = _make_wd(tmp_path, bounds_deg=(39.5, 54.5, 39.75, 54 + 40 / 60), frame=FRAME)
    run(wd, method="auto")
    _check_corners(wd, (39.5, 54.5, 39.75, 54 + 40 / 60))


def test_georef_tif_gcps(tmp_path):
    import rasterio

    wd = _make_wd(tmp_path, nomenclature="N-37-56", frame=FRAME)
    run(wd)
    with rasterio.open(wd.georef_tif) as ds:
        gcps, crs = ds.gcps
        assert len(gcps) >= 4 and crs is not None and ds.width == W


def test_no_data(tmp_path):
    wd = _make_wd(tmp_path)
    run(wd)
    res = wd.read_model(wd.georef_json, c.GeorefResult)
    assert res.method == "none" and res.crs is None and res.gcps == []
    assert not wd.has_georef


def test_nothing_at_all(tmp_path):
    wd = WorkDir(tmp_path / "empty")
    run(wd)
    assert wd.read_model(wd.georef_json, c.GeorefResult).method == "none"


def test_garbage_nomenclature_falls_back(tmp_path):
    wd = _make_wd(tmp_path, nomenclature="мусор", frame=FRAME)
    run(wd)
    assert wd.read_model(wd.georef_json, c.GeorefResult).method == "none"


def test_existing_geotiff(tmp_path):
    import rasterio
    from rasterio.transform import from_origin

    scan = tmp_path / "scan.tif"
    with rasterio.open(scan, "w", driver="GTiff", width=W, height=H, count=1, dtype="uint8",
                       crs="EPSG:28413", transform=from_origin(13500000, 6800000, 10, 10)) as dst:
        dst.write(np.zeros((H, W), dtype="uint8"), 1)
    wd = _make_wd(tmp_path, scan_file=scan)
    run(wd)
    res = wd.read_model(wd.georef_json, c.GeorefResult)
    assert res.method == "existing" and res.crs == "EPSG:28413" and res.rmse_m == 0
    se = res.gcps[2]
    assert (se.px, se.py) == (W, H)
    assert (se.x, se.y) == pytest.approx((13500000 + W * 10, 6800000 - H * 10))
    with rasterio.open(wd.georef_tif) as ds:
        assert ds.transform.c == pytest.approx(13500000)


def test_manual_points(tmp_path):
    wd = _make_wd(tmp_path)
    wd.gcps_points.parent.mkdir(parents=True)
    wd.gcps_points.write_text(
        "#CRS: EPSG:28413\n"
        "mapX,mapY,sourceX,sourceY,enable,dX,dY,residual\n"
        "13500000,6800000,0,0,1,0,0,0\n"
        "13508000,6800000,800,0,1,0,0,0\n"
        "13508000,6794000,800,-600,1,0,0,0\n"
        "13500000,6794000,0,-600,0,0,0,0\n"  # отключена
        "13500000,6797000,0,-300,1,0,0,0\n",
        encoding="utf-8",
    )
    run(wd)
    res = wd.read_model(wd.georef_json, c.GeorefResult)
    assert res.source == "manual" and res.method == "affine" and res.crs == "EPSG:28413"
    assert len(res.gcps) == 4
    assert (res.gcps[2].px, res.gcps[2].py) == (800, 600)
    assert res.rmse_m < 1e-3
