# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Прогон на реальных сканах из samples/ (см. samples/README.md)."""
import geopandas as gpd
import numpy as np
import pytest
from pyproj import Transformer
from typer.testing import CliRunner

from oldmap2vec import contracts as c
from oldmap2vec.cli import app
from oldmap2vec.workdir import WorkDir

pytestmark = [pytest.mark.ocr, pytest.mark.realdata]
M = 1 / 60


def _run(sample, name, tmp_path_factory):
    scan = sample(name)
    wd = WorkDir(tmp_path_factory.mktemp(name.split(".")[0]) / "work")
    res = CliRunner().invoke(app, ["run", str(scan), str(wd.root)])
    assert res.exit_code == 0, res.output
    return wd


@pytest.fixture(scope="module")
def nizhnevartovsk(tmp_path_factory, request):
    from conftest import SAMPLES

    def sample(n):
        p = SAMPLES / n
        if not p.exists():
            pytest.skip(n)
        return p

    return _run(sample, "nizhnevartovsk_1979.gif", tmp_path_factory)


@pytest.fixture(scope="module")
def bombay(tmp_path_factory):
    from conftest import SAMPLES

    return _run(lambda n: SAMPLES / n, "topo_E-43-VII_1954.jpg", tmp_path_factory)


@pytest.fixture(scope="module")
def karkaraly(tmp_path_factory):
    from conftest import SAMPLES

    return _run(lambda n: SAMPLES / n, "landuse_karkaraly_1899.png", tmp_path_factory)


def _corner_error_deg(wd, west, south, east, north):
    lay = wd.read_model(wd.layout_json, c.Layout)
    geo = wd.read_model(wd.georef_json, c.GeorefResult)
    from oldmap2vec.georef.transform import fit_transform

    t = fit_transform([(g.px, g.py) for g in geo.gcps], [(g.x, g.y) for g in geo.gcps], geo.method if geo.method != "existing" else "affine")
    xy = t.apply(np.asarray(lay.frame_corners))
    lon, lat = Transformer.from_crs(geo.crs, "EPSG:4284", always_xy=True).transform(xy[:, 0], xy[:, 1])
    want = np.array([[west, north], [east, north], [east, south], [west, south]])
    return np.abs(np.c_[lon, lat] - want).max()


# --- топокарта без легенды (1979, сдвоенный лист севернее 60°) --------------


def test_nv_meta(nizhnevartovsk):
    m = nizhnevartovsk.read_model(nizhnevartovsk.meta_json, c.SheetMeta)
    assert m.map_type == c.MapType.topo
    assert m.year_edition == 1979
    assert m.scale == 100000
    # на рамке подписан СЕВЕРНЫЙ сосед P-43-103,104 — его нельзя принять за свой лист
    assert m.nomenclature == "P-43-115,116"


def test_nv_georef(nizhnevartovsk):
    g = nizhnevartovsk.read_model(nizhnevartovsk.georef_json, c.GeorefResult)
    assert g.crs == "EPSG:28413"
    assert g.rmse_m is not None and g.rmse_m < 100
    assert _corner_error_deg(nizhnevartovsk, 75.0, 60 + 40 * M, 76.0, 61.0) < 0.005


def test_nv_vector(nizhnevartovsk):
    res = gpd.read_file(nizhnevartovsk.result_gpkg, layer="areas")
    assert len(res) >= 50
    assert res.crs.to_epsg() == 28413
    assert res.is_valid.all()
    assert (nizhnevartovsk.export_dir / "geojson").exists()


# --- топокарта 1:200 000, 1954 ----------------------------------------------


def test_bombay_meta_and_georef(bombay):
    m = bombay.read_model(bombay.meta_json, c.SheetMeta)
    assert m.nomenclature == "E-43-VII"
    assert m.year_edition == 1954
    assert m.scale == 200000
    g = bombay.read_model(bombay.georef_json, c.GeorefResult)
    assert g.crs == "EPSG:28413"
    assert _corner_error_deg(bombay, 72.0, 18 + 40 * M, 73.0, 19 + 20 * M) < 0.01


# --- карта землепользования с легендой (1899) -------------------------------


def test_karkaraly_meta(karkaraly):
    m = karkaraly.read_model(karkaraly.meta_json, c.SheetMeta)
    assert m.map_type == c.MapType.landuse
    assert m.year_survey == 1899


def test_karkaraly_legend(karkaraly):
    lg = karkaraly.read_model(karkaraly.legend_json, c.LegendResult)
    assert len(lg.items) >= 3
    # голубая, жёлтая и зелёная плашки (прикочевочные территории, кузеу, джайляу)
    hues = []
    for it in lg.items:
        L, a, b = it.mean_lab
        hues.append("blue" if b < -5 else "yellow" if b > 25 and a < 10 else "green" if a < -8 else "other")
    assert {"blue", "yellow", "green"} <= set(hues), hues
    assert any(it.label_text and "кузеу" in it.label_text.lower() for it in lg.items)


def test_karkaraly_areas(karkaraly):
    res = gpd.read_file(karkaraly.result_gpkg, layer="areas")
    from_legend = res[res["cls_source"] == "legend"]
    assert from_legend["symbol_id"].nunique() >= 3
    # большая часть закрашенной территории классифицирована по легенде
    assert from_legend.area.sum() > 0.6 * res.area.sum()


# --- точечные проверки разметки (правда выверена вручную по вырезкам скана) ----


def _probe(wd, x, y, r=15):
    """Преобладающая метка classes.tif в окне (2r+1)² вокруг пикселя скана."""
    import rasterio

    with rasterio.open(wd.classes_tif) as ds:
        win = ds.read(1, window=((y - r, y + r + 1), (x - r, x + r + 1)))
    vals, counts = np.unique(win, return_counts=True)
    return int(vals[counts.argmax()])


def _value_lab(wd):
    seg = wd.read_model(wd.segments_json, c.SegmentsIndex)
    lg = wd.read_model(wd.legend_json, c.LegendResult)
    by_id = {i.id: i for i in lg.items}
    out = {}
    for s in seg.classes:
        lab = s.mean_lab or (by_id[s.legend_item_id].mean_lab if s.legend_item_id in by_id else None)
        out[s.value] = lab
    return out


KARKARALY_PAPER = [(1500, 150), (75, 750), (500, 2000), (2975, 1300)]
KARKARALY_FILL = {
    "blue": [(2375, 750), (1650, 1375)],
    "yellow": [(2790, 315), (1725, 1825)],
    "green": [(875, 625), (2250, 1325)],
}


@pytest.mark.parametrize("pt", KARKARALY_PAPER)
def test_karkaraly_paper_not_classified(karkaraly, pt):
    # бумага за пределами карты не должна получать класс (белые плашки легенды — это не заливка)
    assert _probe(karkaraly, *pt) == 0


@pytest.mark.parametrize("hue", list(KARKARALY_FILL))
def test_karkaraly_fill_probes(karkaraly, hue):
    labs = _value_lab(karkaraly)
    for pt in KARKARALY_FILL[hue]:
        v = _probe(karkaraly, *pt)
        assert v != 0, (hue, pt)
        L, a, b = labs[v]
        got = "blue" if b < -3 else "yellow" if b > 25 else "green" if a < -8 else "other"
        assert got == hue, (hue, pt, labs[v])


NV_FOREST = [(200, 1400), (3800, 1720)]
NV_SWAMP = [(1320, 1840), (220, 360)]  # болота: голубая штриховка по белому
NV_WATER = [(2356, 2293), (2735, 166)]  # озеро Круглое, Обь


def test_nv_forest_one_class(nizhnevartovsk):
    vals = {_probe(nizhnevartovsk, *p) for p in NV_FOREST}
    assert len(vals) == 1 and 0 not in vals, vals


def test_nv_water_separate(nizhnevartovsk):
    forest = _probe(nizhnevartovsk, *NV_FOREST[0])
    for p in NV_WATER:
        v = _probe(nizhnevartovsk, *p)
        assert v not in (0, forest), p


def test_nv_swamp_hatching_detected(nizhnevartovsk):
    forest = _probe(nizhnevartovsk, *NV_FOREST[0])
    vals = {_probe(nizhnevartovsk, *p) for p in NV_SWAMP}
    assert 0 not in vals and forest not in vals, vals
    assert len(vals) == 1, "оба болота должны попасть в один класс"
