# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Чтение проекта Easy Trace с готовой разметкой (локальные данные, в git не входят)."""
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parents[1] / "unknown_data"
JET = DATA / "зыковский.jet"

pytestmark = [
    pytest.mark.realdata,
    pytest.mark.skipif(not JET.exists(), reason="нет локальных данных unknown_data/"),
]


@pytest.fixture(scope="module")
def proj():
    from oldmap2vec.io.easytrace import read_jet

    return read_jet(JET)


def test_header(proj):
    assert proj.version.startswith("8.65")
    xmin, ymin, xmax, ymax = proj.extent
    assert 2_180_000 < xmin < xmax < 2_210_000
    assert 460_000 < ymin < ymax < 490_000
    assert any("43-2" in r for r in proj.rasters)


# Контуры почв студент собрал автотрассировкой (ScanPlgn) в слой «Зыковский_полигоны»;
# слой «Почвы_полигоны» в этом проекте пустой (проверено по таблице слоёв).
SOIL = "Зыковский_полигоны"
BORDER = "Зыковский_границы_43-2"


def test_soil_polygons(proj):
    g = proj.layers[SOIL]
    assert len(g) >= 50, len(g)
    assert set(g.geom_type) <= {"Polygon", "MultiPolygon"}
    assert g.is_valid.mean() > 0.95
    xmin, ymin, xmax, ymax = proj.extent
    bx = g.total_bounds
    tol = 50
    assert bx[0] >= xmin - tol and bx[1] >= ymin - tol and bx[2] <= xmax + tol and bx[3] <= ymax + tol
    # контуры почв покрывают значимую часть территории и почти не перекрываются
    union = g.union_all() if hasattr(g, "union_all") else g.unary_union
    assert union.area > 0.3 * (xmax - xmin) * (ymax - ymin)
    assert g.area.sum() < 1.1 * union.area


def test_attribute_schema(proj):
    # поля из зыковский.VDB
    assert {"name", "name_soil", "form", "raion"} <= set(proj.layers[BORDER].columns)
    assert "nom" in proj.layers["Почвы_полигоны"].columns


def test_border_matches_soil_union(proj):
    border = proj.layers[BORDER].geometry.iloc[0]
    soil = proj.layers[SOIL]
    union = soil.union_all() if hasattr(soil, "union_all") else soil.unary_union
    assert abs(border.area - union.area) / border.area < 0.01


def test_raster_georeference(proj):
    # скан 13190×14072 px, 300 dpi, 1:10 000 → 0.8467 м/px, левый верхний угол = (xmin, ymax)
    x0, dx, rx, y0, ry, dy = proj.raster_geotransform
    xmin, ymin, xmax, ymax = proj.extent
    assert (x0, y0) == pytest.approx((xmin, ymax), abs=0.01)
    assert dx == pytest.approx(0.8467, abs=1e-3) and dy == pytest.approx(-0.8467, abs=1e-3)
    assert rx == 0 and ry == 0


@pytest.mark.xfail(
    strict=True,
    reason="значения атрибутов (name_soil и др.) хранятся в папке DB\\ проекта, её нет в выгрузке; .VDB — только схема",
)
def test_attribute_values(proj):
    vals = [v for col in ("name_soil", "name") for v in proj.layers[BORDER][col].dropna().astype(str) if v.strip()]
    assert vals and any(any("а" <= ch <= "я" for ch in v.lower()) for v in vals)


def test_to_gpkg(tmp_path):
    import geopandas as gpd

    from oldmap2vec.io.easytrace import jet_to_gpkg

    out = tmp_path / "zyk.gpkg"
    layers = jet_to_gpkg(JET, out)
    assert SOIL in layers
    g = gpd.read_file(out, layer=SOIL)
    assert len(g) >= 50
