# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
import geopandas as gpd
import pytest
from shapely.geometry import LineString, box

from oldmap2vec import contracts as c
from oldmap2vec.export import FORMATS, export_result


@pytest.fixture
def result_gpkg(tmp_path):
    p = tmp_path / "result.gpkg"
    base = {f: "" for f in c.RESULT_FIELDS if f != "confidence"}
    areas = gpd.GeoDataFrame(
        [dict(base, src_class="arable", name_ru="Пашня", confidence=0.9), dict(base, src_class="forest", name_ru="Лес смешанный", confidence=0.8)],
        geometry=[box(13510000, 6760000, 13511000, 6761000), box(13511000, 6760000, 13512000, 6761000)],
        crs="EPSG:28413",
    )
    lines = gpd.GeoDataFrame([dict(base, src_class="road", name_ru="Дорога", confidence=0.7)],
                             geometry=[LineString([(13510000, 6760000), (13512000, 6761000)])], crs="EPSG:28413")
    areas.to_file(p, layer="areas")
    lines.to_file(p, layer="lines")
    return p


def test_all_formats(tmp_path, result_gpkg):
    out = export_result(result_gpkg, tmp_path / "out", formats=list(FORMATS))
    assert set(out) == set(FORMATS)
    for fmt, files in out.items():
        assert files and all(f.exists() and f.stat().st_size > 0 for f in files), fmt


@pytest.mark.parametrize("fmt", ["gpkg", "shp", "geojson", "mif", "tab", "fgb"])
def test_cyrillic_roundtrip(tmp_path, result_gpkg, fmt):
    out = export_result(result_gpkg, tmp_path / "out", formats=[fmt])
    areas = [f for f in out[fmt] if "areas" in f.name or fmt == "gpkg"][0]
    kw = {"layer": "areas"} if fmt == "gpkg" else {}
    g = gpd.read_file(areas, **kw)
    names = set(g["name_ru"])
    assert {"Пашня", "Лес смешанный"} <= names


def test_geojson_kml_wgs84(tmp_path, result_gpkg):
    out = export_result(result_gpkg, tmp_path / "out", formats=["geojson", "kml"])
    for fmt in ("geojson", "kml"):
        g = gpd.read_file([f for f in out[fmt] if "areas" in f.name][0])
        minx, miny, maxx, maxy = g.total_bounds
        assert 70 < minx < 80 and 55 < miny < 65, (fmt, g.total_bounds)


def test_cp1251(tmp_path, result_gpkg):
    out = export_result(result_gpkg, tmp_path / "out", formats=["mif"], encoding="CP1251")
    mid = [f for f in out["mif"] if f.suffix.lower() == ".mid" and "areas" in f.name][0]
    assert "Пашня".encode("cp1251") in mid.read_bytes()


def test_unknown_format(tmp_path, result_gpkg):
    with pytest.raises(ValueError):
        export_result(result_gpkg, tmp_path / "out", formats=["sxf"])
