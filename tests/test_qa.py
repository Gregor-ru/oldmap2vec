# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
import geopandas as gpd
import pytest
from PIL import Image
from shapely.geometry import box

from oldmap2vec import contracts as c
from oldmap2vec.qa import run
from oldmap2vec.workdir import WorkDir

pytestmark = pytest.mark.geo


def test_report_minimal(tmp_path):
    wd = WorkDir(tmp_path)
    wd.write_model(wd.sheet_json, c.SheetInfo(sheet_id="T-1", scan_file="x.tif", width=100, height=80))
    wd.preview.parent.mkdir(parents=True)
    Image.new("RGB", (100, 80), (200, 200, 180)).save(wd.preview)
    wd.result_gpkg.parent.mkdir(parents=True)
    base = {f: "" for f in c.RESULT_FIELDS if f != "confidence"}
    gdf = gpd.GeoDataFrame(
        [dict(base, src_class="arable", name_ru="Пашня", confidence=0.9, review="needs_review"),
         dict(base, src_class="forest", name_ru="Лес", confidence=0.8)],
        geometry=[box(0, 0, 10, 10), box(10, 0, 30, 10)], crs="EPSG:28413")
    gdf.to_file(wd.result_gpkg, layer="areas")
    run(wd)
    html = wd.report_html.read_text(encoding="utf-8")
    assert "Пашня" in html and "Лес" in html and "T-1" in html


def test_report_empty_workdir(tmp_path):
    wd = WorkDir(tmp_path / "empty")
    wd.root.mkdir()
    run(wd)
    assert "нет данных" in wd.report_html.read_text(encoding="utf-8")
