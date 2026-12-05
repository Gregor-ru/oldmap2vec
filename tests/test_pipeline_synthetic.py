# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Сквозной прогон на синтетическом плане колхоза с легендой."""
import geopandas as gpd
import numpy as np
import pytest
import synth
from typer.testing import CliRunner

from oldmap2vec import contracts as c
from oldmap2vec.cli import app
from oldmap2vec.pipeline import stage_status
from oldmap2vec.workdir import WorkDir

pytestmark = pytest.mark.ocr


@pytest.fixture(scope="module")
def done(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("synth")
    scan = tmp / "plan.png"
    truth = synth.landuse_plan(scan)
    wd = WorkDir(tmp / "work")
    res = CliRunner().invoke(app, ["run", str(scan), str(wd.root)])
    assert res.exit_code == 0, res.output
    return wd, truth


def test_all_stages_done(done):
    wd, _ = done
    assert all(stage_status(wd).values()), stage_status(wd)


def test_meta(done):
    wd, _ = done
    m = wd.read_model(wd.meta_json, c.SheetMeta)
    assert m.map_type == c.MapType.landuse
    assert m.year_edition == 1965
    assert m.scale == 10000


def test_no_georef_is_ok(done):
    wd, _ = done
    g = wd.read_model(wd.georef_json, c.GeorefResult)
    assert g.method == "none" and g.crs is None


def test_legend(done):
    wd, _ = done
    lg = wd.read_model(wd.legend_json, c.LegendResult)
    assert sorted(i.source_class for i in lg.items) == sorted(synth.CLASSES)


@pytest.mark.parametrize("cls", list(synth.CLASSES))
def test_areas_match_truth(done, cls):
    wd, truth = done
    res = gpd.read_file(wd.result_gpkg, layer="areas")
    got = res[res["src_class"] == cls]
    assert len(got), f"нет объектов класса {cls}"
    assert (got["cls_source"] == "legend").all()
    # правда в пикселях скана (привязки нет → координаты = пиксели, ось y вниз)
    from rasterio.features import shapes
    from shapely.geometry import shape
    from shapely.ops import unary_union

    m = truth[cls].astype(np.uint8)
    truth_geom = unary_union([shape(g) for g, v in shapes(m, mask=m.astype(bool)) if v == 1])
    union = unary_union(list(got.geometry))
    inter = union.intersection(truth_geom).area
    iou = inter / (union.area + truth_geom.area - inter)
    assert iou > 0.85, (cls, iou)


def test_exports_and_report(done):
    wd, _ = done
    assert (wd.export_dir / "gpkg").exists()
    html = wd.report_html.read_text(encoding="utf-8")
    for _, label in synth.CLASSES.values():
        assert label in html
