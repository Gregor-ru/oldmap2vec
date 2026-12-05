# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
import geopandas as gpd
import pyogrio
from shapely.geometry import box

from oldmap2vec import contracts as c
from oldmap2vec.classify import run as classify
from oldmap2vec.workdir import WorkDir


def _raw(wd: WorkDir):
    wd.raw_gpkg.parent.mkdir(parents=True, exist_ok=True)
    gdf = gpd.GeoDataFrame(
        {
            "src_class": ["arable", "legend_L05", "unclassified"],
            "symbol_id": ["L01", "L05", "cluster_2"],
            "cls_source": ["legend", "legend", "kb"],
            "confidence": [0.9, 0.8, 0.3],
        },
        geometry=[box(0, 0, 10, 10), box(10, 0, 20, 10), box(20, 0, 30, 10)],
        crs="EPSG:28413",
    )
    gdf.to_file(wd.raw_gpkg, layer="areas", driver="GPKG")
    wd.write_model(
        wd.legend_json,
        c.LegendResult(
            kb_edition=None,
            items=[
                c.LegendItem(id="L01", bbox=(0, 0, 1, 1), label_text="Пашня", source_class="arable", confidence=0.9),
                c.LegendItem(id="L05", bbox=(0, 0, 1, 1), label_text="Кузеу", source_class="legend_L05", confidence=0.8),
            ],
        ),
    )
    wd.write_model(wd.sheet_json, c.SheetInfo(sheet_id="s1", scan_file="x.png", width=10, height=10))


def test_classify_fills_targets(tmp_path):
    wd = WorkDir(tmp_path)
    _raw(wd)
    classify(wd)
    layers = {name for name, _ in pyogrio.list_layers(wd.result_gpkg)}
    assert set(c.RESULT_LAYERS) <= layers
    res = gpd.read_file(wd.result_gpkg, layer="areas")
    assert list(res.columns[:-1]) == list(c.RESULT_FIELDS)
    r = res.set_index("symbol_id")
    assert r.loc["L01", "name_ru"] == "Пашня"
    assert r.loc["L01", "osm_tags"] == "landuse=farmland"
    assert r.loc["L01", "corine"] == "211"
    assert r.loc["L05", "name_ru"] == "Кузеу"  # класс из легенды без аналога в crosswalk
    assert r.loc["cluster_2", "review"] == c.ReviewStatus.needs_review.value
    assert r.loc["L01", "review"] == c.ReviewStatus.auto.value
    assert (res["sheet_id"] == "s1").all()
    assert res.crs.to_epsg() == 28413
