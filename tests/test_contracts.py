# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
import pytest

from oldmap2vec import contracts as c
from oldmap2vec.workdir import WorkDir


def test_roundtrip_all_models(tmp_path):
    wd = WorkDir(tmp_path)
    models = [
        (wd.layout_json, c.Layout(map_body=[(0, 0), (10, 0), (10, 10), (0, 10)])),
        (wd.meta_json, c.SheetMeta(map_type=c.MapType.topo, nomenclature="N-37-56-А-б", scale=25000)),
        (wd.georef_json, c.GeorefResult(crs="EPSG:28407", method="affine", gcps=[c.GCP(px=1, py=2, x=3, y=4)])),
        (wd.legend_json, c.LegendResult(items=[c.LegendItem(id="L01", bbox=(0, 0, 5, 5))])),
        (wd.segments_json, c.SegmentsIndex(classes=[c.SegmentClass(value=1, geometry=c.GeometryKind.area)])),
    ]
    for path, m in models:
        wd.write_model(path, m)
        assert wd.read_model(path, type(m)) == m


def test_missing_input_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="предыдущий этап"):
        WorkDir(tmp_path).sheet()


def test_result_fields_fit_shapefile():
    assert all(len(f) <= 10 for f in c.RESULT_FIELDS)
