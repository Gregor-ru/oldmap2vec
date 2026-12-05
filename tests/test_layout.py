# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
import numpy as np
import synth
from PIL import Image

from oldmap2vec.contracts import Layout
from oldmap2vec.ingest import run as ingest
from oldmap2vec.layout import detect_frame, find_swatches
from oldmap2vec.layout import run as layout
from oldmap2vec.workdir import WorkDir


def _plan(tmp_path, legend=True):
    p = tmp_path / "plan.png"
    truth = synth.landuse_plan(p, with_legend=legend)
    return p, truth, np.asarray(Image.open(p).convert("RGB"))


def test_detect_frame(tmp_path):
    _, truth, img = _plan(tmp_path)
    corners = detect_frame(img)
    assert corners is not None and len(corners) == 4
    assert np.abs(np.asarray(corners) - truth["_frame"]).max() <= 6


def test_detect_frame_none_on_blank():
    assert detect_frame(np.full((400, 600, 3), 245, np.uint8)) is None


def test_find_swatches(tmp_path):
    _, _, img = _plan(tmp_path)
    found = sorted(find_swatches(img), key=lambda b: b[1])
    expected = synth.legend_swatch_boxes()
    assert len(found) == len(expected), found
    for f, e in zip(found, expected):
        assert np.abs(np.subtract(f, e)).max() <= 5


def test_no_swatches_without_legend(tmp_path):
    _, _, img = _plan(tmp_path, legend=False)
    assert find_swatches(img) == []


def test_run_writes_layout(tmp_path):
    p, truth, _ = _plan(tmp_path)
    wd = WorkDir(tmp_path / "w")
    ingest(wd, scan=p)
    layout(wd)
    lay = wd.read_model(wd.layout_json, Layout)
    assert len(lay.legend_boxes) == 4
    xs = [x for x, _ in lay.map_body]
    ys = [y for _, y in lay.map_body]
    assert abs(min(xs) - synth.FRAME[0]) <= 6 and abs(max(xs) - synth.FRAME[2]) <= 6
    assert abs(min(ys) - synth.FRAME[1]) <= 6 and abs(max(ys) - synth.FRAME[3]) <= 6
    assert lay.margin_text_boxes, "зарамочный текст (заголовок) не найден"
