# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Этап segment на синтетическом плане: с легендой и без."""
import numpy as np
import pytest
import synth
from skimage.color import rgb2lab

from oldmap2vec import contracts as c
from oldmap2vec import ingest, segment
from oldmap2vec.workdir import WorkDir

NAMES = list(synth.CLASSES)


def _lab(rgb):
    return tuple(float(v) for v in rgb2lab(np.array([[rgb]], np.uint8) / 255.0)[0, 0])


def make_wd(tmp_path, with_legend=True):
    scan = tmp_path / "plan.png"
    truth = synth.landuse_plan(scan, with_legend=with_legend)
    wd = WorkDir(tmp_path / "work")
    ingest.run(wd, scan=scan)
    boxes = synth.legend_swatch_boxes()
    wd.write_model(
        wd.layout_json,
        c.Layout(
            map_body=[tuple(p) for p in truth["_frame"]],
            legend_boxes=boxes if with_legend else [],
        ),
    )
    if with_legend:
        items = [
            c.LegendItem(
                id=f"L{i + 1:02d}",
                bbox=boxes[i],
                label_text=synth.CLASSES[n][1],
                geometry=c.GeometryKind.area,
                mean_lab=_lab(synth.CLASSES[n][0]),
                source_class=n,
                kb_symbol_id=f"kb_{n}",
                confidence=0.9,
            )
            for i, n in enumerate(NAMES)
        ]
        wd.write_model(wd.legend_json, c.LegendResult(items=items))
    return wd, truth


def _iou(a, b):
    return (a & b).sum() / (a | b).sum()


def read_classes(wd):
    import rasterio

    with rasterio.open(wd.classes_tif) as s:
        assert s.dtypes[0] == "uint16"
        return s.read(1)


def test_run_with_legend(tmp_path):
    wd, truth = make_wd(tmp_path)
    segment.run(wd)
    lab = read_classes(wd)
    info = wd.sheet()
    assert lab.shape == (info.height, info.width)
    idx = wd.read_model(wd.segments_json, c.SegmentsIndex)
    assert [k.source_class for k in idx.classes] == NAMES
    assert all(k.class_source == c.ClassSource.legend for k in idx.classes)
    for k in idx.classes:
        assert _iou(lab == k.value, truth[k.source_class]) > 0.9, k.source_class
    # вне поля карты и в легенде — фон
    assert lab[:, 1320:].max() == 0
    assert lab[:80, :].max() == 0


def test_run_without_legend_clusters(tmp_path):
    wd, truth = make_wd(tmp_path, with_legend=False)
    segment.run(wd)
    lab = read_classes(wd)
    idx = wd.read_model(wd.segments_json, c.SegmentsIndex)
    assert len(idx.classes) == 4
    assert all(k.source_class == "unclassified" and k.class_source == c.ClassSource.auto for k in idx.classes)
    assert {k.kb_symbol_id for k in idx.classes} == {f"cluster_{i}" for i in range(1, 5)}
    for n in NAMES:
        best = max(_iou(lab == k.value, truth[n]) for k in idx.classes)
        assert best > 0.9, n


def test_run_without_layout(tmp_path):
    wd, _ = make_wd(tmp_path)
    wd.layout_json.unlink()
    segment.run(wd)
    assert read_classes(wd).max() > 0


pytestmark = pytest.mark.filterwarnings("ignore")


def _hatch_map():
    img = np.full((420, 640, 3), synth.PAPER, np.uint8)
    img[20:400, 20:300] = synth.CLASSES["forest"][0]  # заливка
    img[60:120, 340:400] = synth.CLASSES["water"][0]  # озеро
    img[20:400, 440:620] = synth.PAPER
    for y in range(30, 390, 8):  # горизонтальная штриховка (2 px) по бумаге
        img[y : y + 2, 440:620] = (70, 120, 200)
    return img


def test_hatch_detected_as_one_class():
    from oldmap2vec.segment.hatch import detect_hatch
    from oldmap2vec.segment.palette import to_lab

    img = _hatch_map()
    clusters = segment.cluster_colors(img, min_share=0.005)
    pal = [(i + 1, lab) for i, (lab, _) in enumerate(clusters)]
    labels = segment.segment_by_palette(img, pal)
    out, found = detect_hatch(labels, dict(pal), first_value=len(pal))
    assert len(found) == 1  # одна (голубая) группа
    v = found[0][0]
    probe = lambda y, x: np.bincount(out[y - 15 : y + 16, x - 15 : x + 16].ravel()).argmax()  # noqa: E731
    assert probe(200, 530) == v and probe(200, 480) == v and probe(300, 580) == v
    forest, lake = probe(200, 150), probe(90, 370)
    assert v not in (0, forest, lake) and forest != 0 and lake != 0
    assert to_lab(img[:1, :1]).shape == (1, 1, 3)


def test_uneven_illumination():
    """Градиент освещения по бумаге и заливкам: бумага остаётся 0, заливки находятся по палитре эталона."""
    img, truth = synth.color_blocks(h=300, w=400)
    gain = np.linspace(1.0, 0.72, img.shape[0])[:, None, None]
    shaded = np.clip(img * gain, 0, 255).astype(np.uint8)
    pal = [(i + 1, _lab(synth.CLASSES[n][0])) for i, n in enumerate(["arable", "forest", "water"])]
    labels = segment.segment_by_palette(shaded, pal, tol=14)
    inner = np.zeros(truth.shape, bool)
    inner[30:270, :] = True
    assert (labels == truth)[inner].mean() > 0.9
    assert labels[:15].max() == 0 and labels[285:].max() == 0
