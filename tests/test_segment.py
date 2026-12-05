# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
import numpy as np
import synth
from skimage.color import rgb2lab

from oldmap2vec.segment import cluster_colors, segment_by_palette


def _lab(rgb):
    return tuple(rgb2lab(np.array([[rgb]], np.uint8) / 255.0)[0, 0])


def test_segment_by_palette():
    img, truth = synth.color_blocks()
    palette = [(i + 1, _lab(synth.CLASSES[c][0])) for i, c in enumerate(["arable", "forest", "water"])]
    labels = segment_by_palette(img, palette, mask=None, tol=12)
    assert labels.shape == truth.shape and labels.dtype == np.uint16
    inner = np.zeros_like(truth, bool)
    inner[30:270, :] = True
    agree = (labels == truth)[inner].mean()
    assert agree > 0.97, agree  # линии и подписи поверх заливки тоже отнесены к своей области


def test_mask_respected():
    img, _ = synth.color_blocks()
    mask = np.zeros(img.shape[:2], bool)
    mask[:, :100] = True
    labels = segment_by_palette(img, [(1, _lab(synth.CLASSES["arable"][0]))], mask=mask, tol=12)
    assert labels[:, 100:].max() == 0


def test_cluster_colors_finds_three():
    img, _ = synth.color_blocks()
    clusters = cluster_colors(img, mask=None)
    assert len(clusters) == 3, clusters  # бумага и чёрная краска не кластеры
    want = [_lab(synth.CLASSES[c][0]) for c in ["arable", "forest", "water"]]
    for w in want:
        assert min(np.linalg.norm(np.subtract(c[0], w)) for c in clusters) < 5
    assert all(0 < share <= 1 for _, share in clusters)
