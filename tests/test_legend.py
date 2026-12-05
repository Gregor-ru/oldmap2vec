# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
import numpy as np
import pytest
import synth
from PIL import Image

from oldmap2vec.legend import extract_items, match_label


@pytest.mark.parametrize(
    "text,cls",
    [
        ("Пашня", "arable"),
        ("Сенокосы", "hayfield"),
        ("Лес", "forest"),
        ("Лѣсъ", "forest"),  # дореформенная орфография
        ("Болота", "wetland"),
        ("Озера пресные", "water"),
        ("Озёра", "water"),
        ("Пастбища", "pasture"),
    ],
)
def test_match_label(text, cls):
    sc, conf = match_label(text)
    assert sc == cls
    assert conf >= 0.6


@pytest.mark.parametrize("text", ["xyz qwerty", "", "Прикочевочные территории и №№ общинных групп"])
def test_match_label_unknown(text):
    sc, conf = match_label(text)
    assert sc is None and conf == 0.0


def _lab(rgb):
    from skimage.color import rgb2lab

    return rgb2lab(np.array([[rgb]], np.uint8) / 255.0)[0, 0]


@pytest.mark.ocr
def test_extract_items(tmp_path):
    p = tmp_path / "plan.png"
    synth.landuse_plan(p)
    img = np.asarray(Image.open(p).convert("RGB"))
    items = extract_items(img, synth.legend_swatch_boxes())
    assert len(items) == 4
    for item, (cls, (rgb, label)) in zip(items, synth.CLASSES.items()):
        assert np.linalg.norm(np.subtract(item.mean_lab, _lab(rgb))) < 4
        assert item.label_text and label.lower() in item.label_text.lower()
        assert item.source_class == cls
        assert item.confidence >= 0.6
