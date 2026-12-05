# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""Этап layout: поле карты, углы рамки, плашки легенды, блоки зарамочного текста."""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

from ..workdir import WorkDir

BBox = Tuple[int, int, int, int]


def load_image(wd: WorkDir):
    """image.tif → ndarray RGB."""
    import numpy as np
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    with Image.open(wd.image) as im:
        return np.asarray(im.convert("RGB"))


def margin_strips(shape: Tuple[int, int], corners: Optional[List[Tuple[float, float]]]) -> List[BBox]:
    """Полосы «зарамки»: вне рамки или (если рамки нет) края изображения."""
    h, w = shape[:2]
    if corners is not None:
        xs = [p[0] for p in corners]
        ys = [p[1] for p in corners]
        x_l, t, r, b = int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))
        pad = 2
        strips = [(0, 0, w, t - pad), (0, b + pad, w, h), (0, t, x_l - pad, b), (r + pad, t, w, b)]
    else:
        strips = [(0, 0, w, int(0.22 * h)), (0, int(0.9 * h), w, h)]
    return [s for s in strips if s[2] - s[0] >= 12 and s[3] - s[1] >= 12]


def find_margin_text(img: Any, corners: Optional[List[Tuple[float, float]]], legend: List[BBox]) -> List[BBox]:
    from .margins import good_word, merge_boxes, ocr_words

    boxes: List[BBox] = []
    for s in margin_strips(img.shape, corners):
        vertical = (s[3] - s[1]) > 3 * (s[2] - s[0])
        rots = (0, 90, 270) if vertical else (0,)
        for rot in rots:
            for w in ocr_words(img, s, psm=11 if corners is not None else 6, rotate=rot):
                if good_word(w):
                    boxes.append(w.box)
    # подписи легенды — не зарамка
    def in_legend(b: BBox) -> bool:
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        return any(g[0] - 5 <= cx <= g[2] + 400 and g[1] - 40 <= cy <= g[3] + 40 for g in legend)

    boxes = [b for b in boxes if not in_legend(b)]
    if not boxes:
        return []
    heights = sorted(b[3] - b[1] for b in boxes)
    gap = max(10, int(1.2 * heights[len(heights) // 2]))
    return merge_boxes(boxes, gap)


def run_layout(wd: WorkDir, **opts: Any) -> None:
    from ..contracts import Layout
    from . import detect_frame, find_swatches

    img = load_image(wd)
    h, w = img.shape[:2]
    corners = detect_frame(img)
    legend = find_swatches(img)
    try:
        margin = find_margin_text(img, corners, legend)
    except Exception:
        margin = []
    body = corners if corners is not None else [(0.0, 0.0), (float(w), 0.0), (float(w), float(h)), (0.0, float(h))]
    lay = Layout(map_body=[(float(x), float(y)) for x, y in body], frame_corners=corners, legend_boxes=legend, margin_text_boxes=margin)
    wd.write_model(wd.layout_json, lay)
