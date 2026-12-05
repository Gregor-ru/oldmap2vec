# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""Этап «segment» (ответственный: chat-4).

Сегментация поля карты по классам.

Вход:  00_ingest/image.tif, 01_layout/layout.json, 04_legend/legend.json (может не быть)
Выход: 05_segment/classes.tif (uint16 метки, в пикселях image.tif, без CRS),
       05_segment/segments.json (contracts.SegmentsIndex)

Классический CV: цвет в Lab. Палитра берётся из легенды (mean_lab плашек); без легенды —
цветовые кластеры (source_class="unclassified", kb_symbol_id="cluster_<N>").
Изображение обрабатывается полосами в полном разрешении (RAM < 4 ГБ).
"""

from __future__ import annotations

import math
from typing import Any

from ..workdir import WorkDir
from .hatch import HUE_NAMES, detect_hatch
from .palette import cluster_colors, estimate_paper, segment_by_palette

ACHROMATIC_AB = 7.0  # плашка ближе этого (по a, b) к бумаге — не заливка

__all__ = ["segment_by_palette", "cluster_colors", "run"]


def _body_mask(wd: WorkDir, h: int, w: int) -> Any:
    """Маска поля карты: map_body минус легенда; без layout.json — всё изображение."""
    import cv2
    import numpy as np

    from .. import contracts as c

    if not wd.layout_json.exists():
        return np.ones((h, w), bool)
    lay = wd.read_model(wd.layout_json, c.Layout)
    m = np.zeros((h, w), np.uint8)
    if len(lay.map_body) >= 3:
        pts = np.round(np.array(lay.map_body, float)).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(m, [pts], 1)
    else:
        m[:] = 1
    for x0, y0, x1, y1 in lay.legend_boxes:
        m[max(0, y0) : max(0, y1), max(0, x0) : max(0, x1)] = 0
    return m.astype(bool)


def run(wd: WorkDir, method: Any = "cv", tol: float = 14, min_share: float = 0.01, max_k: int = 12, hatch: bool = True, **opts: Any) -> None:
    import numpy as np
    import rasterio
    from PIL import Image

    from .. import contracts as c

    Image.MAX_IMAGE_PIXELS = None
    with Image.open(wd.image) as im:
        img = np.asarray(im.convert("RGB"))
    h, w = img.shape[:2]
    mask = _body_mask(wd, h, w)

    paper = estimate_paper(img) if min(h, w) >= 64 else None
    ref_ab = (paper.ref[1], paper.ref[2]) if paper is not None else (0.0, 0.0)

    legend = None
    if wd.legend_json.exists():
        legend = wd.read_model(wd.legend_json, c.LegendResult)
    palette = []
    classes = []
    if legend is not None:
        for i, it in enumerate(legend.items):
            if it.mean_lab is None or it.geometry not in (None, c.GeometryKind.area):
                continue
            lab = tuple(it.mean_lab)
            if paper is not None:
                x0, y0, x1, y1 = it.bbox
                lab = paper.correct_point(lab, (x0 + x1) / 2, (y0 + y1) / 2, w, h)
            if math.hypot(lab[1] - ref_ab[0], lab[2] - ref_ab[1]) < ACHROMATIC_AB:
                continue  # белая/серая плашка («не закрашено», контур знака) — не заливка, бумага остаётся 0
            palette.append((i + 1, lab))
            classes.append(
                c.SegmentClass(
                    value=i + 1,
                    name_ru=it.label_text,
                    mean_lab=tuple(it.mean_lab),
                    geometry=c.GeometryKind.area,
                    legend_item_id=it.id,
                    kb_symbol_id=it.kb_symbol_id,
                    source_class=it.source_class,
                    class_source=c.ClassSource.legend,
                    confidence=it.confidence,
                )
            )
    auto = not palette
    if auto:
        for n, (lab, _share) in enumerate(cluster_colors(img, mask, max_k=max_k, min_share=min_share, paper=paper), 1):
            palette.append((n, lab))
            classes.append(
                c.SegmentClass(
                    value=n,
                    mean_lab=lab,
                    geometry=c.GeometryKind.area,
                    kb_symbol_id=f"cluster_{n}",
                    source_class="unclassified",
                    class_source=c.ClassSource.auto,
                    confidence=0.3,
                )
            )

    labels = segment_by_palette(img, palette, mask=mask, tol=tol, paper=paper)
    del img
    if auto and hatch and palette:
        labels, found = detect_hatch(labels, dict(palette), mask, first_value=max(v for v, _ in palette))
        for n, (value, group, lab) in enumerate(found, 1):
            classes.append(
                c.SegmentClass(
                    value=value,
                    name_ru=f"штриховка ({HUE_NAMES[group]})",
                    mean_lab=lab,
                    geometry=c.GeometryKind.area,
                    kb_symbol_id=f"hatch_{n}",
                    source_class="unclassified",
                    class_source=c.ClassSource.auto,
                    confidence=0.2,
                )
            )
    wd.classes_tif.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        wd.classes_tif, "w", driver="GTiff", height=h, width=w, count=1, dtype="uint16",
        compress="deflate", tiled=True, blockxsize=256, blockysize=256,
    ) as dst:
        dst.write(labels, 1)
    wd.write_model(wd.segments_json, c.SegmentsIndex(classes=classes))
