# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""Плашки легенды: цвет и OCR подписи справа."""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

from ..contracts import BBox, GeometryKind, LegendItem
from .labels import match_label


def swatch_lab(img: Any, box: BBox) -> Optional[Tuple[float, float, float]]:
    """Медиана цвета внутри плашки (без обводки) в Lab."""
    import numpy as np
    from skimage.color import rgb2lab

    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    m = max(2, int(round(min(w, h) * 0.2)))
    if w - 2 * m < 2 or h - 2 * m < 2:
        m = max(0, min(w, h) // 4)
    patch = np.asarray(img)[y0 + m : y1 - m, x0 + m : x1 - m]
    if patch.size == 0:
        patch = np.asarray(img)[y0:y1, x0:x1]
    if patch.size == 0:
        return None
    rgb = np.median(patch.reshape(-1, patch.shape[-1])[:, :3], axis=0)
    lab = rgb2lab((rgb / 255.0).reshape(1, 1, 3))[0, 0]
    return (float(lab[0]), float(lab[1]), float(lab[2]))


def _ink_mask(gray: Any, h: int) -> Any:
    """Тёмные пиксели без длинных линий (сетка, фигурные скобки, складки)."""
    import cv2
    import numpy as np

    bg = np.median(gray)
    ink = (gray < bg - 40).astype(np.uint8)
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, h * 2), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(10, int(gray.shape[0] * 0.8))))
    lines = cv2.dilate(cv2.morphologyEx(ink, cv2.MORPH_OPEN, hk), np.ones((3, 3), np.uint8))
    lines |= cv2.dilate(cv2.morphologyEx(ink, cv2.MORPH_OPEN, vk), np.ones((3, 3), np.uint8))
    return (ink & (1 - lines)).astype(bool)


def _label_strip(img: Any, box: BBox, boxes: List[BBox]) -> Optional[Tuple[int, int, int, int]]:
    import numpy as np

    arr = np.asarray(img)
    H, W = arr.shape[:2]
    x0, y0, x1, y1 = box
    h = max(1, y1 - y0)
    top = max(0, y0 - h // 6)
    bottom = min(H, y1 + h // 6)
    for o in boxes:  # не залезать на соседние плашки по вертикали
        if o is box or o == box:
            continue
        if o[0] < x1 + h * 4 and o[2] > x0 - h * 4:
            if o[1] >= y1 and o[1] < bottom + h:
                bottom = min(bottom, max(y1, o[1] - 1))
    left = min(W, x1 + max(2, h // 4))
    right = min(W, left + h * 60)
    for o in boxes:  # справа в той же строке — другая плашка
        if o != box and o[0] > x1 and o[1] < bottom and o[3] > top:
            right = min(right, o[0] - 2)
    if right - left < 4 or bottom - top < 4:
        return None
    strip = arr[top:bottom, left:right]
    gray = strip[..., :3].mean(axis=2) if strip.ndim == 3 else strip
    ink = _ink_mask(gray, h).any(axis=0)
    cols = np.flatnonzero(ink)
    if cols.size == 0:
        return None
    gap_max = max(int(h * 0.8), 12)
    first = int(cols[0])
    end = first
    for c in cols:
        if c - end > gap_max:
            break
        end = int(c)
    return left + max(0, first - 3), top, min(right, left + end + 4), bottom


def ocr_label(img: Any, box: BBox, boxes: List[BBox]) -> Optional[str]:
    import cv2
    import numpy as np
    import pytesseract

    reg = _label_strip(img, box, boxes)
    if reg is None:
        return None
    a, b, c, d = reg
    crop = np.asarray(img)[b:d, a:c]
    gray = cv2.cvtColor(crop[..., :3], cv2.COLOR_RGB2GRAY) if crop.ndim == 3 else crop
    scale = 3 if gray.shape[0] < 80 else 2
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = _ink_mask(cv2.cvtColor(crop[..., :3], cv2.COLOR_RGB2GRAY) if crop.ndim == 3 else crop, box[3] - box[1])
    mask = cv2.resize(mask.astype(np.uint8), (bw.shape[1], bw.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    bw = np.where(mask, bw, 255).astype(np.uint8)  # убрать длинные линии
    bw = cv2.copyMakeBorder(bw, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
    h = box[3] - box[1]
    multi = (d - b) > 2.2 * h
    for psm in ((6, 7) if multi else (7, 6)):
        try:
            txt = pytesseract.image_to_string(bw, lang="rus+eng", config=f"--psm {psm}")
        except Exception:
            return None
        txt = " ".join(txt.replace("|", " | ").split())
        txt = txt.split("|")[0].strip()  # хвост после вертикальной черты — скобка/соседний текст
        if txt:
            return txt
    return None


def extract_items(img: Any, swatch_boxes: List[BBox]) -> List[LegendItem]:
    """Плашки → LegendItem: mean_lab, OCR подписи справа, сопоставление с crosswalk."""
    boxes = [tuple(int(v) for v in b) for b in swatch_boxes]
    items: List[LegendItem] = []
    for i, box in enumerate(boxes, 1):
        iid = f"L{i:02d}"
        text = ocr_label(img, box, boxes)  # type: ignore[arg-type]
        sc, conf = match_label(text or "")
        if sc is None:
            sc, conf = f"legend_{iid}", 0.5
        items.append(
            LegendItem(
                id=iid,
                bbox=box,  # type: ignore[arg-type]
                label_text=text,
                geometry=GeometryKind.area,
                mean_lab=swatch_lab(img, box),  # type: ignore[arg-type]
                source_class=sc,
                confidence=conf,
            )
        )
    return items
