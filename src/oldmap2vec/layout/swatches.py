# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""Плашки легенды: однотонные прямоугольники в тёмной обводке, сравнимого размера, в столбце.

1. «Хребет» (black-hat) = тонкая тёмная обводка; контуры с дырками, которые почти целиком
   заполняют прямоугольник, однотонно залиты и подходят по размеру, — кандидаты.
2. Остаются кандидаты, выстроенные в столбец (≥ 2, похожие размеры, один x).
3. Столбец достраивается по шагу: на слабых сканах обводка части плашек рвётся, поэтому в
   пропущенных местах шага проверяется наличие прямоугольной обводки по периметру.
"""

from __future__ import annotations

from typing import Any, List, Tuple

BBox = Tuple[int, int, int, int]

MAX_AREA_FRAC = 0.003  # плашка не больше 0.3% площади изображения
MIN_SIDE_FRAC = 0.004  # и не меньше 0.4% длинной стороны
WORK_MAX = 3600


def _prep(img: Any):
    import cv2
    import numpy as np

    a = np.asarray(img)
    if a.ndim == 2:
        a = np.stack([a] * 3, axis=2)
    a = np.ascontiguousarray(a[:, :, :3])
    H, W = a.shape[:2]
    s = min(1.0, WORK_MAX / max(H, W))
    if s < 1.0:
        a = cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    h, w = a.shape[:2]
    gray = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    # обводка = тонкий тёмный «хребет» (black-hat), а не ступенька яркости: плашка может быть темнее бумаги
    k = max(5, int(round(0.003 * max(h, w))) | 1)
    ridge = (cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))) > 32).astype(np.uint8)
    return a, s, ridge


def _candidates(a: Any, ridge: Any) -> List[BBox]:
    """Прямоугольные тёмные контуры с однотонным заполнением (в координатах рабочей копии)."""
    import cv2
    import numpy as np

    h, w = ridge.shape
    outline = cv2.morphologyEx(ridge, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, hier = cv2.findContours(outline, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return []
    hier = hier[0]
    max_area = MAX_AREA_FRAC * w * h
    min_side = max(8, int(MIN_SIDE_FRAC * max(w, h)))
    out: List[BBox] = []
    for i, cnt in enumerate(contours):
        if hier[i][3] != -1:  # только внешние контуры
            continue
        ox, oy, ow, oh = cv2.boundingRect(cnt)
        if ow * oh > 4 * max_area or ow < min_side or oh < min_side:
            continue
        # Габарит плашки берём по дыркам контура (внутренностям обводки): к обводке могут примыкать
        # посторонние линии (скобка, выноска). Диагональная черта или цифры делят плашку на несколько дырок.
        hb = []
        hole_area = 0.0
        j = hier[i][2]
        while j != -1:
            ar = cv2.contourArea(contours[j])
            if ar >= 20:
                hb.append(cv2.boundingRect(contours[j]))
                hole_area += ar
            j = hier[j][0]
        if not hb:
            continue
        hx0 = min(b[0] for b in hb)
        hy0 = min(b[1] for b in hb)
        hx1 = max(b[0] + b[2] for b in hb)
        hy1 = max(b[1] + b[3] for b in hb)
        pad = max(1, int(round(0.04 * min(hx1 - hx0, hy1 - hy0))))
        x, y = max(0, hx0 - pad), max(0, hy0 - pad)
        bw, bh = min(w, hx1 + pad) - x, min(h, hy1 + pad) - y
        if bw < min_side or bh < min_side or bw * bh > max_area or max(bw, bh) / min(bw, bh) > 6:
            continue
        if hole_area < 0.55 * bw * bh:
            continue
        # заполнение однотонное: берём пиксели внутри обводки, не тёмные (цифры/черта не мешают)
        m = max(3, int(0.08 * min(bw, bh)))
        reg = a[y + m : y + bh - m, x + m : x + bw - m].reshape(-1, 3).astype(np.int32)
        if len(reg) == 0:
            continue
        reg = reg[reg.max(axis=1) >= 110]
        if len(reg) < 0.4 * (bw - 2 * m) * (bh - 2 * m):
            continue
        med = np.median(reg, axis=0)
        if (np.abs(reg - med).max(axis=1) <= 30).mean() < 0.75:
            continue
        out.append((x, y, x + bw - 1, y + bh - 1))
    return out


def _similar_column(a: BBox, b: BBox) -> bool:
    aw, ah = a[2] - a[0], a[3] - a[1]
    bw, bh = b[2] - b[0], b[3] - b[1]
    return abs(bw - aw) <= 0.25 * max(aw, bw) and abs(bh - ah) <= 0.25 * max(ah, bh) and abs(b[0] - a[0]) <= max(4, 0.25 * aw)


def _ring_ok(ridge: Any, box: BBox, min_frac: float = 0.45) -> bool:
    """Прямоугольная обводка: у каждой из 4 сторон (в пределах ±3 px) ≥ min_frac пикселей «хребта»."""
    h, w = ridge.shape
    x0, y0, x1, y1 = box
    if x0 < 4 or y0 < 4 or x1 > w - 5 or y1 > h - 5:
        return False
    for (ya, yb, xa, xb, axis) in (
        (y0 - 3, y0 + 4, x0, x1 + 1, 0),
        (y1 - 3, y1 + 4, x0, x1 + 1, 0),
        (y0, y1 + 1, x0 - 3, x0 + 4, 1),
        (y0, y1 + 1, x1 - 3, x1 + 4, 1),
    ):
        strip = ridge[ya:yb, xa:xb]
        if strip.size == 0 or strip.max(axis=axis).mean() < min_frac:
            return False
    return True


def _complete_column(col: List[BBox], ridge: Any) -> List[BBox]:
    """Достраивает пропущенные плашки столбца по шагу."""
    import numpy as np

    col = sorted(col, key=lambda b: b[1])
    if len(col) < 2:
        return col
    hmed = int(np.median([b[3] - b[1] for b in col]))
    wmed = int(np.median([b[2] - b[0] for b in col]))
    x0 = int(np.median([b[0] for b in col]))
    ys = [b[1] for b in col]
    pitch = float(np.min(np.diff(ys)))
    if pitch < 0.9 * hmed:
        return col
    out = list(col)

    def try_add(y: int) -> bool:
        for dx in (0, -2, 2):
            for dy in (0, -2, 2, -4, 4):
                cand = (x0 + dx, y + dy, x0 + dx + wmed, y + dy + hmed)
                if _ring_ok(ridge, cand) and all(not (cand[1] < b[3] and b[1] < cand[3]) for b in out):
                    out.append(cand)
                    return True
        return False

    for y_a, y_b in zip(ys[:-1], ys[1:]):  # пропуски внутри столбца
        n_miss = int(round((y_b - y_a) / pitch)) - 1
        for k in range(1, n_miss + 1):
            try_add(int(round(y_a + k * (y_b - y_a) / (n_miss + 1))))
    for direction in (-1, 1):  # продолжение за концами, пока находятся плашки
        y = ys[0] if direction < 0 else ys[-1]
        for _ in range(4):
            y = int(round(y + direction * pitch))
            if not try_add(y):
                break
    return sorted(out, key=lambda b: b[1])


def _group_columns(boxes: List[BBox], ridge: Any) -> List[BBox]:
    """Оставляет плашки, выстроенные в столбец (≥2 штуки, похожие размеры, один x), и достраивает столбец."""
    used = set()
    result: List[BBox] = []
    order = sorted(range(len(boxes)), key=lambda i: boxes[i][1])
    for i in order:
        if i in used:
            continue
        col = [i] + [j for j in order if j != i and j not in used and _similar_column(boxes[i], boxes[j])]
        if len(col) < 2:
            continue
        used.update(col)
        result.extend(_complete_column([boxes[j] for j in col], ridge))
    return result


def find_swatches(img: Any) -> List[BBox]:
    a, s, ridge = _prep(img)
    out = _group_columns(_candidates(a, ridge), ridge)
    return [
        (int(round(x0 / s)), int(round(y0 / s)), int(round(x1 / s)), int(round(y1 / s)))
        for x0, y0, x1, y1 in sorted(out, key=lambda b: (b[0], b[1]))
    ]
