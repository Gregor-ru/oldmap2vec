# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""Поиск внутренней рамки листа по длинным тёмным линиям.

Алгоритм (на уменьшенной копии):
1. маска «чёрного» (все каналы тёмные) → открытие длинным линейным ядром (убирает текст и контуры);
2. грубое преобразование Хафа через сдвиги маски (±1° с шагом 0.05°): для каждого наклона —
   профиль по строкам; пики = почти горизонтальные длинные линии (то же для столбцов);
3. по каждой стороне (верх/низ/лево/право) среди линий выбирается та, за которой начинается
   «содержимое карты» (контраст заполнения внутри/снаружи); так отсеиваются внешняя толстая
   рамка, минутная шкала и километровая сетка;
4. линия уточняется по центроидам пикселей, углы — пересечения четырёх прямых.
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

WORK_MAX = 2400  # px, длинная сторона рабочей копии
MIN_COVER = 0.3  # доля длины стороны изображения, которую должна занимать линия
ANGLES_DEG = None  # заполняется лениво


def _prepare(img: Any):
    import cv2
    import numpy as np

    a = np.asarray(img)
    if a.ndim == 2:
        a = np.stack([a] * 3, axis=2)
    a = a[:, :, :3]
    h, w = a.shape[:2]
    s = min(1.0, WORK_MAX / max(h, w))
    # «чёрное» = тёмное по всем каналам ИЛИ тонкий тёмный хребет (линия светлее чёрного на слабом скане)
    gray = cv2.cvtColor(np.ascontiguousarray(a), cv2.COLOR_RGB2GRAY)
    ridge = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
    dark = ((a.max(axis=2) < 110) | ((ridge > 45) & (gray < 150))).astype(np.float32)
    small = a if s == 1.0 else cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    dens = dark if s == 1.0 else cv2.resize(dark, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return small, dens, s


def _content_mask(small: Any):
    """«Не бумага»: цвет заметно отличается от цвета бумаги (она — мода цветов по краям) или тёмный."""
    import numpy as np

    a = np.ascontiguousarray(small).astype(np.int16)
    h, w = a.shape[:2]
    b = max(2, int(0.03 * min(h, w)))
    border = np.concatenate([a[:b].reshape(-1, 3), a[-b:].reshape(-1, 3), a[:, :b].reshape(-1, 3), a[:, -b:].reshape(-1, 3)])
    q = (border // 8).astype(np.int32)
    keys = q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2]
    vals, counts = np.unique(keys, return_counts=True)
    k = int(vals[np.argmax(counts)])
    paper = np.array([(k // 1024) * 8 + 4, ((k // 32) % 32) * 8 + 4, (k % 32) * 8 + 4])
    diff = np.abs(a - paper).max(axis=2)
    return ((diff > 16) | (a.max(axis=2) < 110)).astype(np.float32)


def _shear(mm: Any, ang_deg: float):
    """y' = y - x*tan(a): линии с наклоном a становятся горизонтальными."""
    import cv2
    import numpy as np

    t = float(np.tan(np.radians(ang_deg)))
    m = np.float32([[1, 0, 0], [-t, 1, 0]])
    return cv2.warpAffine(mm, m, (mm.shape[1], mm.shape[0]), flags=cv2.INTER_NEAREST)


def _find_lines(mask: Any, min_cover: float) -> List[Tuple[float, float, float]]:
    """Почти горизонтальные линии: [(угол_град, строка_в_сдвинутом_кадре, покрытие)]."""
    import cv2
    import numpy as np

    h, w = mask.shape
    k = max(15, int(0.04 * w))
    op = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((1, k), np.uint8))
    if op.sum() < min_cover * w:
        return []
    angs = np.arange(-1.0, 1.0001, 0.05)
    acc = np.zeros((len(angs), h), np.float32)
    for i, a in enumerate(angs):
        acc[i] = _shear(op, float(a)).sum(axis=1)
    acc /= w
    lines: List[Tuple[float, float, float]] = []
    work = acc.copy()
    while True:
        i, r = np.unravel_index(int(np.argmax(work)), work.shape)
        v = float(work[i, r])
        if v < min_cover:
            break
        # уточняем центр линии по строкам при этом наклоне (толстая линия = несколько строк)
        lo, hi = max(0, r - 3), min(h, r + 4)
        wts = acc[i, lo:hi].copy()
        wts[wts < 0.5 * v] = 0
        rr = float((np.arange(lo, hi) * wts).sum() / wts.sum())
        lines.append((float(angs[i]), rr, v))
        # подавляем ту же линию при других наклонах: сравниваем положение в центре кадра
        yc0 = r + (w / 2.0) * np.tan(np.radians(angs[i]))
        for j in range(len(angs)):
            rc = yc0 - (w / 2.0) * np.tan(np.radians(angs[j]))
            lo2, hi2 = int(round(rc)) - 5, int(round(rc)) + 6
            work[j, max(0, lo2) : max(0, hi2)] = 0
        if len(lines) > 60:
            break
    return lines


def _refine(dens: Any, ang: float, row: float, half: int = 4) -> Optional[Tuple[float, float]]:
    """Подгонка прямой y = a + b*x по центроидам тёмной плотности вблизи линии → (a, b)."""
    import numpy as np

    h, w = dens.shape
    t = float(np.tan(np.radians(ang)))
    xs_all = np.arange(w)
    ypred = row + xs_all * t
    pts_x: List[float] = []
    pts_y: List[float] = []
    for x in xs_all:
        yc = int(round(ypred[x]))
        lo, hi = yc - half, yc + half + 1
        if lo < 0 or hi > h:
            continue
        col = dens[lo:hi, x]
        sw = float(col.sum())
        if sw < 0.3:
            continue
        pts_x.append(float(x))
        pts_y.append(float((np.arange(lo, hi) * col).sum() / sw))
    if len(pts_x) < 20:
        return None
    px, py = np.asarray(pts_x), np.asarray(pts_y)
    keep = np.ones(len(px), bool)
    a, b = row, t
    for _ in range(3):
        if keep.sum() < 10:
            return None
        b, a = np.polyfit(px[keep], py[keep], 1)
        res = np.abs(py - (a + b * px))
        keep = res < max(1.0, 2.5 * float(np.median(res[keep])))
    return float(a), float(b)


def _side_contrast(content: Any, a: float, b: float, side: str) -> float:
    """Доля содержимого карты в полосе внутри линии минус доля снаружи."""
    import numpy as np

    h, w = content.shape
    off = max(6, int(0.01 * max(h, w)))
    skip = 3
    xs = np.arange(int(0.1 * w), int(0.9 * w))
    ys = a + b * xs
    inside, outside = [], []
    sign = 1 if side in ("top",) else -1
    for d in range(skip, skip + off):
        yi = np.clip(np.round(ys + sign * d).astype(int), 0, h - 1)
        yo = np.clip(np.round(ys - sign * d).astype(int), 0, h - 1)
        inside.append(content[yi, xs].mean())
        outside.append(content[yo, xs].mean())
    return float(np.mean(inside) - np.mean(outside))


def _pick(lines: List[Tuple[float, float, float]], dens: Any, content: Any, side: str) -> Optional[Tuple[float, float]]:
    """Выбирает линию стороны: у неё максимальный контраст «карта внутри / бумага снаружи»."""
    h, w = dens.shape
    import numpy as np

    best = None
    for ang, row, cov in lines:
        yc = row + (w / 2.0) * np.tan(np.radians(ang))
        if side == "top" and not yc < 0.4 * h:
            continue
        if side == "bottom" and not yc > 0.6 * h:
            continue
        ref = _refine(dens, ang, row)
        for _ in range(2):  # повторное уточнение вокруг найденной прямой (линия может быть изогнута)
            if ref is None:
                break
            ref = _refine(dens, float(np.degrees(np.arctan(ref[1]))), ref[0], half=3) or ref
        if ref is None:
            continue
        a, b = ref
        # «вверх»/«вниз» в нашем контрасте: для нижней стороны содержимое выше линии
        con = _side_contrast(content, a, b, "top" if side == "top" else "bottom")
        score = con + 0.1 * cov
        if best is None or score > best[0]:
            best = (score, a, b, con)
    if best is None or best[3] < 0.2:
        return None
    return best[1], best[2]


def detect_frame(img: Any) -> Optional[List[Tuple[float, float]]]:
    """Углы внутренней рамки листа (ЛВ, ПВ, ПН, ЛН) в пикселях img или None."""
    import numpy as np

    small, dens, s = _prepare(img)
    h, w = dens.shape
    mask = (dens > 0.2).astype(np.uint8)
    content = _content_mask(small)

    hl = _find_lines(mask, MIN_COVER * w / max(w, 1))
    vl = _find_lines(np.ascontiguousarray(mask.T), MIN_COVER * h / max(h, 1))
    if not hl or not vl:
        return None
    dens_t = np.ascontiguousarray(dens.T)
    content_t = np.ascontiguousarray(content.T)

    top = _pick(hl, dens, content, "top")
    bottom = _pick(hl, dens, content, "bottom")
    left = _pick(vl, dens_t, content_t, "top")  # транспонированно: «верх» = левая сторона
    right = _pick(vl, dens_t, content_t, "bottom")
    if None in (top, bottom, left, right):
        return None

    def inter(hz: Tuple[float, float], vt: Tuple[float, float]) -> Tuple[float, float]:
        # y = a1 + b1 x ;  x = a2 + b2 y
        a1, b1 = hz
        a2, b2 = vt
        y = (a1 + b1 * a2) / (1 - b1 * b2)
        x = a2 + b2 * y
        return x, y

    pts = [inter(top, left), inter(top, right), inter(bottom, right), inter(bottom, left)]
    # рабочие координаты → пиксели исходного изображения (центр пикселя = i + 0.5)
    corners = [((x + 0.5) / s - 0.5, (y + 0.5) / s - 0.5) for x, y in pts]

    ih, iw = np.asarray(img).shape[:2]
    c = np.asarray(corners)
    wid = float(np.hypot(*(c[1] - c[0])))
    hei = float(np.hypot(*(c[3] - c[0])))
    if wid < 0.3 * iw or hei < 0.3 * ih:
        return None
    # углы близки к прямым
    for i in range(4):
        v1 = c[(i + 1) % 4] - c[i]
        v2 = c[(i - 1) % 4] - c[i]
        cosang = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9))
        if abs(cosang) > 0.1:  # > ~6° от прямого
            return None
    return [(float(x), float(y)) for x, y in corners]
