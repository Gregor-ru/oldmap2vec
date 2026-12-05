# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""Цветовая сегментация: палитра → метки, кластеризация цветов заливок."""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

PAPER_L = 70.0  # светлее и не совпало с палитрой → бумага
INK_L = 40.0  # темнее — краска (линии, подписи), не заливка
GRAY_CHROMA = 6.0  # почти нейтральный серый — не заливка
PAPER_CHROMA = 16.0  # светлый малонасыщенный → бумага
L_WEIGHT = 0.3  # вес светлоты в расстоянии: цвет заливки на фото гуляет по L сильнее, чем по (a, b)
PAPER_BLOCK = 16  # размер блока при оценке освещения, px


def to_lab(rgb: Any) -> Any:
    """RGB uint8 (h, w, 3) → Lab float32 (L 0..100)."""
    import cv2
    import numpy as np

    f = np.ascontiguousarray(rgb, dtype=np.uint8).astype(np.float32) * (1.0 / 255.0)
    return cv2.cvtColor(f, cv2.COLOR_RGB2LAB)


def auto_gap(h: int, w: int) -> int:
    """Максимальная ширина «дыры» (линия, подпись), которую закрашиваем окружающим классом, px."""
    return int(min(24, max(8, round(max(h, w) / 350))))


def _poly_features(u: Any, v: Any, deg: int) -> Any:
    import numpy as np

    one = np.ones_like(u)
    cols = [one, u, v]
    if deg >= 2:
        cols += [u * v, u * u, v * v]
    return np.stack(cols, axis=-1)


class Paper:
    """Плавная модель цвета бумаги (освещение фото/скана): полином по L и (a, b) от положения.

    ``correct`` приводит Lab к «эталонной» бумаге: L умножается на Lref/L_бумаги, (a, b) сдвигаются.
    """

    def __init__(self, cl: Any, ca: Any, cb: Any, ref: Tuple[float, float, float]):
        self.cl, self.ca, self.cb, self.ref = cl, ca, cb, ref

    def fields(self, y0: int, y1: int, w: int, h: int) -> Any:
        """(3, rows, w) float32: L, a, b бумаги в полосе строк y0..y1."""
        import numpy as np

        u = ((np.arange(w, dtype=np.float32) + 0.5) / w)[None, :]
        v = ((np.arange(y0, y1, dtype=np.float32) + 0.5) / h)[:, None]
        u, v = np.broadcast_arrays(u, v)
        f2 = _poly_features(u, v, 2)
        out = np.empty((3, y1 - y0, w), np.float32)
        out[0] = f2 @ self.cl.astype(np.float32)
        out[1] = f2[..., :3] @ self.ca.astype(np.float32)
        out[2] = f2[..., :3] @ self.cb.astype(np.float32)
        return out

    def fields_at(self, xs: Any, ys: Any, w: int, h: int) -> Any:
        """(3, N) float32: L, a, b бумаги в точках (xs, ys)."""
        import numpy as np

        u = (np.asarray(xs, np.float32) + 0.5) / w
        v = (np.asarray(ys, np.float32) + 0.5) / h
        f2 = _poly_features(u, v, 2)
        return np.stack([f2 @ self.cl, f2[:, :3] @ self.ca, f2[:, :3] @ self.cb]).astype(np.float32)

    def correct(self, lab: Any, fields: Any) -> Any:
        """Lab (rows, w, 3) → Lab при эталонной бумаге (на месте)."""
        import numpy as np

        gain = np.clip(self.ref[0] / np.maximum(fields[0], 20.0), 0.6, 1.8)
        lab[..., 0] *= gain
        lab[..., 1] -= fields[1] - self.ref[1]
        lab[..., 2] -= fields[2] - self.ref[2]
        return lab

    def correct_point(self, lab: Tuple[float, float, float], x: float, y: float, w: int, h: int) -> Tuple[float, float, float]:
        """Тот же пересчёт для цвета, замеренного в точке (x, y) скана (например, плашка легенды)."""
        import numpy as np

        f = self.fields_at([min(max(x, 0), w - 1)], [min(max(y, 0), h - 1)], w, h).reshape(3, 1, 1)
        out = self.correct(np.array(lab, np.float32).reshape(1, 1, 3), f)
        return tuple(float(v) for v in out.reshape(3))


def estimate_paper(img: Any) -> Optional[Paper]:
    """Оценивает цвет бумаги и его плавный дрейф по изображению; None, если бумаги не видно.

    Блоки 16×16 → Lab; устойчивая подгонка полинома 2-й степени (L) и 1-й (a, b) по блокам,
    которые светлые, малонасыщенные и близки к модели; тёмные блоки (краска, заливки) отбрасываются.
    """
    import cv2
    import numpy as np

    img = np.asarray(img)
    h, w = img.shape[:2]
    nw, nh = max(2, w // PAPER_BLOCK), max(2, h // PAPER_BLOCK)
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    lab = to_lab(small).reshape(-1, 3).astype(np.float64)
    uu, vv = np.meshgrid((np.arange(nw) + 0.5) / nw, (np.arange(nh) + 0.5) / nh)
    u, v = uu.ravel(), vv.ravel()
    f2, f1 = _poly_features(u, v, 2), _poly_features(u, v, 1)
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    cand = chroma < PAPER_CHROMA
    if cand.sum() < 30:
        return None
    sel = cand & (lab[:, 0] >= np.percentile(lab[cand, 0], 55))
    cl = ca = cb = None
    for _ in range(6):
        if sel.sum() < max(30, 0.04 * len(lab)):
            return None
        cl = np.linalg.lstsq(f2[sel], lab[sel, 0], rcond=None)[0]
        ca = np.linalg.lstsq(f1[sel], lab[sel, 1], rcond=None)[0]
        cb = np.linalg.lstsq(f1[sel], lab[sel, 2], rcond=None)[0]
        rl = lab[:, 0] - f2 @ cl
        rab = np.hypot(lab[:, 1] - f1 @ ca, lab[:, 2] - f1 @ cb)
        sel = (rl > -4) & (rl < 8) & (rab < 5)
    if sel.sum() < max(30, 0.04 * len(lab)):
        return None
    ref = (float(np.median((f2 @ cl)[sel])), float(np.median((f1 @ ca)[sel])), float(np.median((f1 @ cb)[sel])))
    if ref[0] < 60 or np.hypot(ref[1], ref[2]) > PAPER_CHROMA + 4:
        return None
    return Paper(cl, ca, cb, ref)


def _segment_block(
    img: Any, vals: Any, pal: Any, mask: Any, tol: float, gap: int, smooth: int, paper: Optional[Paper], fields: Any
) -> Any:
    import numpy as np
    from scipy import ndimage as ndi

    lab = to_lab(img)
    if paper is not None:
        paper.correct(lab, fields)
    lab[..., 0] *= L_WEIGHT
    plab = pal.copy()
    plab[:, 0] *= L_WEIGHT
    dmin = np.full(lab.shape[:2], np.inf, np.float32)
    arg = np.zeros(lab.shape[:2], np.intp)
    for k in range(len(plab)):
        d = lab - plab[k]
        d2 = np.einsum("ijk,ijk->ij", d, d)
        better = d2 < dmin
        dmin[better] = d2[better]
        arg[better] = k
    if paper is not None:
        # бумага — ещё один «класс» палитры: пиксель, которому она ближе всех, остаётся фоном
        pp = np.array(paper.ref, np.float32)
        pp[0] *= L_WEIGHT
        d = lab - pp
        dp = np.einsum("ijk,ijk->ij", d, d)
        dmin[dp <= dmin] = np.inf
    matched = dmin <= tol * tol
    if mask is not None:
        matched &= mask
    labels = np.where(matched, vals[arg], 0).astype(np.uint16)
    ink = ~matched & (lab[..., 0] < PAPER_L * L_WEIGHT)
    if mask is not None:
        ink &= mask
    if gap > 0 and ink.any() and matched.any():
        dist, idx = ndi.distance_transform_edt(labels == 0, return_indices=True)
        fill = ink & (dist <= gap)
        labels[fill] = labels[idx[0][fill], idx[1][fill]]
    if smooth > 1 and matched.any():
        labels = _close_holes(labels, vals, smooth)
    if mask is not None:
        labels[~mask] = 0
    return labels


def _close_holes(labels: Any, vals: Any, win: int) -> Any:
    """Пиксели фона (точки, штриховка, просветы) в окне win×win, где один класс занимает ≥ 50 %, → этот класс."""
    import cv2
    import numpy as np

    zero = labels == 0
    best = np.zeros(labels.shape, np.float32)
    win_lab = np.zeros(labels.shape, np.uint16)
    for v in np.unique(vals):
        frac = cv2.blur((labels == v).astype(np.float32), (win, win))
        up = frac > best
        best[up] = frac[up]
        win_lab[up] = v
    sel = zero & (best >= 0.5)
    labels[sel] = win_lab[sel]
    return labels


def segment_by_palette(
    img: Any,
    palette: List[Tuple[int, Tuple[float, float, float]]],
    mask: Any = None,
    tol: float = 12,
    gap: Optional[int] = None,
    strip: int = 1024,
    smooth: int = 7,
    paper: Any = "auto",
) -> Any:
    """RGB (h, w, 3) uint8 → uint16 метки по палитре [(значение, Lab)].

    Расстояние — евклидово в Lab с пониженным весом L (цвет заливки на фото гуляет по светлоте).
    Перед сравнением цвета приводятся к эталонной бумаге (``estimate_paper``: плавная модель
    освещения; ``paper=None`` отключает) — палитра должна быть в тех же «эталонных» цветах
    (см. ``Paper.correct_point``); бумага участвует в выборе ближайшего как отдельный класс.
    Пиксель получает значение ближайшего цвета палитры, если расстояние ≤ tol. Бумага (светлые
    несовпавшие пиксели) и всё вне ``mask`` → 0. Тёмные несовпавшие пиксели (линии, подписи,
    антиалиасинг) закрашиваются ближайшей областью, если до неё не дальше ``gap`` px
    (по умолчанию зависит от размера); просветы бумаги шире не переливаются.
    Фон внутри заливки (точки, штриховка, мелкие просветы) закрывается majority-фильтром
    окном ``smooth`` px (0 — выключить). Большие изображения обрабатываются полосами по ``strip`` строк с перекрытием.
    """
    import numpy as np

    img = np.asarray(img)
    h, w = img.shape[:2]
    out = np.zeros((h, w), np.uint16)
    if not palette:
        return out
    vals = np.array([int(v) for v, _ in palette], np.uint16)
    pal = np.array([lab for _, lab in palette], np.float32).reshape(-1, 3)
    if mask is not None:
        mask = np.asarray(mask, bool)
    if gap is None:
        gap = auto_gap(h, w)
    if isinstance(paper, str):  # "auto": оценить освещение по изображению
        paper = estimate_paper(img) if min(h, w) >= 4 * PAPER_BLOCK else None
    for y0 in range(0, h, strip):
        y1 = min(h, y0 + strip)
        ya, yb = max(0, y0 - gap - 1), min(h, y1 + gap + 1)
        fields = paper.fields(ya, yb, w, h) if paper is not None else None
        blk = _segment_block(
            img[ya:yb], vals, pal, None if mask is None else mask[ya:yb], float(tol), gap, int(smooth), paper, fields
        )
        out[y0:y1] = blk[y0 - ya : y0 - ya + (y1 - y0)]
    return out


def cluster_colors(
    img: Any,
    mask: Any = None,
    max_k: int = 12,
    min_share: float = 0.01,
    merge_de: float = 10.0,
    sample: int = 200_000,
    paper: Any = "auto",
) -> List[Tuple[Tuple[float, float, float], float]]:
    """Цвета заливок [(Lab, доля)] без бумаги, серого и тёмной краски; для карт без легенды.

    k-means в Lab на подвыборке пикселей, затем слияние близких кластеров (ΔE < merge_de).
    Перед кластеризацией цвета приводятся к эталонной бумаге (``estimate_paper``; ``paper=None``
    отключает), поэтому дрейф освещения не плодит дубликаты. Доля считается от числа пикселей
    маски (всего изображения, если маски нет); кластеры с долей < min_share отбрасываются.
    Результат — по убыванию доли, не более max_k.
    """
    import cv2
    import numpy as np

    img = np.asarray(img)
    h, w = img.shape[:2]
    flat = np.flatnonzero(np.ones(h * w, bool) if mask is None else np.asarray(mask, bool).ravel())
    n = len(flat)
    if n == 0:
        return []
    if isinstance(paper, str):
        paper = estimate_paper(img) if min(h, w) >= 4 * PAPER_BLOCK else None
    rng = np.random.default_rng(0)
    if n > sample:
        flat = rng.choice(flat, sample, replace=False)
    px = img.reshape(-1, 3)[flat]
    lab = to_lab(px.reshape(1, -1, 3))[0]
    if paper is not None:
        lab = paper.correct(lab[None], paper.fields_at(flat % w, flat // w, w, h)[:, None, :])[0]
    total = len(lab)
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    keep = (lab[:, 0] >= INK_L) & (chroma >= GRAY_CHROMA)
    cand = lab[keep]
    if len(cand) < 10:
        return []
    k = int(min(max_k + 6, len(cand)))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, lbl, centers = cv2.kmeans(cand.astype(np.float32), k, None, crit, 2, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(lbl.ravel(), minlength=k).astype(float)
    cl = [(centers[i].astype(float), counts[i]) for i in range(k) if counts[i] > 0]
    # бумага: светлый малонасыщенный кластер
    cl = [(c, m) for c, m in cl if not (c[0] >= PAPER_L + 5 and np.hypot(c[1], c[2]) <= PAPER_CHROMA)]
    # слияние близких
    while len(cl) > 1:
        best, bi, bj = merge_de, -1, -1
        for i in range(len(cl)):
            for j in range(i + 1, len(cl)):
                d = float(np.linalg.norm(cl[i][0] - cl[j][0]))
                if d < best:
                    best, bi, bj = d, i, j
        if bi < 0:
            break
        (ci, mi), (cj, mj) = cl[bi], cl[bj]
        merged = ((ci * mi + cj * mj) / (mi + mj), mi + mj)
        cl = [x for t, x in enumerate(cl) if t not in (bi, bj)] + [merged]
    res = [(tuple(float(v) for v in c), m / total) for c, m in cl if m / total >= min_share]
    res.sort(key=lambda t: -t[1])
    return res[:max_k]
