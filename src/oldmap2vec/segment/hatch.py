# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""Штриховка по бумаге (болота, солончаки и т. п.): тонкие линии одного цвета в окне с бумагой → класс."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

HUE_NAMES = ["красная", "жёлто-коричневая", "зелёная", "бирюзовая", "голубая", "пурпурная"]
MIN_CHROMA = 12.0  # цветовая группа — только заметно окрашенные классы


def hue_group(lab: Tuple[float, float, float]) -> int:
    """Сектор 0..5 по углу (a, b) в градусах / 60."""
    import math

    return int((math.degrees(math.atan2(lab[2], lab[1])) % 360) // 60)


def detect_hatch(
    labels: Any,
    lab_by_value: Dict[int, Tuple[float, float, float]],
    mask: Any = None,
    first_value: int = 0,
    win: int = 41,
    min_ink: float = 0.12,
    min_paper: float = 0.3,
) -> Tuple[Any, List[Tuple[int, int, Tuple[float, float, float]]]]:
    """Находит зоны штриховки и перекрашивает их в отдельные классы (по одному на цветовую группу).

    Штрих — несвязанный с заливкой фрагмент метки толщиной ≤ 2 px (исчезает при открытии 3×3).
    Зона: в окне ``win`` плотность штрихов группы ≥ ``min_ink`` и доля бумаги (метка 0) ≥ ``min_paper``.
    В зоне метки 0 и метки этой цветовой группы заменяются значением нового класса.
    Возвращает (метки, [(значение, сектор, Lab группы)]).
    """
    import cv2
    import numpy as np

    labels = labels.copy()
    inmask = np.ones(labels.shape, bool) if mask is None else np.asarray(mask, bool)
    fg = (labels > 0).astype(np.uint8)
    k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    thin = (fg > 0) & (cv2.morphologyEx(fg, cv2.MORPH_OPEN, k3) == 0)
    if not thin.any():
        return labels, []
    paper_frac = cv2.blur(((labels == 0) & inmask).astype(np.float32), (win, win))
    groups: Dict[int, List[int]] = {}
    for v, lab in lab_by_value.items():
        if np.hypot(lab[1], lab[2]) >= MIN_CHROMA:
            groups.setdefault(hue_group(lab), []).append(v)
    found: List[Tuple[int, int, Tuple[float, float, float]]] = []
    zones = []
    for g, vs in sorted(groups.items()):
        in_g = np.isin(labels, vs)
        dens = cv2.blur((thin & in_g).astype(np.float32), (win, win))
        zone = ((dens >= min_ink) & (paper_frac >= min_paper) & inmask).astype(np.uint8)
        zone = cv2.morphologyEx(zone, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (win, win)))
        n, cc, stats, _ = cv2.connectedComponentsWithStats(zone, connectivity=8)
        big = np.isin(cc, [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 4 * win * win])
        if big.any():
            zones.append((g, vs, big & inmask, in_g))
    nxt = first_value
    for g, vs, big, in_g in zones:
        nxt += 1
        sel = big & ((labels == 0) | in_g)
        labels[sel] = nxt
        w = np.array([1.0] * len(vs))
        lab = tuple(float(x) for x in (np.array([lab_by_value[v] for v in vs]) * w[:, None]).mean(axis=0))
        found.append((nxt, g, lab))
    return labels, found
