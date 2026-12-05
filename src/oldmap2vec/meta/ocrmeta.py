# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""OCR зарамочного оформления: строки, соседние листы по серединам сторон рамки, подписи градусов."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from ..layout.margins import Word, ocr_words

BBox = Tuple[int, int, int, int]
TILE = 1100  # px вдоль полосы за один вызов Tesseract (до масштабирования)
OVERLAP = 450  # перекрытие кусков: надпись длиной до ~450 px целиком попадает хотя бы в один кусок


@dataclass
class Line:
    text: str
    box: BBox
    words: List[Word] = field(default_factory=list)


def lines_from_words(words: List[Word], min_conf: float = 35.0) -> List[Line]:
    """Слова → строки по геометрии (не зависит от режима сегментации Tesseract)."""
    ws = [w for w in words if w.conf >= min_conf and any(ch.isalnum() for ch in w.text)]
    if not ws:
        return []
    ws.sort(key=lambda w: ((w.box[1] + w.box[3]) / 2, w.box[0]))
    hs = sorted(w.box[3] - w.box[1] for w in ws)
    hmed = max(6, hs[len(hs) // 2])
    lines: List[List[Word]] = []
    ranges: List[List[int]] = []  # [y0, y1] строки
    for w in ws:
        wh = max(1, w.box[3] - w.box[1])
        for ln, rg in zip(lines, ranges):
            ov = min(rg[1], w.box[3]) - max(rg[0], w.box[1])
            if ov >= 0.5 * min(wh, rg[1] - rg[0]):
                ln.append(w)
                rg[0], rg[1] = min(rg[0], w.box[1]), max(rg[1], w.box[3])
                break
        else:
            lines.append([w])
            ranges.append([w.box[1], w.box[3]])
    out: List[Line] = []
    for ln in lines:
        ln.sort(key=lambda w: w.box[0])
        seg: List[Word] = [ln[0]]
        for w in ln[1:]:
            if w.box[0] - seg[-1].box[2] > 5 * max(hmed, w.box[3] - w.box[1]):  # далеко по горизонтали — другая надпись
                out.append(_mk(seg))
                seg = []
            seg.append(w)
        out.append(_mk(seg))
    out.sort(key=lambda ln_: (ln_.box[1], ln_.box[0]))
    return out


def _mk(ws: List[Word]) -> Line:
    box = (min(w.box[0] for w in ws), min(w.box[1] for w in ws), max(w.box[2] for w in ws), max(w.box[3] for w in ws))
    return Line(" ".join(w.text for w in ws), box, ws)


def ocr_strip(img: Any, strip: BBox, rotate: int = 0, psm: int = 11, tile: int = TILE, clean: bool = False, scale: Optional[float] = None) -> List[Word]:
    """OCR длинной полосы кусками вдоль её длинной стороны; мелкий текст увеличивается."""
    x0, y0, x1, y1 = strip
    horizontal = (x1 - x0) >= (y1 - y0)
    words: List[Word] = []
    if horizontal:
        step = tile
        pos = x0
        while pos < x1:
            end = min(x1, pos + step + OVERLAP)
            words += ocr_words(img, (pos, y0, end, y1), psm=psm, rotate=rotate, clean=clean, scale=scale)
            pos += step
    else:
        pos = y0
        while pos < y1:
            end = min(y1, pos + tile + OVERLAP)
            words += ocr_words(img, (x0, pos, x1, end), psm=psm, rotate=rotate, clean=clean, scale=scale)
            pos += tile
    return _dedupe(words)


def _dedupe(words: List[Word]) -> List[Word]:
    """Слова из перекрытия соседних кусков: на одном месте остаётся самое уверенное."""
    return merge_variants([words])


# --- подписи градусов ----------------------------------------------------------------

# градусы+минуты одним словом: «73°00'», «73°\\00’», «73°100/» (штрих прочитан как «1» или «/»), «72%00»
_FULL_TOKEN = re.compile(r"^[\(\[]?(\d{1,3})\s*[°º˚%*/]\s*[|\\/1lI!']?\s*(\d{2})\s*['′’\"/\\|]*[\)\]]?$")
# только градусы: «61°», «76°)»
_DEG_TOKEN = re.compile(r"^[\(\[|]?(\d{1,3})\s*[°º˚*]\s*[\)\]|,.]*$")
# только минуты: «00'», «20’», «40°», «207» (штрих прочитан как «7»)
_MIN_TOKEN = re.compile(r"^[|]?(\d{2})(['′’`´\"°º˚]{0,2}|[7/)|1])[\],.)]*$")
_MIN_OK = {0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 7, 22, 37, 52}


def _minutes(tok: str) -> Optional[int]:
    m = _MIN_TOKEN.match(tok.strip())
    if not m:
        return None
    v = int(m.group(1))
    if v >= 60:
        return None
    if m.group(2) and m.group(2)[0] in "7/)|1" and v not in _MIN_OK:
        return None  # лишний символ вместо штриха допустим только для «круглых» минут
    return v


def merge_variants(variants: List[List[Word]]) -> List[Word]:
    """Слова из разных вариантов OCR (режим/масштаб/очистка) → один список; на одном месте остаётся самое уверенное."""

    def rank(w: Word) -> float:
        return w.conf + (60 if "°" in w.text else 30 if "'" in w.text or "’" in w.text else 0)

    allw = sorted((w for v in variants for w in v), key=lambda w: -rank(w))
    out: List[Word] = []

    def overlap(a: Word, b: Word) -> bool:
        ix = min(a.box[2], b.box[2]) - max(a.box[0], b.box[0])
        iy = min(a.box[3], b.box[3]) - max(a.box[1], b.box[1])
        if ix <= 0 or iy <= 0:
            return False
        small = min((a.box[2] - a.box[0]) * (a.box[3] - a.box[1]), (b.box[2] - b.box[0]) * (b.box[3] - b.box[1]))
        return ix * iy >= 0.3 * max(small, 1)

    for w in allw:
        if not any(overlap(w, o) for o in out):
            out.append(w)
    return out


def coord_labels(words: List[Word]) -> List[Tuple[float, float, float]]:
    """Подписи градусов в окне: [(значение в градусах, x центра, y центра)] без различения широты и долготы."""
    ws = sorted(words, key=lambda w: ((w.box[1] + w.box[3]) / 2, w.box[0]))
    used = set()
    out: List[Tuple[float, float, float]] = []
    for i, w in enumerate(ws):
        if i in used:
            continue
        cx, cy = (w.box[0] + w.box[2]) / 2, (w.box[1] + w.box[3]) / 2
        txt = w.text.strip()
        m = _FULL_TOKEN.match(txt)
        if m and int(m.group(2)) < 60:
            out.append((int(m.group(1)) + int(m.group(2)) / 60.0, cx, cy))
            used.add(i)
            continue
        m = _DEG_TOKEN.match(txt)
        if not m:
            continue
        deg = int(m.group(1))
        h = max(6, w.box[3] - w.box[1])
        best, bj = None, -1
        for j, v in enumerate(ws):
            if j == i or j in used or _minutes(v.text) is None:
                continue
            vx, vy = (v.box[0] + v.box[2]) / 2, (v.box[1] + v.box[3]) / 2
            dx, dy = vx - w.box[2], vy - cy
            if -2.5 * h <= dx <= 3.5 * h and abs(dy) <= 2.3 * h:
                d = abs(dy) + abs(dx)
                if best is None or d < best:
                    best, bj = d, j
        mins = 0
        if bj >= 0:
            mins = _minutes(ws[bj].text) or 0
            used.add(bj)
        out.append((deg + mins / 60.0, cx, cy))  # минуты не распознаны → :00 (на листах обычно 00)
        used.add(i)
    return out


def corner_bounds(labels: Dict[str, List[Tuple[float, float, float]]]) -> Optional[Tuple[float, float, float, float]]:
    """Подписи по углам {"TL","TR","BR","BL"} → (запад, юг, восток, север).

    В углу две подписи: долгота — внешняя (дальше от карты), широта — внутренняя.
    Если в углу распознана одна подпись, это широта своей стороны (если её ещё не знаем), иначе долгота.
    """
    lons: Dict[str, float] = {}
    lats: Dict[str, float] = {}
    singles: List[Tuple[str, float]] = []
    for corner, labs in labels.items():
        labs = sorted(labs, key=lambda t: t[2])  # сверху вниз
        top = corner[0] == "T"
        if len(labs) >= 2:
            outer, inner = (labs[0], labs[1]) if top else (labs[-1], labs[-2])
            lons[corner], lats[corner] = outer[0], inner[0]
        elif len(labs) == 1:
            singles.append((corner, labs[0][0]))
    for corner, v in singles:
        row = "T" if corner[0] == "T" else "B"
        col = corner[1]
        row_lat = [lats[c] for c in lats if c[0] == row]
        col_lon = [lons[c] for c in lons if c[1] == col]
        if any(abs(v - x) < 1e-3 for x in row_lat + col_lon):
            continue  # уже известно
        if not row_lat:
            lats[corner] = v
        elif not col_lon:
            lons[corner] = v
    west = [lons[c] for c in ("TL", "BL") if c in lons]
    east = [lons[c] for c in ("TR", "BR") if c in lons]
    north = [lats[c] for c in ("TL", "TR") if c in lats]
    south = [lats[c] for c in ("BL", "BR") if c in lats]
    if not (west and east and north and south):
        return None
    w, e = min(west), max(east)
    s, n = min(south), max(north)
    if not (0 < e - w <= 12 and 0 < n - s <= 8 and 0 <= s < 90 and n <= 90 and 0 <= w < 360):
        return None
    return (w, s, e, n)


# --- номенклатура по границам ---------------------------------------------------------


def _roman(n: int) -> str:
    vals = [(10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
    s = ""
    for v, r in vals:
        while n >= v:
            s += r
            n -= v
    return s


def code_from_bounds(b: Tuple[float, float, float, float]) -> Optional[Tuple[str, int]]:
    """Код листа 1:100 000 / 1:200 000 по границам (запад, юг, восток, север); None, если границы нестандартны."""
    w, s, e, n = b
    dx, dy = e - w, n - s
    eps = 1.5 / 60
    row = int(s // 4 + 1e-9)
    letter = chr(ord("A") + row)
    col = int(w // 6 + 1e-9) + 31
    lat0 = (row + 1) * 4.0  # северная граница ряда
    lon0 = (col - 31) * 6.0
    if abs(dx - 1.0) < eps and abs(dy - 40 / 60) < eps:
        r = int(round((lat0 - n) / (40 / 60)))
        c = int(round((w - lon0) / 1.0))
        if 0 <= r < 6 and 0 <= c < 6:
            return f"{letter}-{col}-{_roman(r * 6 + c + 1)}", 200000
    # 1:100 000: 30' x 20'; севернее 60° — сдвоенные листы 1° x 20'
    if abs(dy - 20 / 60) < eps and (abs(dx - 0.5) < eps or abs(dx - 1.0) < eps):
        r = int(round((lat0 - n) / (20 / 60)))
        c = int(round((w - lon0) / 0.5))
        if 0 <= r < 12 and 0 <= c < 12:
            num = r * 12 + c + 1
            if abs(dx - 1.0) < eps:
                return f"{letter}-{col}-{num},{num + 1}", 100000
            return f"{letter}-{col}-{num}", 100000
    return None
