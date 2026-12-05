# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""Номенклатура советских топокарт: код листа → масштаб и границы (градусы СК-42).

Без GDAL, чистая математика. См. tests/test_georef_nomenclature.py.
Разграфка: миллионка 4°×6° (ряд A..V, колонна 1..60), 1:500k А-Г, 1:200k I..XXXVI (6×6),
1:100k 1..144 (12×12), 1:50k А-Г, 1:25k а-г, 1:10k 1-4. Нумерация слева направо, сверху вниз.
Севернее 60° листы 1:100k сдвоены ("P-43-115,116"), севернее 76° — счетверены.

Внутри все вычисления целочисленные, в угловых секундах (чтобы не копить ошибки float).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Tuple

_DEG = 3600  # секунд в градусе
_M_H = 4 * _DEG  # высота листа миллионки, с
_M_W = 6 * _DEG  # ширина, с
_LAT_MAX_ROW = 22  # ряды A..V (до 88° с.ш.)

# размеры ячеек (ширина, высота) в секундах
_S500 = (_M_W // 2, _M_H // 2)
_S200 = (_M_W // 6, _M_H // 6)
_S100 = (_M_W // 12, _M_H // 12)
_S50 = (_S100[0] // 2, _S100[1] // 2)
_S25 = (_S50[0] // 2, _S50[1] // 2)
_S10 = (_S25[0] // 2, _S25[1] // 2)

_SCALE_CELL = {
    1_000_000: (_M_W, _M_H),
    500_000: _S500,
    200_000: _S200,
    100_000: _S100,
    50_000: _S50,
    25_000: _S25,
    10_000: _S10,
}

_CYR_ROW = {  # кириллица, похожая на латиницу, в букве ряда
    "А": "A", "В": "B", "С": "C", "Е": "E", "Н": "H", "К": "K", "М": "M",
    "О": "O", "Р": "P", "Т": "T", "Х": "X",
}  # fmt: skip
_LAT_TO_CYR_UP = {"A": "А", "B": "Б", "V": "В", "G": "Г"}
_LAT_TO_CYR_LOW = {"a": "а", "b": "б", "v": "в", "g": "г"}
_UP_LETTERS = "АБВГ"
_LOW_LETTERS = "абвг"
_ROMAN_FIX = {"Х": "X", "І": "I", "Ӏ": "I", "Ι": "I", "Ѵ": "V"}
_ROMAN_VALUES = {"I": 1, "V": 5, "X": 10, "L": 50}


@dataclass(frozen=True)
class Sheet:
    code: str  # нормализованный: латинская буква ряда, кириллические А-Г/а-г
    scale: int
    bounds: Tuple[float, float, float, float]  # запад, юг, восток, север


def _roman_to_int(s: str) -> int:
    if not s or any(ch not in _ROMAN_VALUES for ch in s):
        raise ValueError(s)
    total = 0
    for i, ch in enumerate(s):
        v = _ROMAN_VALUES[ch]
        nxt = _ROMAN_VALUES[s[i + 1]] if i + 1 < len(s) else 0
        total += -v if v < nxt else v
    if _int_to_roman(total) != s:
        raise ValueError(s)
    return total


def _int_to_roman(n: int) -> str:
    out = ""
    for v, r in ((50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")):
        while n >= v:
            out += r
            n -= v
    return out


def _letter_cell(ch: str, upper: bool) -> int:
    """Буква А-Г / а-г → индекс 0..3 (А=СЗ, Б=СВ, В=ЮЗ, Г=ЮВ)."""
    if upper:
        ch = _LAT_TO_CYR_UP.get(ch.upper(), ch.upper())
        alphabet = _UP_LETTERS
    else:
        ch = _LAT_TO_CYR_LOW.get(ch.lower(), ch.lower())
        alphabet = _LOW_LETTERS
    if ch not in alphabet:
        raise ValueError(f"недопустимая буква «{ch}»")
    return alphabet.index(ch)


def _split(code: str) -> List[str]:
    s = re.sub(r"\s+", "", code or "")
    s = s.replace("—", "-").replace("–", "-").replace("‑", "-").replace(".", ",")
    if not s:
        raise ValueError("пустая номенклатура")
    return s.split("-")


def _span_for_band(south_sec: int) -> int:
    """Сколько листов 1:100k объединено по долготе в данном поясе (1, 2 или 4)."""
    if south_sec >= 76 * _DEG:
        return 4
    if south_sec >= 60 * _DEG:
        return 2
    return 1


def parse_nomenclature(code: str) -> Sheet:
    parts = _split(code)
    try:
        return _parse(parts)
    except ValueError as e:
        raise ValueError(f"не удалось разобрать номенклатуру «{code}»: {e}") from None


def _parse(parts: List[str]) -> Sheet:
    row_ch = parts[0].upper()
    row_ch = _CYR_ROW.get(row_ch, row_ch)
    if len(row_ch) != 1 or not ("A" <= row_ch <= "V"):
        raise ValueError("буква ряда")
    row = ord(row_ch) - 65
    if not parts[1:] or not parts[1].isdigit():
        raise ValueError("колонна")
    col = int(parts[1])
    if not 1 <= col <= 60:
        raise ValueError("колонна вне 1..60")

    south = row * _M_H
    west = (col - 1) * _M_W - 180 * _DEG
    w, h = _M_W, _M_H
    code_parts = [row_ch, str(col)]
    scale = 1_000_000
    rest = parts[2:]
    if not rest:
        return _make(code_parts, scale, west, south, w, h)

    tok = rest[0]
    if tok[0].isdigit():
        # 1:100k (возможно сдвоенный/счетверённый), далее 50k/25k/10k
        nums = [int(n) for n in tok.split(",") if n != ""]
        if any(not n.isdigit() for n in tok.split(",")) or not nums:
            raise ValueError("номер листа 1:100k")
        span = _span_for_band(south)
        if len(nums) not in (1, span):
            raise ValueError("число листов в сдвоенном листе")
        n0 = nums[0]
        if not 1 <= n0 <= 144 or any(b != n0 + i for i, b in enumerate(nums)):
            raise ValueError("номер листа 1:100k")
        r, c = divmod(n0 - 1, 12)
        if len(nums) > 1 and c % len(nums) != 0:
            raise ValueError("сдвоенный лист начинается не с нужной колонны")
        w, h = _S100
        west += c * w
        south += _M_H - (r + 1) * h
        w *= len(nums)
        code_parts.append(",".join(str(n) for n in nums))
        scale = 100_000
        rest = rest[1:]
        # 1:50k, 1:25k, 1:10k: только от одиночной ячейки
        steps = [(50_000, True), (25_000, False), (10_000, None)]
        for sc, upper in steps:
            if not rest:
                break
            if len(nums) > 1:
                w = w // len(nums)  # подлист берём как одиночную ячейку 100k
                nums = nums[:1]
            tk = rest[0]
            if upper is None:
                if tk not in ("1", "2", "3", "4"):
                    raise ValueError("номер 1:10k")
                idx = int(tk) - 1
                code_parts.append(tk)
            else:
                if len(tk) != 1:
                    raise ValueError("буква 1:50k/1:25k")
                idx = _letter_cell(tk, upper)
                code_parts.append((_UP_LETTERS if upper else _LOW_LETTERS)[idx])
            w, h = w // 2, h // 2
            west += (idx % 2) * w
            south += (1 - idx // 2) * h
            scale = sc
            rest = rest[1:]
        if rest:
            raise ValueError("лишние части кода")
        return _make(code_parts, scale, west, south, w, h)

    if len(rest) == 1:
        tk = "".join(_ROMAN_FIX.get(ch, ch) for ch in tok.upper())
        if re.fullmatch(r"[IVXL]+", tk):
            n = _roman_to_int(tk)
            if not 1 <= n <= 36:
                raise ValueError("номер 1:200k")
            r, c = divmod(n - 1, 6)
            w, h = _S200
            west += c * w
            south += _M_H - (r + 1) * h
            return _make(code_parts + [tk], 200_000, west, south, w, h)
        idx = _letter_cell(tok, True)  # 1:500k
        w, h = _S500
        west += (idx % 2) * w
        south += (1 - idx // 2) * h
        return _make(code_parts + [_UP_LETTERS[idx]], 500_000, west, south, w, h)
    raise ValueError("не распознан масштаб")


def _make(code_parts: List[str], scale: int, west: int, south: int, w: int, h: int) -> Sheet:
    if south < 0 or south + h > _LAT_MAX_ROW * _M_H:
        raise ValueError("широта вне допустимой")
    bounds = (west / _DEG, south / _DEG, (west + w) / _DEG, (south + h) / _DEG)
    return Sheet("-".join(code_parts), scale, bounds)


def _code_at(scale: int, lon_sec: int, lat_sec: int) -> str:
    """Код листа заданного масштаба, содержащего точку (секунды; lon от -180°)."""
    if not 0 <= lat_sec < _LAT_MAX_ROW * _M_H:
        raise ValueError("за пределами разграфки по широте")
    lon_sec = (lon_sec + 180 * _DEG) % (360 * _DEG)  # от западной границы колонны 1
    row, y = divmod(lat_sec, _M_H)
    col, x = divmod(lon_sec, _M_W)
    parts = [chr(65 + row), str(col + 1)]
    if scale == 1_000_000:
        return "-".join(parts)
    if scale == 500_000:
        r, c = 1 - y // _S500[1], x // _S500[0]
        parts.append(_UP_LETTERS[r * 2 + c])
        return "-".join(parts)
    if scale == 200_000:
        r, c = 5 - y // _S200[1], x // _S200[0]
        parts.append(_int_to_roman(r * 6 + c + 1))
        return "-".join(parts)
    r, c = 11 - y // _S100[1], x // _S100[0]
    num = r * 12 + c + 1
    if scale == 100_000:
        span = _span_for_band(row * _M_H)
        if span > 1:
            c0 = c - c % span
            num = r * 12 + c0 + 1
            parts.append(",".join(str(num + i) for i in range(span)))
        else:
            parts.append(str(num))
        return "-".join(parts)
    parts.append(str(num))
    y %= _S100[1]
    x %= _S100[0]
    for sc, upper in ((50_000, True), (25_000, False), (10_000, None)):
        ww, hh = _SCALE_CELL[sc]
        rr, cc = 1 - y // hh, x // ww
        idx = rr * 2 + cc
        parts.append(str(idx + 1) if upper is None else (_UP_LETTERS if upper else _LOW_LETTERS)[idx])
        y %= hh
        x %= ww
        if sc == scale:
            return "-".join(parts)
    raise ValueError(f"неизвестный масштаб {scale}")


def adjacent(code: str, direction: str) -> str:
    """Соседний лист того же масштаба: direction in N/S/E/W."""
    d = direction.upper()
    if d not in ("N", "S", "E", "W"):
        raise ValueError(f"направление должно быть N/S/E/W, получено «{direction}»")
    sh = parse_nomenclature(code)
    w, s, e, n = (round(v * _DEG) for v in sh.bounds)
    cx, cy = (w + e) // 2, (s + n) // 2
    if d == "N":
        cy = n + (n - s) // 2
    elif d == "S":
        cy = s - (n - s) // 2
    elif d == "E":
        cx = e + (e - w) // 2
    else:
        cx = w - (e - w) // 2
    # сдвоенный/счетверённый лист: берём точку внутри, а не на стыке ячеек
    return _code_at(sh.scale, cx, cy)


def gk_zone(lon: float) -> int:
    """Номер 6-градусной зоны Гаусса-Крюгера (1..60) для долготы (−180..180)."""
    if lon < 0:
        lon += 360
    return int(lon // 6) % 60 + 1


def sk42_epsg(zone: int) -> int:
    """EPSG «Pulkovo 1942 / Gauss-Kruger zone N» (28404..28432)."""
    if not 4 <= zone <= 32:
        raise ValueError(f"для СК-42 в EPSG есть только зоны 4..32, получено {zone}")
    return 28400 + zone
