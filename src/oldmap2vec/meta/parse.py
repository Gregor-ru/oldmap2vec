# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""Разбор строк зарамочного оформления в SheetMeta (без OCR).

Регулярные выражения рассчитаны на мусор OCR и на дореформенную орфографию
(ѣ, і, ъ, ѳ): перед поиском текст приводится к «упрощённому» виду.
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

from ..contracts import MapType, SheetMeta

_DASH = "-–—−‑"
_YEAR = r"(1[5-9]\d\d|20[0-2]\d)"

# --- нормализация ------------------------------------------------------------

_REFORM = str.maketrans({"ѣ": "е", "Ѣ": "Е", "і": "и", "І": "И", "ѳ": "ф", "Ѳ": "Ф", "ѵ": "и", "Ѵ": "И"})


def simplify(text: str) -> str:
    """нижний регистр, без ѣ/і/ѳ, ё→е, «ъ» в конце слова убрано, пробелы схлопнуты."""
    t = text.translate(_REFORM).lower().replace("ё", "е")
    t = re.sub(r"ъ(?=\W|$)", "", t)
    return re.sub(r"\s+", " ", t)


# --- номенклатура --------------------------------------------------------------

_CYR2LAT = {"А": "A", "В": "B", "С": "C", "Е": "E", "Н": "H", "К": "K", "М": "M", "О": "O", "Р": "P", "Т": "T", "Х": "X", "У": "Y"}
_ROMAN = r"[IVXLСХІl]{1,6}"  # латиница + кириллические С/Х/І, которые OCR путает с римскими
_D = "[" + re.escape(_DASH) + "]"
_NOMEN_RE = re.compile(
    r"(?<![\w])([A-ZА-ЯЁ])\s*" + _D + r"\s*(\d{1,2})\s*" + _D + r"\s*"
    r"(\d{1,3}(?:\s*,\s*\d{1,3}){0,3}|" + _ROMAN + r")"
    r"(?:\s*" + _D + r"\s*([А-Га-гA-Da-d])(?:\s*" + _D + r"\s*([А-Га-гA-Da-d]|[1-4]))?(?:\s*" + _D + r"\s*([1-4]))?)?"
)


def _fix_roman(s: str) -> str:
    return s.translate(str.maketrans({"С": "C", "Х": "X", "І": "I", "l": "I"}))


def _own_normalize(m: re.Match[str]) -> str:
    letter = m.group(1).upper()
    letter = _CYR2LAT.get(letter, letter)
    parts = [letter, str(int(m.group(2)))]
    third = m.group(3)
    if re.fullmatch(_ROMAN, third):
        third = _fix_roman(third)
    else:
        third = re.sub(r"\s+", "", third)
    parts.append(third)
    for g in (4, 5, 6):
        if m.group(g):
            parts.append(m.group(g))
    return "-".join(parts)


def _scale_from_code(code: str) -> Optional[int]:
    """Минимальная оценка масштаба по структуре кода (если parse_nomenclature недоступна)."""
    n = len(code.split("-"))
    third = code.split("-")[2] if n > 2 else ""
    if n == 3:
        return 200000 if re.fullmatch(r"[IVXL]+", third) else 100000
    if n == 4:
        return 50000
    if n == 5:
        return 25000
    if n == 6:
        return 10000
    return None


def _pair_tail(raw: str, m: re.Match[str], code: str) -> str:
    """Сдвоенный лист 1:100 000: OCR часто теряет «,104» (оно уходит отдельным словом) — достраиваем."""
    parts = code.split("-")
    if len(parts) != 3 or not parts[2].isdigit():
        return code
    n = int(parts[2])
    tail = re.match(r"[\s,.;]*(\d{1,3})(?!\d)", raw[m.end() :])
    if tail and int(tail.group(1)) == n + 1 and n % 2 == 1 and parts[0] >= "P":
        return f"{code},{n + 1}"
    return code


def normalize_nomenclature(raw: str) -> Optional[Tuple[str, Optional[int]]]:
    """Находит номенклатуру в строке → (нормализованный код, масштаб) или None."""
    for m in _NOMEN_RE.finditer(raw):
        cand = _pair_tail(raw, m, _own_normalize(m))
        try:
            from ..georef.nomenclature import parse_nomenclature

            sh = parse_nomenclature(cand)
            return sh.code, sh.scale
        except NotImplementedError:
            return cand, _scale_from_code(cand)
        except Exception:
            continue  # код не разобрался — вероятно, мусор OCR
    return None


# --- годы ------------------------------------------------------------------------

_SURVEY_KW = r"(?:съем\w*|сьем\w*|изслед\w*|обслед\w*|топограф\w* съем\w*)"
_EDITION_KW = r"(?:издан\w*|изд\.|составлен\w*|сост\.|печат\w*)"
_ANY_KW = re.compile(_SURVEY_KW + "|" + _EDITION_KW)


def _fix_digits(s: str) -> str:
    """OCR: «l979» → «1979», «19О4» → «1904» внутри четырёхзнаковых токенов."""

    def fix(m: re.Match[str]) -> str:
        return m.group(0).translate(str.maketrans({"l": "1", "I": "1", "|": "1", "O": "0", "О": "0", "o": "0", "S": "5", "З": "3"}))

    return re.sub(r"(?<![\w])[lI|1][\dlIOО|oS]{3}(?![\w])", fix, s)


def _years_after(text: str, kw_re: str) -> List[int]:
    """Годы, идущие после ключевого слова и до следующего ключевого слова другой группы."""
    out: List[int] = []
    for m in re.finditer(kw_re, text):
        seg = text[m.end() : m.end() + 60]
        nxt = _ANY_KW.search(seg)
        if nxt:
            seg = seg[: nxt.start()]
        for y in re.finditer(r"(?<!\d)" + _YEAR + r"(?!\d)", seg):
            out.append(int(y.group(1)))
        if not out:  # OCR: «1954» → «1054» (девятка прочитана как нуль) — рядом со словом «издание/съёмка» это 19xx
            for y in re.finditer(r"(?<!\d)10(\d\d)(?!\d)", seg):
                out.append(1900 + int(y.group(1)))
        # цепочка «1898 и 1899 годов» — берём все годы подряд, остановившись на словах
    return out


# --- масштаб ---------------------------------------------------------------------


def _find_scale(text: str, low: str) -> Optional[int]:
    m = re.search(r"1\s*[:;]\s*(\d{1,3}(?:[  .,']\d{3})+|\d{3,7})(?!\d)", text)
    if m:
        v = int(re.sub(r"\D", "", m.group(1)))
        if 500 <= v <= 10_000_000:
            return v
    m = re.search(r"в\s*1\s*(?:сантиметр\w*|см)\.?\s*(\d+(?:[.,]\d+)?)\s*(километр\w*|км|метр\w*|м)\b", low)
    if m:
        n = float(m.group(1).replace(",", "."))
        unit = m.group(2)
        meters = n * (1000 if unit.startswith(("к",)) else 1)
        v = int(round(meters * 100))
        if 500 <= v <= 10_000_000:
            return v
    return None


# --- издатель / тип -----------------------------------------------------------------

_PUBLISHERS = [
    (r"гугк|главн\w* управлен\w* геодез", "ГУГК"),
    (r"втуг?ш|\bвту\b|военно-?топографическ\w* управлен", "ВТУ ГШ"),
    (r"генеральн\w* штаб|генштаб|\bгш\b", "ГШ"),
    (r"корпус\w* военных топограф|\bквт\b", "КВТ"),
    (r"глав\w*\s+управлен\w*\s+геодез", "ГУГК"),
]

_SOIL = re.compile(r"почвенн|почвовед")
_LANDUSE = re.compile(r"землеполь|землепользован|землеустро|колхоз|совхоз|угоди|угодь|пастбищн|межеван|генеральн\w* план|дач[аи] ")
_TOPO = re.compile(r"топографическ|военно-?топограф")


def _map_type(low: str, has_nomenclature: bool) -> MapType:
    if _SOIL.search(low):
        return MapType.soil
    if _LANDUSE.search(low):
        return MapType.landuse
    if has_nomenclature or _TOPO.search(low):
        return MapType.topo
    return MapType.unknown


def _title(lines: List[str], mt: MapType) -> Optional[str]:
    """Название: самая длинная строка с ключевым словом типа карты (без мусорных символов OCR)."""
    if mt not in (MapType.landuse, MapType.soil):
        return None
    pat = _SOIL if mt == MapType.soil else _LANDUSE
    best: Optional[str] = None
    for ln in lines:
        t = re.sub(r"[|_=~`<>\\]+", " ", ln)
        t = re.sub(r"\s+", " ", t).strip(" .,;:-")
        letters = sum(ch.isalpha() for ch in t)
        if pat.search(simplify(t)) and letters >= 8 and letters >= 0.6 * len(t):
            if best is None or letters > sum(ch.isalpha() for ch in best):
                best = t
    return best


# --- публичные функции ---------------------------------------------------------------


def parse_text(lines: List[str]) -> SheetMeta:
    """Строки OCR зарамки → SheetMeta (без adjacent/bounds_deg: их ставит этап meta по положению)."""
    lines = list(lines)
    text = "\n".join(_fix_digits(ln) for ln in lines)
    low = simplify(text)

    nomen = None
    for ln in lines:
        nomen = normalize_nomenclature(ln)
        if nomen:
            break
    code, nscale = nomen if nomen else (None, None)

    ys = _years_after(low, _SURVEY_KW)
    ye = _years_after(low, _EDITION_KW)
    year_survey = max(ys) if ys else None
    if year_survey is None:  # слово «Изследованіе» OCR портит, а «1898 и 1899 годовъ» читается хорошо
        m = re.search(r"(?<!\d)" + _YEAR + r"\s*(?:и|-|–|—|,)\s*" + _YEAR + r"\s*год", low)
        if m:
            year_survey = max(int(m.group(1)), int(m.group(2)))
    year_edition = ye[0] if ye else None

    scale = _find_scale(text, low)
    if scale is None and nscale:
        scale = nscale

    publisher = None
    for pat, name in _PUBLISHERS:
        if re.search(pat, low):
            publisher = name
            break

    mt = _map_type(low, code is not None)
    return SheetMeta(
        map_type=mt,
        nomenclature=code,
        scale=scale,
        year_survey=year_survey,
        year_edition=year_edition,
        publisher=publisher,
        title=_title(lines, mt),
        raw_text=lines,
    )


_COORD_RE = re.compile(r"(\d{1,3})\s*[°º˚*]\s*(?:(\d{1,2})\s*(?:['′’`´‘]|(?=\D|$)))?\s*(?:(\d{1,2})\s*(?:\"|″|''|′′))?")


def parse_coord_label(text: str) -> Optional[float]:
    """\"61°00'\" → 61.0; не координата → None."""
    m = _COORD_RE.search(text)
    if not m:
        return None
    deg = int(m.group(1))
    minutes = int(m.group(2)) if m.group(2) else 0
    seconds = int(m.group(3)) if m.group(3) else 0
    if deg > 180 or minutes >= 60 or seconds >= 60:
        return None
    return deg + minutes / 60.0 + seconds / 3600.0
