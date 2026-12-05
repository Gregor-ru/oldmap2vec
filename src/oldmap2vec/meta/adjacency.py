# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""Соседние листы по подписям у середин сторон рамки → собственная номенклатура.

OCR мелких подписей в разрывах рамки ненадёжен (теряет букву, путает цифры), поэтому для каждой
стороны собирается много вариантов распознавания, а собственная номенклатура выбирается по голосованию:
кандидат тем лучше, чем больше сторон подтверждают подпись, ожидаемую для его соседей.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from .parse import normalize_nomenclature

OPPOSITE = {"N": "S", "S": "N", "W": "E", "E": "W"}


def _step(code: str, direction: str) -> Optional[str]:
    try:
        from ..georef.nomenclature import adjacent

        return adjacent(code, direction)
    except Exception:
        return None


def _number_part(code: str) -> str:
    return "-".join(code.split("-")[2:])


def _evidence(expected: str, texts: List[str]) -> int:
    """2 — в тексте ровно ожидаемый код; 1 — совпала хотя бы числовая часть (буква/колонна OCR потеряны)."""
    best = 0
    num = _number_part(expected)
    if not num:
        return 0
    if "," in num:
        parts = [re.escape(p) for p in num.split(",")]
        pat = r"(?<!\d)" + r"\D{0,40}".join(parts) + r"(?!\d)"  # OCR рвёт «113,114» и теряет запятую
    elif num.isdigit():
        pat = r"(?<!\d)" + re.escape(num) + r"(?!\d)"
    else:  # римские и дробные части — требуем целое «слово» и префикс, чтобы не ловить случайные буквы
        pat = r"(?<![\w])" + re.escape(num).replace(r"\-", r"\s*[-–—]\s*") + r"(?![\w])"
    for t in texts:
        nm = normalize_nomenclature(t)
        if nm and nm[0] == expected:
            return 2
        if len(num) >= 3 and re.search(pat, t):
            best = 1
    return best


def choose_own(
    side_texts: Dict[str, List[str]],
    direct: Optional[str] = None,
) -> Tuple[Optional[str], Dict[str, str], Dict[str, str]]:
    """→ (собственная номенклатура или None, {сторона: ожидаемая подпись соседа с подтверждением}, {сторона: полный код из OCR})."""
    full: Dict[str, str] = {}
    cands: List[str] = []
    if direct:
        cands.append(direct)
    for side, texts in side_texts.items():
        votes: Dict[str, int] = {}
        for t in texts:
            nm = normalize_nomenclature(t)
            if nm:
                votes[nm[0]] = votes.get(nm[0], 0) + 1
        if votes:
            full[side] = max(votes.items(), key=lambda kv: kv[1])[0]
        for code in votes:
            own = _step(code, OPPOSITE[side])
            if own and own not in cands:
                cands.append(own)
    best: Optional[str] = None
    best_score = 0
    best_ev: Dict[str, int] = {}
    for own in cands:
        ev: Dict[str, int] = {}
        for side, texts in side_texts.items():
            exp = _step(own, side)
            if exp:
                ev[side] = _evidence(exp, texts)
        score = sum(ev.values()) + (1 if own == direct else 0)
        if score > best_score:
            best, best_score, best_ev = own, score, ev
    if best is None or best_score < 2:
        return None, {}, full
    adj = {}
    for side, e in best_ev.items():
        if e > 0:
            exp = _step(best, side)
            if exp:
                adj[side] = exp
    return best, adj, full
