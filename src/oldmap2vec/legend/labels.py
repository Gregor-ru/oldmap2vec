# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""Нормализация и сопоставление подписей легенды с классами crosswalk."""

from __future__ import annotations

import csv
import difflib
import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

STOPWORDS = {"и", "в", "на", "по", "с", "со", "для", "из", "от", "при", "к", "а", "или"}
THRESHOLD = 0.6

_PREREFORM = str.maketrans({"ѣ": "е", "Ѣ": "е", "і": "и", "І": "и", "ѳ": "ф", "Ѳ": "ф", "ё": "е", "Ё": "е", "ѵ": "и"})


def normalize(text: str) -> str:
    t = (text or "").lower().translate(_PREREFORM)
    t = re.sub(r"ъ\b", "", t)  # твёрдый знак в конце слова
    t = re.sub(r"[®©°™]", "", t)  # мусор OCR внутри слов
    t = re.sub(r"[^\w\s]|_", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def tokens(text: str) -> List[str]:
    return [w for w in normalize(text).split() if w not in STOPWORDS and not w.isdigit()]


def _sim(a: str, b: str) -> float:
    if a == b:
        return 1.0
    m = min(len(a), len(b))
    if m <= 3:
        return 0.0
    p = 0
    for x, y in zip(a, b):
        if x != y:
            break
        p += 1
    if p >= max(4, m - 2):
        return 0.9
    if m >= 5:
        r = difflib.SequenceMatcher(None, a, b).ratio()
        if r >= 0.85:
            return r - 0.05
    return 0.0


def _phrase_score(t: List[str], c: List[str]) -> float:
    if not t or not c:
        return 0.0
    used = set()
    total = 0.0
    for w in c:
        best, bi = 0.0, -1
        for i, v in enumerate(t):
            if i in used:
                continue
            s = _sim(w, v)
            if s > best:
                best, bi = s, i
        if bi >= 0:
            used.add(bi)
            total += best
    if len(t) <= 2:  # короткая подпись: OCR мог исказить слово, лишние слова штрафуем мягко
        extra = len(t) - len(used)
        return total / len(c) * (1.0 - 0.4 * extra / len(t))
    return total / max(len(t), len(c))


def _kb_root(kb_root: Optional[Path]) -> Path:
    from .. import kb

    return Path(kb_root or kb.default_kb_root())


@lru_cache(maxsize=8)
def _phrases(root: str) -> Tuple[Tuple[str, Tuple[str, ...]], ...]:
    from .. import kb

    out: List[Tuple[str, Tuple[str, ...]]] = []
    for sc, row in kb.load_crosswalk(Path(root)).items():
        if sc == "unclassified":
            continue
        for part in row["name_ru"].split("/"):
            tk = tuple(tokens(part))
            if tk:
                out.append((sc, tk))
    syn = Path(root) / "synonyms.csv"
    if syn.exists():
        with open(syn, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                tk = tuple(tokens(r["synonym"]))
                if tk:
                    out.append((r["source_class"], tk))
    return tuple(out)


def match_label(text: str, kb_root: Optional[Path] = None) -> Tuple[Optional[str], float]:
    """Подпись легенды → (source_class, уверенность) или (None, 0.0); порог 0.6."""
    t = tokens(text)
    if not t:
        return None, 0.0
    best: Dict[str, float] = {}
    for sc, c in _phrases(str(_kb_root(kb_root))):
        s = _phrase_score(t, list(c))
        if s > best.get(sc, 0.0):
            best[sc] = s
    if not best:
        return None, 0.0
    ranked = sorted(best.items(), key=lambda kv: -kv[1])
    sc, conf = ranked[0]
    if len(ranked) > 1 and ranked[1][1] >= conf - 0.05 and conf < 0.95:
        conf *= 0.7  # неоднозначно: два класса одинаково подходят
    if conf < THRESHOLD:
        return None, 0.0
    return sc, round(min(conf, 0.98), 3)
