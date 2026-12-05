# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""База знаний условных знаков (ответственный за ДАННЫЕ: chat-1, за код: chat-0).

Данные лежат в каталоге ``kb/`` в корне репозитория (CC BY-NC 4.0):

- ``kb/<map_type>/*.yaml`` — редакции условных знаков, формат: ``kb/schema.json``;
- ``kb/crosswalk.csv`` — source_class → OSM / CORINE / Росреестр / RSC.

Правило выбора редакции: среди редакций нужного типа карты, покрывающих масштаб,
берётся последняя с ``valid_from <= год_издания`` (и ``valid_to`` не раньше года).
"""

from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

CROSSWALK_COLUMNS = [
    "source_class",
    "name_ru",
    "geometry",
    "osm_tags",
    "corine",
    "rr_ugodye",
    "rr_vri",
    "rsc_code",
    "reliability",
    "notes",
]


def default_kb_root() -> Path:
    env = os.environ.get("OLDMAP2VEC_KB")
    if env:
        return Path(env)
    # src/oldmap2vec/kb/__init__.py → корень репозитория
    return Path(__file__).resolve().parents[3] / "kb"


@dataclass
class Edition:
    edition: str
    map_type: str
    scales: List[int]
    valid_from: int
    valid_to: Optional[int]
    title: str
    symbols: List[Dict[str, Any]]
    path: Path
    raw: Dict[str, Any] = field(repr=False, default_factory=dict)

    def symbol(self, symbol_id: str) -> Dict[str, Any]:
        for s in self.symbols:
            if s["id"] == symbol_id:
                return s
        raise KeyError(f"{self.edition}: нет знака {symbol_id}")


def _schema(kb_root: Path) -> Dict[str, Any]:
    return json.loads((kb_root / "schema.json").read_text(encoding="utf-8"))


def load_edition(path: Path, kb_root: Optional[Path] = None, validate: bool = True) -> Edition:
    import yaml  # ленивый импорт

    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if validate:
        import jsonschema

        jsonschema.validate(data, _schema(kb_root or default_kb_root()))
    return Edition(
        edition=data["edition"],
        map_type=data["map_type"],
        scales=list(data["scales"]),
        valid_from=int(data["valid_from"]),
        valid_to=data.get("valid_to"),
        title=data["title"],
        symbols=list(data.get("symbols") or []),
        path=path,
        raw=data,
    )


def list_editions(kb_root: Optional[Path] = None, validate: bool = True) -> List[Edition]:
    root = Path(kb_root or default_kb_root())
    files = sorted(p for p in root.glob("*/*.yaml") if not p.name.startswith("_"))
    eds = [load_edition(p, root, validate) for p in files]
    ids = [e.edition for e in eds]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise ValueError(f"Повторяющиеся id редакций: {sorted(dup)}")
    return eds


def select_edition(
    map_type: str,
    scale: Optional[int],
    year: Optional[int],
    kb_root: Optional[Path] = None,
) -> Optional[Edition]:
    """Подходящая редакция или None (тогда — выбор вручную / только легенда листа)."""
    cands = [e for e in list_editions(kb_root) if e.map_type == map_type]
    if scale is not None:
        cands = [e for e in cands if scale in e.scales]
    if year is None:
        return cands[0] if len(cands) == 1 else None
    cands = [
        e for e in cands if e.valid_from <= year and (e.valid_to is None or year <= e.valid_to)
    ]
    if not cands:
        return None
    return max(cands, key=lambda e: e.valid_from)


def load_crosswalk(kb_root: Optional[Path] = None) -> Dict[str, Dict[str, str]]:
    root = Path(kb_root or default_kb_root())
    with open(root / "crosswalk.csv", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != CROSSWALK_COLUMNS:
            raise ValueError(f"crosswalk.csv: колонки {reader.fieldnames}, ожидались {CROSSWALK_COLUMNS}")
        rows: Dict[str, Dict[str, str]] = {}
        for row in reader:
            sc = row["source_class"]
            if sc in rows:
                raise ValueError(f"crosswalk.csv: повтор source_class {sc}")
            rows[sc] = row
    return rows
