# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""Реестр этапов конвейера и их последовательный запуск."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Dict, List

from .workdir import WorkDir


class StageNotImplemented(NotImplementedError):
    """Этап ещё не реализован (каркас)."""


@dataclass(frozen=True)
class Stage:
    name: str
    module: str  # подпакет oldmap2vec.<module>, в нём функция run(wd, **opts)
    owner: str  # какой рабочий чат отвечает (см. docs/PLAN.md §5)
    help: str
    output: str  # имя свойства WorkDir с главным выходом этапа (по нему судим, что этап выполнен)


STAGES: List[Stage] = [
    Stage("ingest", "ingest", "chat-0", "Скан → нормализованное изображение + sheet.json", "sheet_json"),
    Stage("layout", "layout", "chat-3", "Разметка листа: поле карты, рамка, легенда, зарамка", "layout_json"),
    Stage("meta", "meta", "chat-3", "OCR зарамки: номенклатура, масштаб, годы, тип карты", "meta_json"),
    Stage("georef", "georef", "chat-2", "Привязка: номенклатура/рамка/GCP → georef.tif", "georef_json"),
    Stage("legend", "legend", "chat-5", "Легенда листа + выбор редакции KB → legend.json", "legend_json"),
    Stage("segment", "segment", "chat-4", "Растр классов по цветам/штриховкам/линиям", "segments_json"),
    Stage("vectorize", "vectorize", "chat-4", "Растр классов → чистая векторная геометрия", "raw_gpkg"),
    Stage("classify", "classify", "chat-5", "Классы + целевые коды (crosswalk) → result.gpkg", "result_gpkg"),
    Stage("export", "export", "chat-6", "result.gpkg → SHP/GeoJSON/KML/DXF/MIF/TAB/GML/FGB", "export_dir"),
    Stage("qa", "qa", "chat-6", "HTML-отчёт о качестве", "report_html"),
]

STAGE_NAMES = [s.name for s in STAGES]


def get_stage(name: str) -> Stage:
    for s in STAGES:
        if s.name == name:
            return s
    raise KeyError(f"Неизвестный этап: {name}. Есть: {', '.join(STAGE_NAMES)}")


def not_implemented(stage_name: str) -> StageNotImplemented:
    s = get_stage(stage_name)
    return StageNotImplemented(
        f"Этап «{s.name}» пока не реализован (ответственный: {s.owner}). {s.help}"
    )


def stage_status(wd: WorkDir) -> Dict[str, bool]:
    """Какие этапы уже выполнены в рабочем каталоге (для GUI и `run --from`)."""
    return {s.name: getattr(wd, s.output).exists() for s in STAGES}


def run_stage(name: str, wd: WorkDir, **opts: Any) -> None:
    stage = get_stage(name)
    mod = importlib.import_module(f"oldmap2vec.{stage.module}")
    mod.run(wd, **opts)


def run_all(wd: WorkDir, start: str = "layout", stop: str = "qa", **opts: Any) -> None:
    """Запускает этапы от start до stop включительно (ingest — отдельно, ему нужен скан)."""
    i, j = STAGE_NAMES.index(start), STAGE_NAMES.index(stop)
    for s in STAGES[i : j + 1]:
        run_stage(s.name, wd, **opts)
