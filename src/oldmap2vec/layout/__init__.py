# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""Этап «layout» (ответственный: chat-3).

Разметка листа.

Вход:  sheet.json, 00_ingest/image.tif
Выход: 01_layout/layout.json (contracts.Layout)

Найти поле карты (внутри внутренней рамки), 4 угла рамки (если есть),
блоки легенды и зарамочного текста. Если разметку не удалось найти
автоматически — layout.json можно создать вручную/из QGIS.
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

from ..workdir import WorkDir

BBox = Tuple[int, int, int, int]


def detect_frame(img: Any) -> Optional[List[Tuple[float, float]]]:
    """Углы внутренней рамки листа (ЛВ, ПВ, ПН, ЛН) в пикселях или None."""
    from .frame import detect_frame as _impl

    return _impl(img)


def find_swatches(img: Any) -> List[BBox]:
    """Плашки легенды: небольшие однотонные прямоугольники в обводке, выстроенные в столбец."""
    from .swatches import find_swatches as _impl

    return _impl(img)


def run(wd: WorkDir, **opts: Any) -> None:
    from .stage import run_layout

    run_layout(wd, **opts)
