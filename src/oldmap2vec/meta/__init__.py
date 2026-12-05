# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""Этап «meta» (ответственный: chat-3).

Метаданные листа из зарамочного оформления.

Вход:  image.tif, layout.json (frame_corners, margin_text_boxes)
Выход: 02_meta/meta.json (contracts.SheetMeta)

OCR (Tesseract rus+eng): полосы за рамкой → номенклатура, масштаб, годы, издатель, тип карты;
номенклатуры, подписанные у середин сторон рамки, — это СОСЕДНИЕ листы (SheetMeta.adjacent),
собственная номенклатура выводится из них; подписи градусов в углах рамки → bounds_deg.
Опция `overrides` (dict) задаёт поля руками — их имена пишутся в SheetMeta.manual_overrides.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from ..workdir import WorkDir


def run(wd: WorkDir, overrides: Optional[Dict[str, Any]] = None, **opts: Any) -> None:
    from .stage import run_meta

    run_meta(wd, overrides=overrides, **opts)
