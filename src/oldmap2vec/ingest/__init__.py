# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""Этап «ingest» (ответственный: chat-0).

Вход:  файл скана (TIFF/JPEG/PNG/BMP)
Выход: sheet.json (contracts.SheetInfo), 00_ingest/image.tif (RGB, 8 бит, LZW),
       00_ingest/preview.jpg (превью для GUI)

Если скан уже привязан (GeoTIFF из QGIS), это не мешает: привязку подхватит
этап georef из исходного файла (SheetInfo.scan_file).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional

from ..contracts import PREVIEW_MAX, SheetInfo
from ..workdir import WorkDir


def make_sheet_id(scan: Path) -> str:
    """Имя листа из имени файла: только [A-Za-zА-Яа-я0-9_-]."""
    sid = re.sub(r"[^\w\-]+", "_", scan.stem, flags=re.UNICODE).strip("_")
    return sid or "sheet"


def run(wd: WorkDir, scan: Optional[Path | str] = None, **opts: Any) -> SheetInfo:
    if scan is None:
        raise ValueError("ingest: нужен путь к скану (scan=...)")
    scan = Path(scan)
    if not scan.exists():
        raise FileNotFoundError(scan)

    from PIL import Image  # ленивый импорт

    Image.MAX_IMAGE_PIXELS = None  # сканы A0 при 300+ dpi — сотни мегапикселей
    with Image.open(scan) as im:
        dpi = im.info.get("dpi", (None, None))[0]
        rgb = im.convert("RGB")
        wd.image.parent.mkdir(parents=True, exist_ok=True)
        save_kw: dict = {"compression": "tiff_lzw"}
        if dpi:
            save_kw["dpi"] = (float(dpi), float(dpi))
        rgb.save(wd.image, format="TIFF", **save_kw)
        width, height = rgb.size
        scale = min(1.0, PREVIEW_MAX / max(width, height))
        prev = rgb if scale == 1.0 else rgb.resize((max(1, round(width * scale)), max(1, round(height * scale))), Image.LANCZOS)
        prev.save(wd.preview, format="JPEG", quality=85)

    info = SheetInfo(
        sheet_id=make_sheet_id(scan),
        scan_file=str(scan.resolve()),
        width=width,
        height=height,
        dpi=float(dpi) if dpi else None,
        preview_scale=scale,
    )
    wd.write_model(wd.sheet_json, info)
    return info
