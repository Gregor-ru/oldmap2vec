# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""Этап «export» (ответственный: chat-6).

Экспорт результата во все форматы.

Кроме файлов форматов пишет README.txt и all.zip.

Вход:  07_result/result.gpkg
Выход: 08_export/<format>/... для форматов из export.FORMATS

GPKG — мастер; SHP/MIF/TAB/DXF — с кириллицей (encoding), DXF: слой = класс;
GeoJSON/KML — в WGS84. Для Панорамы — MIF/MID или SHP (+ docs/import-panorama.md).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from ..workdir import WorkDir

# Формат -> (драйвер OGR, расширение, примечание). Мастер — GPKG.
FORMATS = {
    "gpkg": ("GPKG", ".gpkg", "мастер-формат"),
    "shp": ("ESRI Shapefile", ".shp", "по файлу на слой; имена полей ≤10 символов"),
    "geojson": ("GeoJSON", ".geojson", "только WGS84"),
    "kml": ("KML", ".kml", "только WGS84"),
    "dxf": ("DXF", ".dxf", "атрибуты теряются, слой DXF = класс"),
    "tab": ("MapInfo File", ".tab", "MapInfo TAB"),
    "mif": ("MapInfo File", ".mif", "MIF/MID — рекомендуемый вход для Панорамы"),
    "gml": ("GML", ".gml", ""),
    "fgb": ("FlatGeobuf", ".fgb", "по файлу на слой"),
}


def _parse_formats(formats: Any) -> List[str]:
    if formats is None or formats == "":
        return list(FORMATS)
    if isinstance(formats, str):
        formats = formats.replace(";", ",").replace(" ", ",").split(",")
    out = [str(f).strip().lower() for f in formats if str(f).strip()]
    return out or list(FORMATS)


def export_result(result_gpkg: Any, out_dir: Any, formats: Optional[List[str]] = None, encoding: str = "UTF-8") -> Dict[str, List[Path]]:
    """result.gpkg → out_dir/<формат>/...; возвращает {формат: [файлы]}. Неизвестный формат → ValueError."""
    from .writers import read_layers, write_format

    fmts = _parse_formats(formats)
    unknown = [f for f in fmts if f not in FORMATS]
    if unknown:
        raise ValueError(f"Неизвестный формат: {', '.join(unknown)}. Есть: {', '.join(FORMATS)}")
    layers = read_layers(Path(result_gpkg))
    out_dir = Path(out_dir)
    return {f: write_format(f, layers, out_dir / f, encoding) for f in fmts}


_README = """oldmap2vec: экспорт результата
================================

Каждый формат лежит в своей папке. Мастер-формат: gpkg/result.gpkg (все слои, все поля).

{lines}

Слои: areas (площади), lines (линии), points (точки), labels (подписи), sheet (рамка листа).
Кодировка атрибутов shp/mif/tab: {encoding}. GeoJSON и KML — всегда UTF-8 и WGS84.

Импорт в ГИС «Панорама»: рекомендуется MIF/MID (кодировка CP1251) или SHP.
Подробнее: docs/import-panorama.md
"""


def run(wd: WorkDir, formats: Any = None, encoding: Any = "UTF-8", **opts: Any) -> None:
    from .writers import make_zip

    if not wd.result_gpkg.exists():
        raise FileNotFoundError(f"{wd.result_gpkg} не найден — сначала выполните этап classify")
    enc = str(encoding or "UTF-8")
    out = export_result(wd.result_gpkg, wd.export_dir, formats=_parse_formats(formats), encoding=enc)
    lines = "\n".join(
        f"  {fmt}/  — {FORMATS[fmt][2] or FORMATS[fmt][0]} ({len(files)} файл.)" for fmt, files in out.items()
    )
    (wd.export_dir / "README.txt").write_text(_README.format(lines=lines, encoding=enc), encoding="utf-8")
    make_zip(wd.export_dir, wd.export_dir.parent / "all.zip.tmp")
    final = wd.export_dir / "all.zip"
    (wd.export_dir.parent / "all.zip.tmp").replace(final)
