# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""Источники опорных точек: готовый GeoTIFF, номенклатура + рамка, QGIS .points."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from ..contracts import GCP

log = logging.getLogger(__name__)

GRID_N = 5  # сетка GRID_N×GRID_N синтетических точек по рамке листа


def existing_gcps(scan: Path, width: int, height: int) -> Optional[Tuple[str, List[GCP]]]:
    """Если скан уже GeoTIFF с CRS и трансформом — 4 GCP по углам изображения."""
    import rasterio
    from affine import Affine

    try:
        with rasterio.open(scan) as ds:
            if ds.crs is None or ds.transform == Affine.identity() or ds.transform.is_degenerate:
                return None
            tr, crs = ds.transform, ds.crs
            sw, sh = ds.width, ds.height
    except Exception as e:  # не растр / не читается — просто «нет привязки»
        log.debug("скан %s не открывается как георастр: %s", scan, e)
        return None
    auth = crs.to_authority()
    crs_s = f"{auth[0]}:{auth[1]}" if auth else crs.to_wkt()
    out = []
    for px, py in ((0, 0), (width, 0), (width, height), (0, height)):
        x, y = tr * (px * sw / width, py * sh / height)
        out.append(GCP(px=float(px), py=float(py), x=float(x), y=float(y), source="existing", residual_m=0.0))
    return crs_s, out


def sheet_bounds(nomenclature: Optional[str], bounds_deg: Optional[Sequence[float]]) -> Optional[Tuple[float, float, float, float]]:
    """Границы листа (запад, юг, восток, север) в градусах СК-42 из номенклатуры или подписей углов."""
    if nomenclature:
        from .nomenclature import parse_nomenclature

        try:
            return parse_nomenclature(nomenclature).bounds
        except ValueError as e:
            log.warning("%s", e)
    if bounds_deg is not None and len(bounds_deg) == 4:
        w, s, e, n = (float(v) for v in bounds_deg)
        if w < e and s < n:
            return (w, s, e, n)
    return None


def nomenclature_gcps(
    bounds: Tuple[float, float, float, float],
    frame_corners: Sequence[Tuple[float, float]],
    crs: Optional[str] = None,
    grid: int = GRID_N,
) -> Tuple[str, List[GCP]]:
    """GCP по рамке листа.

    Углы рамки (ЛВ, ПВ, ПН, ЛН) ↔ (СЗ, СВ, ЮВ, ЮЗ) границ листа. Меридианы в проекции
    сходятся, поэтому рамка — трапеция, и аффинная модель по 4 углам даёт заметную невязку.
    Поэтому дополнительно строится сетка точек: пиксели — билинейная интерполяция углов,
    градусы — линейная интерполяция границ. Углы идут первыми (source="nomenclature"),
    остальные — source="grid".
    """
    from pyproj import Transformer

    from .nomenclature import gk_zone, sk42_epsg

    w, s, e, n = bounds
    if crs is None:
        crs = f"EPSG:{sk42_epsg(gk_zone((w + e) / 2))}"
    tr = Transformer.from_crs("EPSG:4284", crs, always_xy=True)
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = [(float(a), float(b)) for a, b in frame_corners]

    def pix(u: float, v: float) -> Tuple[float, float]:  # u: запад→восток, v: север→юг
        top = (x0 + u * (x1 - x0), y0 + u * (y1 - y0))
        bot = (x3 + u * (x2 - x3), y3 + u * (y2 - y3))
        return top[0] + v * (bot[0] - top[0]), top[1] + v * (bot[1] - top[1])

    corners = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    uv = list(corners)
    steps = [i / (grid - 1) for i in range(grid)]
    for v in steps:
        for u in steps:
            if (u, v) not in corners:
                uv.append((u, v))
    gcps = []
    for k, (u, v) in enumerate(uv):
        px, py = pix(u, v)
        x, y = tr.transform(w + u * (e - w), n - v * (n - s))
        gcps.append(GCP(px=px, py=py, x=float(x), y=float(y), source="nomenclature" if k < 4 else "grid"))
    return crs, gcps


def read_qgis_points(path: Path, crs: Optional[str] = None) -> Tuple[Optional[str], List[GCP]]:
    """Читает .points QGIS Georeferencer: ``mapX,mapY,sourceX,sourceY,enable,...``.

    sourceY в QGIS — отрицательный номер строки пикселя: для всех sourceY ≤ 0 берём -sourceY.
    """
    file_crs: Optional[str] = None
    rows: List[Tuple[float, float, float, float]] = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            if line.upper().startswith("#CRS:"):
                file_crs = line[5:].strip() or None
            continue
        cells = [c.strip() for c in line.split(",")]
        if cells[0].lower() == "mapx" or len(cells) < 4:
            continue
        if len(cells) > 4 and cells[4] in ("0", "false", "False"):
            continue
        try:
            mx, my, sx, sy = (float(c) for c in cells[:4])
        except ValueError:
            continue
        rows.append((mx, my, sx, sy))
    neg = bool(rows) and all(r[3] <= 0 for r in rows)
    gcps = [GCP(px=sx, py=-sy if neg else sy, x=mx, y=my, source="manual") for mx, my, sx, sy in rows]
    return crs or _normalize_crs(file_crs), gcps


def _normalize_crs(text: Optional[str]) -> Optional[str]:
    if not text:
        return None
    try:
        from pyproj import CRS

        c = CRS.from_user_input(text)
        auth = c.to_authority()
        return f"{auth[0]}:{auth[1]}" if auth else c.to_wkt()
    except Exception as e:
        log.warning("не удалось разобрать CRS «%s»: %s", text[:60], e)
        return None
