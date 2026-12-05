# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""Этап «georef» (ответственный: chat-2).

Привязка листа.

Вход:  image.tif, layout.json (frame_corners), meta.json (nomenclature, scale)
       и/или 03_georef/gcps.points (GCP из QGIS Georeferencer)
Выход: 03_georef/georef.json (contracts.GeorefResult), 03_georef/georef.tif

Порядок попыток: исходный скан уже GeoTIFF → ручные GCP (gcps.points) →
номенклатура + рамка (СК-42 / Гаусс-Крюгер, EPSG:284xx) → привязки нет (method="none").
georef.json пишется всегда, чтобы конвейер мог продолжаться в пикселях скана.
Подмодуль nomenclature.py работает без GDAL (чистая математика).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, List, Optional

from ..contracts import GCP, GeorefResult, Layout, SheetInfo, SheetMeta
from ..workdir import WorkDir

log = logging.getLogger(__name__)

_AUTO_ORDER = ("poly2", "affine")


def _fit(gcps: List[GCP], method: str):
    """Подбирает преобразование; при нехватке точек откатывается на более простое."""
    import numpy as np

    from .transform import fit_transform

    src = np.array([[g.px, g.py] for g in gcps])
    dst = np.array([[g.x, g.y] for g in gcps])
    candidates = list(_AUTO_ORDER) if method == "auto" else [method, "affine"]
    for m in candidates:
        try:
            return fit_transform(src, dst, m)
        except ValueError as e:
            log.warning("метод %s не подходит: %s", m, e)
    raise ValueError("недостаточно опорных точек для привязки")


def _result(gcps: List[GCP], crs: str, source: str, method: str) -> GeorefResult:
    t = _fit(gcps, method)
    projected = True
    try:
        from pyproj import CRS

        projected = bool(CRS.from_user_input(crs).is_projected)
    except Exception:
        pass
    for g, r in zip(gcps, t.residuals):
        g.residual_m = float(r) if projected else None
    return GeorefResult(
        crs=crs, method=t.method, source=source, gcps=gcps, rmse_m=float(t.rmse) if projected else None
    )


def _try_read(wd: WorkDir, path: Path, cls):
    if not path.exists():
        return None
    try:
        return wd.read_model(path, cls)
    except Exception as e:
        log.warning("не удалось прочитать %s: %s", path, e)
        return None


def _existing(wd: WorkDir, sheet: SheetInfo) -> Optional[GeorefResult]:
    from .sources import existing_gcps

    scan = Path(sheet.scan_file)
    if not scan.is_absolute() and not scan.exists():
        scan = wd.root / scan
    if not scan.exists():
        return None
    found = existing_gcps(scan, sheet.width, sheet.height)
    if found is None:
        return None
    crs, gcps = found
    res = GeorefResult(crs=crs, method="existing", source="existing", gcps=gcps, rmse_m=0.0)
    return res


def _manual(wd: WorkDir, crs: Optional[str], method: str) -> Optional[GeorefResult]:
    from .sources import read_qgis_points

    if not wd.gcps_points.exists():
        return None
    try:
        file_crs, gcps = read_qgis_points(wd.gcps_points, crs)
    except Exception as e:
        log.warning("не удалось прочитать %s: %s", wd.gcps_points, e)
        return None
    if not gcps:
        return None
    if not file_crs:
        log.warning("в %s не указана система координат (#CRS:) — ручные GCP не использованы", wd.gcps_points)
        return None
    try:
        return _result(gcps, file_crs, "manual", method)
    except ValueError as e:
        log.warning("ручные GCP: %s", e)
        return None


def _from_nomenclature(wd: WorkDir, crs: Optional[str], method: str) -> Optional[GeorefResult]:
    from .sources import nomenclature_gcps, sheet_bounds

    meta = _try_read(wd, wd.meta_json, SheetMeta)
    layout = _try_read(wd, wd.layout_json, Layout)
    if meta is None or layout is None or not layout.frame_corners or len(layout.frame_corners) != 4:
        return None
    bounds = sheet_bounds(meta.nomenclature, meta.bounds_deg)
    if bounds is None:
        return None
    try:
        crs_s, gcps = nomenclature_gcps(bounds, layout.frame_corners, crs)
        return _result(gcps, crs_s, "nomenclature", method)
    except Exception as e:  # например, зона вне EPSG-диапазона СК-42
        log.warning("привязка по номенклатуре не удалась: %s", e)
        return None


def _write_tif(wd: WorkDir, res: GeorefResult) -> None:
    """georef.tif = image.tif + привязка (геотрансформ для affine/existing, иначе GCP)."""
    import numpy as np
    import rasterio
    from rasterio.control import GroundControlPoint
    from rasterio.transform import Affine

    from .transform import fit_transform

    if not wd.image.exists():
        log.warning("нет %s — georef.tif не создан", wd.image)
        return
    wd.georef_tif.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(wd.image) as src:
        profile = src.profile.copy()
        profile.update(driver="GTiff", compress="lzw")
        profile.pop("crs", None)
        profile.pop("transform", None)
        if res.method in ("affine", "existing"):
            t = fit_transform(
                np.array([[g.px, g.py] for g in res.gcps]), np.array([[g.x, g.y] for g in res.gcps]), "affine"
            )
            o = t.apply([[0, 0], [1, 0], [0, 1]])
            a, b, c = o[1][0] - o[0][0], o[2][0] - o[0][0], o[0][0]
            d, e, f = o[1][1] - o[0][1], o[2][1] - o[0][1], o[0][1]
            profile.update(crs=res.crs, transform=Affine(a, b, c, d, e, f))
        else:
            profile.update(tiled=False)
        with rasterio.open(wd.georef_tif, "w", **profile) as dst:
            if res.method not in ("affine", "existing"):
                dst.gcps = ([GroundControlPoint(row=g.py, col=g.px, x=g.x, y=g.y) for g in res.gcps], res.crs)
            for _, window in src.block_windows(1):
                dst.write(src.read(window=window), window=window)


def run(wd: WorkDir, method: Any = "auto", crs: Any = None, **opts: Any) -> None:
    method = (method or "auto").lower()
    crs = crs or None
    result: Optional[GeorefResult] = None
    if method != "none":
        sheet = _try_read(wd, wd.sheet_json, SheetInfo)
        if sheet is not None:
            result = _existing(wd, sheet)
        if result is None:
            result = _manual(wd, crs, method)
        if result is None:
            result = _from_nomenclature(wd, crs, method)
    if result is None:
        log.warning("привязать лист не удалось — дальше работаем в пикселях скана")
        result = GeorefResult(crs=None, method="none", source=None, gcps=[], rmse_m=None)
    wd.write_model(wd.georef_json, result)
    if wd.georef_tif.exists():
        wd.georef_tif.unlink()  # не оставляем устаревший результат прошлого запуска
    if result.method != "none":
        try:
            _write_tif(wd, result)
        except Exception as e:
            log.warning("не удалось записать %s: %s", wd.georef_tif, e)
