# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""Этап «vectorize» (ответственный: chat-4).

Растр классов → векторная геометрия.

Вход:  05_segment/classes.tif, segments.json, (01_layout/layout.json, 03_georef/georef.json)
Выход: 06_vector/raw.gpkg: слой areas (src_class, symbol_id, cls_source, confidence, name_ru)
       и слой sheet (поле карты). Координаты — в CRS georef, если привязка есть, иначе пиксели.

Полигонизация идёт в пикселях скана, затем геометрия переводится в CRS по GCP
(georef.transform.fit_transform) — так же, как это делает georef для georef.tif.
"""

from __future__ import annotations

from typing import Any, Optional

from ..workdir import WorkDir
from .polygons import polygonize

__all__ = ["polygonize", "run"]

DEFAULT_MIN_AREA_SHARE = 1e-4  # доля площади поля карты
DEFAULT_SIMPLIFY_PX = 1.0


def _georef_transform(wd: WorkDir):
    """(crs, callable apply или None, метод)."""
    from .. import contracts as c

    if not wd.georef_json.exists():
        return None, None
    g = wd.read_model(wd.georef_json, c.GeorefResult)
    if g.crs is None or len(g.gcps) < 3:
        return None, None
    from ..georef.transform import fit_transform

    method = g.method if g.method in ("affine", "poly2", "tps") else "affine"
    t = fit_transform([(p.px, p.py) for p in g.gcps], [(p.x, p.y) for p in g.gcps], method)
    return g.crs, t.apply


def run(wd: WorkDir, min_area_m2: Optional[float] = None, simplify_m: Optional[float] = None, **opts: Any) -> None:
    import geopandas as gpd
    import numpy as np
    import rasterio
    import shapely
    from affine import Affine
    from shapely.geometry import Polygon

    from .. import contracts as c
    from ..segment import _body_mask

    with rasterio.open(wd.classes_tif) as src:
        labels = src.read(1)
    h, w = labels.shape
    idx = wd.read_model(wd.segments_json, c.SegmentsIndex)
    by_value = {k.value: k for k in idx.classes}
    crs, apply = _georef_transform(wd)

    body_px = float(_body_mask(wd, h, w).sum()) or float(h * w)
    # масштаб «м² на px²» в центре листа — для пересчёта порогов из метров в пиксели
    area_ratio = 1.0
    if apply is not None:
        sq = np.array([[w / 2, h / 2], [w / 2 + 1, h / 2], [w / 2 + 1, h / 2 + 1], [w / 2, h / 2 + 1]], float)
        area_ratio = float(Polygon(apply(sq)).area) or 1.0
    min_area = body_px * DEFAULT_MIN_AREA_SHARE
    if min_area_m2 is not None and apply is not None:
        min_area = float(min_area_m2) / area_ratio
    simplify = DEFAULT_SIMPLIFY_PX
    if simplify_m is not None and apply is not None:
        simplify = float(simplify_m) / (area_ratio ** 0.5)

    gdf = polygonize(labels, Affine.identity(), min_area=min_area, simplify=simplify)
    gdf = gdf[gdf["value"].isin(list(by_value))].reset_index(drop=True)

    def attr(field: str, default: Any = None):
        out = []
        for v in gdf["value"]:
            k = by_value[int(v)]
            out.append(field(k) if callable(field) else default)
        return out

    areas = gpd.GeoDataFrame(
        {
            "src_class": attr(lambda k: k.source_class),
            "name_ru": attr(lambda k: k.name_ru),
            "symbol_id": attr(lambda k: k.legend_item_id or k.kb_symbol_id),
            "cls_source": attr(lambda k: k.class_source.value),
            "confidence": attr(lambda k: float(k.confidence)),
        },
        geometry=list(gdf.geometry),
    )

    sheet_geom = None
    if wd.layout_json.exists():
        lay = wd.read_model(wd.layout_json, c.Layout)
        if len(lay.map_body) >= 3:
            sheet_geom = Polygon(lay.map_body)
    if sheet_geom is None:
        sheet_geom = Polygon([(0, 0), (w, 0), (w, h), (0, h)])
    sheet = gpd.GeoDataFrame(
        {"sheet_id": [wd.sheet().sheet_id if wd.sheet_json.exists() else wd.root.name]}, geometry=[sheet_geom]
    )

    if apply is not None:
        areas["geometry"] = [shapely.transform(g, apply) for g in areas.geometry]
        sheet["geometry"] = [shapely.transform(g, apply) for g in sheet.geometry]
        areas = areas.set_crs(crs)
        sheet = sheet.set_crs(crs)

    wd.raw_gpkg.parent.mkdir(parents=True, exist_ok=True)
    if wd.raw_gpkg.exists():
        wd.raw_gpkg.unlink()
    areas.to_file(wd.raw_gpkg, layer="areas", driver="GPKG")
    sheet.to_file(wd.raw_gpkg, layer="sheet", driver="GPKG")
