# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""Растр меток → полигоны: чистка мелочи, топологичное упрощение."""

from __future__ import annotations

from typing import Any, List


def _drop_small(geom: Any, min_area: float) -> Any:
    """Убирает дыры меньше min_area; возвращает Polygon или None, если сам полигон мал."""
    from shapely.geometry import Polygon

    if geom.area < min_area:
        return None
    if min_area <= 0 or not len(geom.interiors):
        return geom
    holes = [r for r in geom.interiors if Polygon(r).area >= min_area]
    return Polygon(geom.exterior, holes)


def _simplify_topological(polys: List[Any], vals: List[int], tol: float) -> Any:
    """Упрощение общих границ один раз для обоих соседей (без щелей и наложений).

    Границы всех полигонов нодируются в дуги, дуги упрощаются, из них заново собираются грани;
    значение грани берётся по исходному полигону, содержащему её внутреннюю точку.
    """
    import shapely
    from shapely.geometry import MultiLineString
    from shapely.ops import polygonize, unary_union

    if hasattr(shapely, "coverage_simplify"):
        try:
            simp = shapely.coverage_simplify(polys, tol)
            return list(simp), list(vals)
        except Exception:
            pass
    rings = []
    for p in polys:
        rings.append(p.exterior)
        rings.extend(p.interiors)
    noded = unary_union(MultiLineString([list(r.coords) for r in rings]))
    merged = shapely.line_merge(noded)
    arcs = list(merged.geoms) if hasattr(merged, "geoms") else [merged]
    arcs = [shapely.simplify(a, tol, preserve_topology=True) for a in arcs]
    faces = list(polygonize(arcs))
    if not faces:
        return None
    pts = shapely.point_on_surface(faces)
    tree = shapely.STRtree(polys)
    pi, ti = tree.query(pts, predicate="within")
    out_geom, out_val = [], []
    seen = set()
    for a, b in zip(pi, ti):
        if int(a) in seen:
            continue
        seen.add(int(a))
        out_geom.append(faces[int(a)])
        out_val.append(vals[int(b)])
    return out_geom, out_val


def polygonize(labels: Any, transform: Any, min_area: float = 0, simplify: float = 0) -> Any:
    """uint16 метки → GeoDataFrame [value, geometry] (value 0 пропускается).

    Полигоны и дыры площадью < min_area (в единицах transform²) удаляются; ``simplify``
    (в единицах transform) упрощает границы так, чтобы соседние области не расходились.
    Геометрии валидные, только Polygon (мультичасти разнесены по строкам).
    """
    import geopandas as gpd
    import numpy as np
    import shapely
    from rasterio.features import shapes
    from shapely.geometry import shape

    labels = np.ascontiguousarray(labels, dtype=np.uint16)
    polys: List[Any] = []
    vals: List[int] = []
    for g, v in shapes(labels, mask=labels > 0, transform=transform, connectivity=4):
        p = _drop_small(shape(g), min_area)
        if p is not None and not p.is_empty:
            polys.append(p)
            vals.append(int(v))
    if polys and simplify and simplify > 0:
        res = None
        try:
            res = _simplify_topological(polys, vals, float(simplify))
        except Exception:
            res = None
        if res is None:
            polys = [shapely.simplify(p, simplify, preserve_topology=True) for p in polys]
        else:
            polys, vals = res
    out_g: List[Any] = []
    out_v: List[int] = []
    for p, v in zip(polys, vals):
        if not p.is_valid:
            p = shapely.make_valid(p)
        parts = [q for q in getattr(p, "geoms", [p]) if q.geom_type == "Polygon"]
        for q in parts:
            if not q.is_empty and q.area >= max(min_area, 0) and q.area > 0:
                out_g.append(q)
                out_v.append(v)
    return gpd.GeoDataFrame({"value": np.array(out_v, dtype=np.int64)}, geometry=out_g)
