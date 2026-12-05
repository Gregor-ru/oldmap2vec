# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""Этап «classify» (ответственный: chat-5).

Итоговая классификация и целевые коды.

Вход:  raw.gpkg, legend.json, meta.json, kb/crosswalk.csv
Выход: 07_result/result.gpkg (все поля contracts.RESULT_FIELDS)
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional

from ..workdir import WorkDir

_GEOM_TYPES = {"Polygon": "Polygon", "LineString": "LineString", "Point": "Point"}


def _str(v: Any) -> str:
    if v is None:
        return ""
    try:
        if v != v:  # NaN
            return ""
    except Exception:
        pass
    return str(v)


def run(wd: WorkDir, kb_root: Any = None, review_threshold: Any = 0.6, **opts: Any) -> None:
    import geopandas as gpd
    import pandas as pd
    import pyogrio

    from .. import contracts as c
    from .. import kb

    threshold = float(review_threshold)
    crosswalk = kb.load_crosswalk(kb_root)

    legend = c.LegendResult(items=[])
    if wd.legend_json.exists():
        legend = wd.read_model(wd.legend_json, c.LegendResult)
    by_id = {it.id: it for it in legend.items}
    kb_edition = legend.kb_edition or ""
    sheet_id = ""
    if wd.sheet_json.exists():
        sheet_id = wd.sheet().sheet_id

    available = {n for n, _ in pyogrio.list_layers(wd.raw_gpkg)} if wd.raw_gpkg.exists() else set()
    raw: Dict[str, Any] = {n: gpd.read_file(wd.raw_gpkg, layer=n) for n in c.RESULT_LAYERS if n in available}
    crs = next((g.crs for g in raw.values() if g.crs is not None), None)

    def name_for(sc: str, sym: str) -> str:
        if sc == "unclassified":
            m = re.search(r"(\d+)$", sym)
            return f"Не классифицировано (кластер {m.group(1)})" if m else "Не классифицировано"
        if sc in crosswalk:
            return crosswalk[sc]["name_ru"]
        it: Optional[Any] = by_id.get(sym)
        if it is None and sc.startswith("legend_"):
            it = by_id.get(sc[len("legend_"):])
        if it is not None and it.label_text:
            return it.label_text
        return sc

    out_path = wd.result_gpkg
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    for layer, gtype in c.RESULT_LAYERS.items():
        src = raw.get(layer)
        rows = []
        geoms = []
        if src is not None:
            for _, r in src.iterrows():
                geoms.append(r.geometry)
                if layer == "sheet":
                    rows.append({"sheet_id": sheet_id})
                    continue
                sc = _str(r.get("src_class")) or "unclassified"
                sym = _str(r.get("symbol_id"))
                conf = r.get("confidence")
                conf = float(conf) if conf is not None and conf == conf else 0.0
                cw = crosswalk.get(sc, {})
                review = c.ReviewStatus.needs_review if (conf < threshold or sc == "unclassified") else c.ReviewStatus.auto
                rows.append(
                    {
                        "src_class": sc,
                        "name_ru": name_for(sc, sym),
                        "symbol_id": sym,
                        "kb_edition": kb_edition,
                        "cls_source": _str(r.get("cls_source")),
                        "confidence": conf,
                        "osm_tags": cw.get("osm_tags", ""),
                        "corine": cw.get("corine", ""),
                        "rr_ugodye": cw.get("rr_ugodye", ""),
                        "rr_vri": cw.get("rr_vri", ""),
                        "rsc_code": cw.get("rsc_code", ""),
                        "review": review.value,
                        "sheet_id": sheet_id,
                        "text": _str(r.get("text")),
                    }
                )
        df = pd.DataFrame(rows, columns=list(c.RESULT_FIELDS))
        for f, t in c.RESULT_FIELDS.items():
            if t == "Real":
                df[f] = df[f].astype(float)
            else:
                df[f] = df[f].astype(object).where(df[f].notna(), "")
                if len(df) == 0:
                    df[f] = df[f].astype(object)
        gdf = gpd.GeoDataFrame(df, geometry=gpd.GeoSeries(geoms, crs=crs), crs=crs)
        gdf.to_file(out_path, layer=layer, driver="GPKG", geometry_type=_GEOM_TYPES[gtype])
