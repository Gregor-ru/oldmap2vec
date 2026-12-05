# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# ruff: noqa: UP031
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""Сборка самодостаточного report.html (все картинки — base64)."""

from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..workdir import WorkDir

NO_DATA = '<p class="nodata">нет данных</p>'
PALETTE = [
    (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48),
    (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212),
    (0, 128, 128), (170, 110, 40), (128, 0, 0), (0, 0, 128),
]
CSS = """
body{font-family:system-ui,sans-serif;margin:24px;color:#222;max-width:1100px}
h1{margin-bottom:4px}h2{margin-top:32px;border-bottom:1px solid #ccc;padding-bottom:4px}
table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #ccc;padding:4px 8px;text-align:left}
th{background:#f0f0f0}.nodata{color:#888;font-style:italic}.sw{display:inline-block;width:14px;height:14px;
border:1px solid #666;vertical-align:middle}img{max-width:100%}.warn{color:#b00}
"""


def _e(x: Any) -> str:
    return html.escape("" if x is None else str(x))


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return None


def _b64(data: bytes, mime: str) -> str:
    return "data:%s;base64,%s" % (mime, base64.b64encode(data).decode("ascii"))


def _table(headers: List[str], rows: List[List[str]]) -> str:
    if not rows:
        return NO_DATA
    head = "".join("<th>%s</th>" % _e(h) for h in headers)
    body = "".join("<tr>%s</tr>" % "".join("<td>%s</td>" % c for c in r) for r in rows)
    return "<table><tr>%s</tr>%s</table>" % (head, body)


def lab_to_rgb(lab: Tuple[float, float, float]) -> Tuple[int, int, int]:
    """CIE Lab (D65) -> sRGB 0..255. Если Lab в диапазоне OpenCV (0..255), это отдельный случай — не угадываем."""
    L, a, b = lab
    fy = (L + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b / 200.0

    def finv(t: float) -> float:
        return t ** 3 if t ** 3 > 0.008856 else (t - 16.0 / 116.0) / 7.787

    X, Y, Z = 0.95047 * finv(fx), finv(fy), 1.08883 * finv(fz)
    r = 3.2406 * X - 1.5372 * Y - 0.4986 * Z
    g = -0.9689 * X + 1.8758 * Y + 0.0415 * Z
    bl = 0.0557 * X - 0.2040 * Y + 1.0570 * Z

    def gamma(u: float) -> int:
        u = max(0.0, min(1.0, u))
        u = 12.92 * u if u <= 0.0031308 else 1.055 * u ** (1 / 2.4) - 0.055
        return int(round(max(0.0, min(1.0, u)) * 255))

    return gamma(r), gamma(g), gamma(bl)


def class_color(value: int, mean_lab: Optional[Any]) -> Tuple[int, int, int]:
    if mean_lab and len(mean_lab) == 3 and 0 <= mean_lab[0] <= 100:
        try:
            return lab_to_rgb((float(mean_lab[0]), float(mean_lab[1]), float(mean_lab[2])))
        except Exception:
            pass
    return PALETTE[value % len(PALETTE)]


# --- разделы ---------------------------------------------------------------


def _sec_sheet(wd: WorkDir) -> str:
    sheet = _read_json(wd.sheet_json)
    meta = _read_json(wd.meta_json)
    rows: List[List[str]] = []
    if sheet:
        for k, label in (("sheet_id", "Лист"), ("scan_file", "Скан"), ("width", "Ширина, px"),
                         ("height", "Высота, px"), ("dpi", "DPI")):
            if sheet.get(k) is not None:
                rows.append([_e(label), _e(sheet[k])])
    if meta:
        for k, label in (("map_type", "Тип карты"), ("nomenclature", "Номенклатура"), ("scale", "Масштаб 1:"),
                         ("year_survey", "Год съёмки"), ("year_edition", "Год издания"),
                         ("publisher", "Издатель"), ("title", "Название")):
            if meta.get(k) not in (None, ""):
                rows.append([_e(label), _e(meta[k])])
    return "<h2>Лист и метаданные</h2>" + _table(["Параметр", "Значение"], rows)


def _sec_georef(wd: WorkDir) -> str:
    g = _read_json(wd.georef_json)
    if not g:
        return "<h2>Привязка</h2>" + NO_DATA
    rmse = g.get("rmse_m")
    rows = [
        ["CRS", _e(g.get("crs") or "нет (работа в пикселях скана)")],
        ["Метод", _e(g.get("method"))],
        ["Источник", _e(g.get("source"))],
        ["RMSE, м", _e("%.2f" % rmse) if rmse is not None else "нет данных"],
        ["Число GCP", _e(len(g.get("gcps") or []))],
    ]
    return "<h2>Привязка</h2>" + _table(["Параметр", "Значение"], rows)


def _sec_legend(wd: WorkDir) -> str:
    leg = _read_json(wd.legend_json)
    if not leg or not leg.get("items"):
        return "<h2>Легенда</h2>" + NO_DATA
    rows = []
    for it in leg["items"]:
        img = ""
        if it.get("sample"):
            p = wd.root / it["sample"]
            try:
                img = '<img src="%s" alt="%s" style="max-height:48px">' % (
                    _b64(p.read_bytes(), "image/png" if p.suffix.lower() == ".png" else "image/jpeg"), _e(it.get("id")))
            except Exception:
                img = ""
        rows.append([_e(it.get("id")), img, _e(it.get("label_text")), _e(it.get("source_class")),
                     _e("%.2f" % float(it.get("confidence") or 0))])
    kb = leg.get("kb_edition")
    head = "<p>Редакция KB: %s</p>" % _e(kb) if kb else ""
    return "<h2>Легенда</h2>" + head + _table(["ID", "Плашка", "Подпись", "Класс", "Уверенность"], rows)


def class_stats(result_gpkg: Path) -> Optional[List[Dict[str, Any]]]:
    try:
        import geopandas as gpd
        import pyogrio

        if not result_gpkg.exists():
            return None
        agg: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for name, _g in pyogrio.list_layers(result_gpkg):
            name = str(name)
            if name == "sheet":
                continue
            gdf = gpd.read_file(result_gpkg, layer=name)
            for i, row in gdf.iterrows():
                key = (str(row.get("src_class") or ""), str(row.get("name_ru") or ""))
                d = agg.setdefault(key, {"src_class": key[0], "name_ru": key[1], "count": 0, "area": 0.0, "review": 0})
                d["count"] += 1
                geom = row.geometry
                if geom is not None and not geom.is_empty and geom.geom_type in ("Polygon", "MultiPolygon"):
                    d["area"] += float(geom.area)
                if str(row.get("review") or "") == "needs_review":
                    d["review"] += 1
        return sorted(agg.values(), key=lambda d: -d["area"])
    except Exception:
        return None


def _sec_classes(wd: WorkDir) -> str:
    stats = class_stats(wd.result_gpkg)
    if not stats:
        return "<h2>Классы</h2>" + NO_DATA
    total = sum(d["area"] for d in stats) or 0.0
    unit = "м²"
    g = _read_json(wd.georef_json)
    if not g or not g.get("crs"):
        unit = "px²"
    rows = [[_e(d["name_ru"]), _e(d["src_class"]), _e(d["count"]), _e("%.1f" % d["area"]),
             _e("%.1f%%" % (100 * d["area"] / total) if total else "—"), _e(d["review"])] for d in stats]
    return "<h2>Классы</h2>" + _table(
        ["Название", "Класс", "Объектов", "Площадь, " + unit, "Доля", "needs_review"], rows)


def preview_png(wd: WorkDir) -> Optional[str]:
    """Превью с полупрозрачной раскраской классов -> data URI."""
    try:
        import numpy as np
        from PIL import Image

        if not wd.preview.exists():
            return None
        base = Image.open(wd.preview).convert("RGB")
        arr = np.asarray(base).astype(np.float32)
        if wd.classes_tif.exists():
            import rasterio

            with rasterio.open(wd.classes_tif) as ds:
                cls = ds.read(1)
            cimg = Image.fromarray(cls.astype(np.int32), mode="I").resize(base.size, Image.NEAREST)
            cls = np.asarray(cimg)
            seg = _read_json(wd.segments_json) or {}
            labs = {int(c["value"]): c.get("mean_lab") for c in seg.get("classes", []) if "value" in c}
            colors = np.zeros((int(cls.max()) + 1, 3), np.float32)
            for v in range(1, int(cls.max()) + 1):
                colors[v] = class_color(v, labs.get(v))
            mask = (cls > 0)[..., None]
            arr = np.where(mask, arr * 0.55 + colors[cls] * 0.45, arr)
        out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=85)
        return _b64(buf.getvalue(), "image/jpeg")
    except Exception:
        return None


def _sec_preview(wd: WorkDir) -> str:
    uri = preview_png(wd)
    if not uri:
        return "<h2>Превью</h2>" + NO_DATA
    return '<h2>Превью с раскраской классов</h2><img src="%s" alt="preview">' % uri


def _sec_files(wd: WorkDir) -> str:
    if not wd.export_dir.exists():
        return "<h2>Экспортированные файлы</h2>" + NO_DATA
    files = sorted(p for p in wd.export_dir.rglob("*") if p.is_file())
    if not files:
        return "<h2>Экспортированные файлы</h2>" + NO_DATA
    rows = [[_e(str(p.relative_to(wd.export_dir))), _e("%.1f КБ" % (p.stat().st_size / 1024))] for p in files]
    return "<h2>Экспортированные файлы</h2>" + _table(["Файл", "Размер"], rows)


def build_report(wd: WorkDir) -> str:
    title = wd.root.name
    sheet = _read_json(wd.sheet_json)
    if sheet and sheet.get("sheet_id"):
        title = str(sheet["sheet_id"])
    parts = []
    for sec in (_sec_sheet, _sec_georef, _sec_legend, _sec_classes, _sec_preview, _sec_files):
        try:
            parts.append(sec(wd))
        except Exception as exc:  # раздел не должен ронять отчёт
            parts.append('<p class="warn">Ошибка раздела: %s</p>' % _e(exc))
    return ('<!DOCTYPE html>\n<html lang="ru"><head><meta charset="utf-8"><title>QA: %s</title>'
            "<style>%s</style></head><body><h1>QA-отчёт: %s</h1>%s</body></html>\n") % (
        _e(title), CSS, _e(title), "\n".join(parts))
