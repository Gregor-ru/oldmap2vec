# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""Контракты между этапами конвейера.

Это ЕДИНСТВЕННОЕ место, где описаны форматы обмена между этапами.
Менять его можно только через оркестратора (см. CLAUDE.md): от этих моделей
зависят все модули.

Каждый этап читает и пишет файлы в рабочем каталоге листа (см. workdir.py).
JSON-файлы — сериализованные модели из этого модуля.

Системы координат:
- «пиксели скана» (px): x вправо, y вниз, начало — левый верхний угол
  нормализованного изображения ``00_ingest/image.tif``;
- «карта»: CRS привязанного растра ``03_georef/georef.tif`` (обычно СК-42 / ГК).
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

CONTRACT_VERSION = "0.3"
PREVIEW_MAX = 4096  # px, длинная сторона превью для GUI

BBox = Tuple[int, int, int, int]  # x0, y0, x1, y1 в пикселях скана
Polygon = List[Tuple[float, float]]  # кольцо вершин в пикселях скана


class MapType(str, Enum):
    topo = "topo"  # топографическая карта
    landuse = "landuse"  # план землепользования / внутрихозяйственного землеустройства
    soil = "soil"  # почвенная карта
    unknown = "unknown"


class GeometryKind(str, Enum):
    area = "area"
    line = "line"
    point = "point"


class ClassSource(str, Enum):
    legend = "legend"  # класс взят из легенды листа
    kb = "kb"  # класс взят из базы знаний (редакции условных знаков)
    auto = "auto"  # цветовой кластер без легенды (source_class="unclassified")
    manual = "manual"  # назначен человеком


class ReviewStatus(str, Enum):
    auto = "auto"
    needs_review = "needs_review"
    verified = "verified"


class _Model(BaseModel):
    contract_version: str = CONTRACT_VERSION


# --- 00 ingest -------------------------------------------------------------


class SheetInfo(_Model):
    """``sheet.json`` — создаётся этапом ingest."""

    sheet_id: str
    scan_file: str  # исходный путь к скану
    image: str = "00_ingest/image.tif"  # нормализованное изображение (RGB, 8 бит)
    width: int
    height: int
    dpi: Optional[float] = None
    preview: str = "00_ingest/preview.jpg"  # уменьшенная копия для GUI (длинная сторона ≤ PREVIEW_MAX)
    preview_scale: float = 1.0  # px_preview = px_скана * preview_scale


# --- 01 layout -------------------------------------------------------------


class Layout(_Model):
    """``01_layout/layout.json`` — разметка листа."""

    map_body: Polygon  # поле карты внутри рамки
    frame_corners: Optional[List[Tuple[float, float]]] = None  # 4 угла рамки: ЛВ, ПВ, ПН, ЛН
    legend_boxes: List[BBox] = Field(default_factory=list)  # КАЖДЫЙ значок легенды (плашка) отдельно
    margin_text_boxes: List[BBox] = Field(default_factory=list)


# --- 02 meta ---------------------------------------------------------------


class SheetMeta(_Model):
    """``02_meta/meta.json`` — метаданные из зарамочного оформления (OCR) и/или вручную."""

    map_type: MapType = MapType.unknown
    nomenclature: Optional[str] = None  # например "N-37-56-А-б"
    scale: Optional[int] = None  # знаменатель масштаба, например 25000
    year_survey: Optional[int] = None
    year_edition: Optional[int] = None
    publisher: Optional[str] = None  # ГУГК, ВТУ ГШ, ...
    title: Optional[str] = None  # название листа / колхоза
    # номенклатуры соседних листов, подписанные на рамке: {"N": ..., "S": ..., "E": ..., "W": ...}
    adjacent: Dict[str, str] = Field(default_factory=dict)
    bounds_deg: Optional[Tuple[float, float, float, float]] = None  # (запад, юг, восток, север) из подписей углов рамки
    raw_text: List[str] = Field(default_factory=list)  # сырые строки OCR
    manual_overrides: List[str] = Field(default_factory=list)  # какие поля заданы руками


# --- 03 georef -------------------------------------------------------------


class GCP(BaseModel):
    px: float
    py: float
    x: float  # в CRS georef
    y: float
    source: str = "manual"  # manual | nomenclature | grid | suggested
    residual_m: Optional[float] = None


class GeorefResult(_Model):
    """``03_georef/georef.json``; растр — ``03_georef/georef.tif``."""

    crs: Optional[str] = None  # например "EPSG:28413"; None — привязки нет, дальше работаем в пикселях скана
    method: str  # none | existing | affine | poly2 | tps
    source: Optional[str] = None  # откуда привязка: existing | nomenclature | grid | toponyms | manual
    gcps: List[GCP] = Field(default_factory=list)
    rmse_m: Optional[float] = None


# --- 04 legend -------------------------------------------------------------


class LegendItem(BaseModel):
    id: str  # уникальный в пределах листа, например "L01"
    bbox: BBox  # значок легенды в пикселях скана
    label_text: Optional[str] = None  # подпись (OCR)
    sample: Optional[str] = None  # путь к вырезке значка относительно workdir
    geometry: Optional[GeometryKind] = None
    mean_lab: Optional[Tuple[float, float, float]] = None
    kb_symbol_id: Optional[str] = None  # сопоставленный знак KB
    source_class: Optional[str] = None  # id из kb/crosswalk.csv; если подпись не распознана как известный класс — "legend_<id>"
    confidence: float = 0.0


class LegendResult(_Model):
    """``04_legend/legend.json``."""

    kb_edition: Optional[str] = None  # выбранная редакция KB
    items: List[LegendItem] = Field(default_factory=list)


# --- 05 segment ------------------------------------------------------------


class SegmentClass(BaseModel):
    """Без легенды области группируются по цвету: source_class="unclassified", kb_symbol_id="cluster_<N>"."""

    value: int  # значение пикселя в classes.tif (0 = фон / не классифицировано)
    name_ru: Optional[str] = None  # подпись легенды или имя класса
    mean_lab: Optional[Tuple[float, float, float]] = None
    geometry: GeometryKind
    legend_item_id: Optional[str] = None
    kb_symbol_id: Optional[str] = None
    source_class: Optional[str] = None
    class_source: ClassSource = ClassSource.kb
    confidence: float = 0.0


class SegmentsIndex(_Model):
    """``05_segment/segments.json``; растр меток — ``05_segment/classes.tif``
    (uint16, ВСЕГДА в пикселях image.tif, без CRS). В координаты карты геометрию
    переводит этап vectorize по GCP из georef.json (georef.transform.fit_transform)."""

    classes: List[SegmentClass] = Field(default_factory=list)


# --- 06..08 ----------------------------------------------------------------

# 06_vector/raw.gpkg  — слои RESULT_LAYERS, заполнены геометрия + source_class/confidence
# 07_result/result.gpkg — слои RESULT_LAYERS со всеми полями RESULT_FIELDS
# 08_export/<format>/... — конвертации result.gpkg
# report.html — QA-отчёт

RESULT_LAYERS: Dict[str, str] = {
    "areas": "Polygon",
    "lines": "LineString",
    "points": "Point",
    "labels": "Point",  # подписи карты: поле `text`
    "sheet": "Polygon",  # рамка листа + метаданные (одна запись)
}

# Поле -> тип OGR. Порядок важен (так поля будут в GPKG/SHP).
# Для Shapefile имена ≤10 символов — поэтому они короткие.
RESULT_FIELDS: Dict[str, str] = {
    "src_class": "String",  # source_class: id из kb/crosswalk.csv
    "name_ru": "String",
    "symbol_id": "String",  # kb_symbol_id или legend_item_id
    "kb_edition": "String",
    "cls_source": "String",  # ClassSource
    "confidence": "Real",
    "osm_tags": "String",  # "k=v;k=v"
    "corine": "String",
    "rr_ugodye": "String",  # вид угодья (Росреестр/землеустройство)
    "rr_vri": "String",  # код ВРИ по приказу П/0412
    "rsc_code": "String",  # код классификатора Панорамы (если известен)
    "review": "String",  # ReviewStatus
    "sheet_id": "String",
    "text": "String",  # только для labels
}
