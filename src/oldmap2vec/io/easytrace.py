# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""Чтение проекта Easy Trace (*.jet + *.VDB) — закрытый формат, разобран по образцам.

Используется, чтобы брать готовую ручную разметку студентов как эталон для оценки
качества и как обучающие данные.

Устройство файла *.jet (версия 8.65.1596, все числа little-endian), по образцу
``зыковский.jet``. Файл — последовательность блоков ``[u16 tag][u32 len][payload]``:

* ``0x1f4`` — заголовок: строка ``"Easy Trace JET x.y.z"`` с абсолютного смещения 6 и
  четыре double на абсолютных смещениях 0x40/0x48 (xmin, ymin), 0x50/0x58 (то же),
  0x60/0x68 (xmax, ymax) — экстент проекта в метрах;
* ``0x1f5`` — таблица слоёв: ``u16`` число слоёв, затем записи по 120 байт:
  ``char[32] имя (cp1251)``, ``u16 id``, ``u8[3] rgb``, ``u8 0``, ``u16 вид`` (4 — полигоны,
  3 — линии, 2 — «граница», 0 — любые), ``u16 число объектов``, ``u16 следующий id``, …
  Для растровых слоёв в хвосте записи лежат ширина и высота растра (u32, u32);
* ``0x1f6``–``0x1fb`` — настройки, подключённая БД (``DB\\<имя>.VDB``), привязка таблиц БД
  к слоям, путь к исходному проекту;
* ``0x258``–``0x25a`` — пути к растрам (``Images\\...``), по одному на блок;
* ``0x25f``… — блоки объектов векторных слоёв. Блоки идут по порядку тех слоёв таблицы,
  у которых число объектов больше нуля.

Блок объектов: поток элементов, затем пул координат.

* элемент типа «линия»: ``00 00 00 00`` + ``i32[4] bbox`` + ``u32 id`` + ``u16 флаги`` +
  ``u32 смещение`` + ``u32 n`` + ``u32 0`` (всего 38 байт). Точки лежат в пуле:
  по ``смещению`` от начала пула — ``u16 8*n`` и ``n`` пар ``i32 (a, b)``;
* элемент типа «точка» (только слой Auto): ``04 00 30 00`` + ``i32[4] bbox`` + ``u32 id`` +
  ``u16 0`` + ``ff ff ff ff`` + ``i32[2] точка`` + ``u32 код`` + ``u16 0`` (44 байта);
* пул начинается сразу после последнего элемента.

Координата в файле: ``x = xmin + a * 1e-4``, ``y = ymin + b * 1e-4`` (метры; ``xmin, ymin`` —
левый нижний угол экстента из заголовка). Полигон — замкнутая линия (первая точка равна
последней) в слое вида 4.

Значения атрибутов в ``*.jet`` не хранятся — они лежат в данных БД (``*.VDB``), а в проекте
рядом есть только описание таблиц (имена и типы полей). Поэтому у слоёв будут колонки из
описания, но заполнены они не будут.
"""

from __future__ import annotations

import struct
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_UNIT = 1e-4  # единица координат в файле, метров
_LAYER_REC = 120
_RASTER_TAGS = (0x258, 0x25F)  # [от, до) — блоки с путями растров
_OBJECT_TAG_MIN = 0x25F
_POINTS_SUFFIX = "_points"


@dataclass
class JetProject:
    version: str  # например "8.65.1596"
    extent: Tuple[float, float, float, float]  # xmin, ymin, xmax, ymax из заголовка
    rasters: List[str] = field(default_factory=list)  # имена подложек (например BW_..._43-2.tif)
    layers: Dict[str, Any] = field(default_factory=dict)  # имя слоя -> GeoDataFrame (геометрия + атрибуты)
    # Размер подложки в пикселях (из записи растрового слоя «Обложка_…tif»), если известен.
    raster_size: Optional[Tuple[int, int]] = None
    # Аффинная привязка подложки (порядок GDAL: x0, dx, 0, y0, 0, dy). Выведена из экстента:
    # экстент заголовка — это охват подложки (проверено наложением), dy < 0.
    raster_geotransform: Optional[Tuple[float, float, float, float, float, float]] = None


@dataclass
class _LayerRec:
    name: str
    id: int
    kind: int
    count: int
    next_id: int
    raster_size: Tuple[int, int]


@dataclass
class _Obj:
    id: int
    pts: List[Tuple[int, int]]
    is_point: bool = False
    code: int = 0


def _blocks(data: bytes) -> List[Tuple[int, int, int]]:
    """Список блоков (tag, начало payload, длина)."""
    out = []
    p = 0
    while p + 6 <= len(data):
        tag, ln = struct.unpack_from("<HI", data, p)
        if p + 6 + ln > len(data):
            raise ValueError("файл .jet повреждён или не в поддерживаемом формате (блок за концом файла)")
        out.append((tag, p + 6, ln))
        p += 6 + ln
    return out


def _cstr(raw: bytes) -> str:
    return raw.split(b"\0", 1)[0].decode("cp1251", errors="replace")


def _parse_layers(data: bytes, start: int, length: int) -> List[_LayerRec]:
    (n,) = struct.unpack_from("<H", data, start)
    base = start + 2
    recs = []
    for i in range(n):
        p = base + i * _LAYER_REC
        if p + _LAYER_REC > start + length:
            break
        r = data[p : p + _LAYER_REC]
        lid, kind_pos = struct.unpack_from("<H", r, 32)[0], 38
        kind, count, next_id = struct.unpack_from("<HHH", r, kind_pos)
        w, h = struct.unpack_from("<II", r, 48)
        recs.append(_LayerRec(_cstr(r[:32]), lid, kind, count, next_id, (w, h)))
    return recs


def _parse_block(b: bytes) -> List[_Obj]:
    """Разбирает блок объектов одного слоя."""
    items: List[Tuple[str, int]] = []
    p = 0
    while p + 4 <= len(b):
        pre = b[p : p + 4]
        if pre == b"\0\0\0\0" and p + 38 <= len(b):
            items.append(("line", p))
            p += 38
        elif pre == b"\x04\x00\x30\x00" and p + 44 <= len(b):
            items.append(("point", p))
            p += 44
        else:
            break
    pool = p
    objs: List[_Obj] = []
    for kind, q in items:
        if kind == "point":
            (oid,) = struct.unpack_from("<I", b, q + 20)
            ca, cb = struct.unpack_from("<ii", b, q + 30)
            (code,) = struct.unpack_from("<I", b, q + 38)
            objs.append(_Obj(oid, [(ca, cb)], True, code))
            continue
        (oid,) = struct.unpack_from("<I", b, q + 20)
        off, n = struct.unpack_from("<II", b, q + 26)
        pos = pool + off
        if pos + 2 + 8 * n > len(b) or struct.unpack_from("<H", b, pos)[0] != 8 * n:
            raise ValueError("не сходится пул координат блока объектов")
        vals = struct.unpack_from(f"<{2 * n}i", b, pos + 2)
        objs.append(_Obj(oid, list(zip(vals[0::2], vals[1::2]))))
    return objs


def _parse_vdb(path: Path) -> Dict[str, List[Tuple[str, str]]]:
    """Описание таблиц из *.VDB: имя таблицы -> [(поле, тип dBase 'N'/'C')]."""
    out: Dict[str, List[Tuple[str, str]]] = {}
    try:
        d = path.read_bytes()
    except OSError:
        return out
    try:
        (ntab,) = struct.unpack_from("<H", d, 0)
        p = 2
        for _ in range(ntab):
            ln = d[p]
            name = d[p + 1 : p + ln].decode("cp1251")  # в конце длины лежит лишний символ '1'
            p += 1 + ln
            (nf,) = struct.unpack_from("<I", d, p)
            p += 4
            fields = []
            for _ in range(nf):
                fields.append((_cstr(d[p : p + 11]), chr(d[p + 11])))
                p += 32  # запись поля: имя[11], тип, смещение, длина и служебные байты
            out[name] = fields
    except (struct.error, IndexError, UnicodeDecodeError):
        return out
    return out


def _find_vdb(jet: Path, data: bytes, blocks: List[Tuple[int, int, int]]) -> Optional[Path]:
    for cand in (jet.with_suffix(".VDB"), jet.with_suffix(".vdb")):
        if cand.exists():
            return cand
    return None


def _read_extent(data: bytes) -> Tuple[float, float, float, float]:
    xmin, ymin = struct.unpack_from("<dd", data, 0x40)
    xmax, ymax = struct.unpack_from("<dd", data, 0x60)
    return xmin, ymin, xmax, ymax


def _to_gdf(layer: _LayerRec, objs: List[_Obj], fields: List[Tuple[str, str]], origin: Tuple[float, float],
            want_points: bool, polygons: bool) -> Any:
    import geopandas as gpd
    from shapely.geometry import LineString, Point, Polygon

    ox, oy = origin

    def xy(pt: Tuple[int, int]) -> Tuple[float, float]:
        return ox + pt[0] * _UNIT, oy + pt[1] * _UNIT

    geoms, ids, codes = [], [], []
    for o in objs:
        if o.is_point != want_points:
            continue
        coords = [xy(p) for p in o.pts]
        if o.is_point:
            geoms.append(Point(coords[0]))
        elif polygons and len(coords) >= 4:
            geoms.append(Polygon(coords))
        elif len(coords) >= 2:
            geoms.append(LineString(coords))
        else:
            continue
        ids.append(o.id)
        codes.append(o.code)
    cols: Dict[str, Any] = {}
    for fname, _ftype in fields:
        cols[fname] = [None] * len(geoms)
    cols["jet_id"] = ids
    if want_points:
        cols["code"] = codes
    return gpd.GeoDataFrame(cols, geometry=geoms, crs=None)


def read_jet(path: Any) -> JetProject:
    path = Path(path)
    data = path.read_bytes()
    if not data.startswith(b"\xf4\x01") or b"Easy Trace JET" not in data[:64]:
        raise ValueError("не проект Easy Trace (*.jet): нет заголовка 'Easy Trace JET'")
    blocks = _blocks(data)
    head = data[6:40].split(b"\0", 1)[0].decode("latin-1")
    version = head.replace("Easy Trace JET", "").strip()
    version = "".join(ch for ch in version.split()[0] if ch.isdigit() or ch == ".") if version else ""
    extent = _read_extent(data)

    layer_recs: List[_LayerRec] = []
    rasters: List[str] = []
    obj_blocks: List[Tuple[int, int, int]] = []
    for tag, s, ln in blocks:
        if tag == 0x1F5:
            layer_recs = _parse_layers(data, s, ln)
        elif _RASTER_TAGS[0] <= tag < _RASTER_TAGS[1]:
            name = _cstr(data[s : s + ln]).replace("\\", "/").rsplit("/", 1)[-1]
            if name:
                rasters.append(name)
        elif tag >= _OBJECT_TAG_MIN:
            obj_blocks.append((tag, s, ln))
    obj_blocks.sort()

    # растровые слои: записи без цвета (id 159..), их имена нужны, если блоков 0x258.. нет
    n_ras = len(rasters)
    vector_recs = layer_recs[n_ras:] if n_ras else [r for r in layer_recs if r.kind or r.name.startswith("_")
                                                    or not r.name.lower().endswith((".tif", ".jpg", ".tiff", ".png"))]
    raster_size: Optional[Tuple[int, int]] = None
    for r in layer_recs:
        if r.raster_size[0] > 0 and r.raster_size[1] > 0 and r.name.lower().endswith((".tif", ".jpg", ".tiff")):
            raster_size = r.raster_size
    if not rasters:
        rasters = [r.name for r in layer_recs if r not in vector_recs]

    vdb_path = _find_vdb(path, data, blocks)
    tables = _parse_vdb(vdb_path) if vdb_path else {}

    nonempty = [r for r in vector_recs if r.count > 0]
    parsed: Dict[str, List[_Obj]] = {}
    for rec, (tag, s, ln) in zip(nonempty, obj_blocks):
        try:
            parsed[rec.name] = _parse_block(data[s : s + ln])
        except (ValueError, struct.error) as exc:
            warnings.warn(f"слой {rec.name!r}: блок 0x{tag:x} не разобран ({exc})", stacklevel=2)
            parsed[rec.name] = []

    origin = (extent[0], extent[1])
    layers: Dict[str, Any] = {}
    for rec in vector_recs:
        objs = parsed.get(rec.name, [])
        fields = tables.get(rec.name, [])
        lines = [o for o in objs if not o.is_point]
        has_pts = any(o.is_point for o in objs)
        closed_all = bool(lines) and all(len(o.pts) >= 4 and o.pts[0] == o.pts[-1] for o in lines)
        polygons = bool(lines) and not has_pts and (rec.kind == 4 or (rec.kind == 0 and closed_all))
        layers[rec.name] = _to_gdf(rec, objs, fields, origin, False, polygons)
        if has_pts:
            layers[rec.name + _POINTS_SUFFIX] = _to_gdf(rec, objs, fields, origin, True, False)

    proj = JetProject(version=version, extent=extent, rasters=rasters, layers=layers, raster_size=raster_size)
    if raster_size:
        dx = (extent[2] - extent[0]) / raster_size[0]
        dy = (extent[3] - extent[1]) / raster_size[1]
        proj.raster_geotransform = (extent[0], dx, 0.0, extent[3], 0.0, -dy)
    return proj


def jet_to_gpkg(path: Any, out_gpkg: Any, crs: Optional[str] = None) -> List[str]:
    """Пишет все непустые слои проекта в GeoPackage; возвращает имена записанных слоёв."""
    proj = read_jet(path)
    out = Path(out_gpkg)
    if out.exists():
        out.unlink()
    written: List[str] = []
    for name, gdf in proj.layers.items():
        if len(gdf) == 0:
            continue
        if crs:
            gdf = gdf.set_crs(crs, allow_override=True)
        gdf.to_file(out, layer=name, driver="GPKG")
        written.append(name)
    return written
