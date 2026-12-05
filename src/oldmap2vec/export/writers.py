# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""Запись слоёв result.gpkg в разные форматы (тяжёлые импорты — внутри функций)."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict, List

# Формат -> расширение основного файла
_PER_LAYER = {"shp": ".shp", "geojson": ".geojson", "kml": ".kml", "fgb": ".fgb",
              "tab": ".tab", "mif": ".mif", "gml": ".gml"}


def read_layers(result_gpkg: Path) -> Dict[str, Any]:
    """Все непустые слои result.gpkg -> {имя: GeoDataFrame}."""
    import geopandas as gpd
    import pyogrio

    layers: Dict[str, Any] = {}
    for name, _geom in pyogrio.list_layers(result_gpkg):
        gdf = gpd.read_file(result_gpkg, layer=str(name))
        if len(gdf):
            layers[str(name)] = gdf
    return layers


def _wgs84(gdf: Any) -> Any:
    return gdf.to_crs(4326) if gdf.crs is not None else gdf


_MAIN_EXT = {".gpkg", ".shp", ".geojson", ".kml", ".fgb", ".tab", ".mif", ".gml", ".dxf"}


def _new_files(folder: Path, before: set) -> List[Path]:
    """Созданные файлы; основной файл слоя идёт раньше сопутствующих (.dbf, .mid, ...)."""
    files = [p for p in folder.iterdir() if p.is_file() and p not in before]
    return sorted(files, key=lambda p: (p.suffix.lower() not in _MAIN_EXT, p.name))


def write_format(fmt: str, layers: Dict[str, Any], folder: Path, encoding: str) -> List[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    before = set(folder.iterdir())
    if fmt == "gpkg":
        target = folder / "result.gpkg"
        if target.exists():
            target.unlink()
        for name, gdf in layers.items():
            gdf.to_file(target, layer=name, driver="GPKG")
    elif fmt == "dxf":
        _write_dxf(layers, folder / "result.dxf")
    else:
        ext = _PER_LAYER[fmt]
        for name, gdf in layers.items():
            target = folder / (name + ext)
            if target.exists():
                target.unlink()
            _write_layer(fmt, gdf, target, encoding)
    return _new_files(folder, before)


def _write_layer(fmt: str, gdf: Any, target: Path, encoding: str) -> None:
    if fmt == "shp":
        gdf.to_file(target, driver="ESRI Shapefile", encoding=encoding)
    elif fmt in ("geojson", "kml"):
        g = _wgs84(gdf)
        if fmt == "geojson":
            g.to_file(target, driver="GeoJSON")
        else:
            g.to_file(target, driver="KML")
    elif fmt in ("tab", "mif"):
        enc = "CP1251" if encoding.upper().replace("-", "") in ("CP1251", "WINDOWS1251") else "UTF-8"
        gdf.to_file(target, driver="MapInfo File", ENCODING=enc,
                    FORMAT="MIF" if fmt == "mif" else "TAB")
    elif fmt == "gml":
        gdf.to_file(target, driver="GML")
    elif fmt == "fgb":
        gdf.to_file(target, driver="FlatGeobuf")
    else:  # pragma: no cover
        raise ValueError(fmt)


def _write_dxf(layers: Dict[str, Any], target: Path) -> None:
    import geopandas as gpd
    import pandas as pd

    parts = []
    for gdf in layers.values():
        if "src_class" in gdf.columns:
            names = gdf["src_class"].fillna("").astype(str).replace("", "unclassified")
        else:
            names = pd.Series(["0"] * len(gdf), index=gdf.index)
        parts.append(gpd.GeoDataFrame({"Layer": names.values}, geometry=gdf.geometry.values, crs=gdf.crs))
    if not parts:
        return
    allg = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=parts[0].crs)
    if target.exists():
        target.unlink()
    allg.to_file(target, driver="DXF")


def make_zip(src_dir: Path, zip_path: Path) -> Path:
    if zip_path.exists():
        zip_path.unlink()
    base = zip_path.with_suffix("")
    tmp = shutil.make_archive(str(base) + "_tmp", "zip", root_dir=str(src_dir))
    Path(tmp).replace(zip_path)
    return zip_path
