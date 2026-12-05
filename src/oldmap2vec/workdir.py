# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""Рабочий каталог листа: где лежат входы и выходы каждого этапа."""

from __future__ import annotations

from pathlib import Path
from typing import Type, TypeVar

from pydantic import BaseModel

from . import contracts as c

M = TypeVar("M", bound=BaseModel)


class WorkDir:
    """Обёртка над каталогом ``work/<sheet_id>/``.

    Все пути — свойства, чтобы этапы не собирали их руками.
    """

    def __init__(self, root: Path | str):
        self.root = Path(root)

    # 00 ingest
    @property
    def sheet_json(self) -> Path:
        return self.root / "sheet.json"

    @property
    def image(self) -> Path:
        return self.root / "00_ingest" / "image.tif"

    @property
    def preview(self) -> Path:
        return self.root / "00_ingest" / "preview.jpg"

    # 01 layout
    @property
    def layout_json(self) -> Path:
        return self.root / "01_layout" / "layout.json"

    # 02 meta
    @property
    def meta_json(self) -> Path:
        return self.root / "02_meta" / "meta.json"

    # 03 georef
    @property
    def georef_json(self) -> Path:
        return self.root / "03_georef" / "georef.json"

    @property
    def georef_tif(self) -> Path:
        return self.root / "03_georef" / "georef.tif"

    @property
    def gcps_points(self) -> Path:
        """GCP в формате QGIS Georeferencer (.points)."""
        return self.root / "03_georef" / "gcps.points"

    # 04 legend
    @property
    def legend_json(self) -> Path:
        return self.root / "04_legend" / "legend.json"

    @property
    def legend_samples_dir(self) -> Path:
        return self.root / "04_legend" / "samples"

    # 05 segment
    @property
    def segments_json(self) -> Path:
        return self.root / "05_segment" / "segments.json"

    @property
    def classes_tif(self) -> Path:
        return self.root / "05_segment" / "classes.tif"

    # 06 vectorize
    @property
    def raw_gpkg(self) -> Path:
        return self.root / "06_vector" / "raw.gpkg"

    # 07 classify
    @property
    def result_gpkg(self) -> Path:
        return self.root / "07_result" / "result.gpkg"

    # 08 export
    @property
    def export_dir(self) -> Path:
        return self.root / "08_export"

    # qa
    @property
    def report_html(self) -> Path:
        return self.root / "report.html"

    @property
    def has_georef(self) -> bool:
        return self.georef_tif.exists()

    # --- JSON helpers --------------------------------------------------------

    def write_model(self, path: Path, model: BaseModel) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(model.model_dump_json(indent=2), encoding="utf-8")
        return path

    def read_model(self, path: Path, cls: Type[M]) -> M:
        if not path.exists():
            raise FileNotFoundError(
                f"{path} не найден — сначала выполните предыдущий этап конвейера"
            )
        return cls.model_validate_json(path.read_text(encoding="utf-8"))

    def sheet(self) -> c.SheetInfo:
        return self.read_model(self.sheet_json, c.SheetInfo)
