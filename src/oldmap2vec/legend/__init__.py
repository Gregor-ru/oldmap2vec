# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""Этап «legend» (ответственный: chat-5).

Легенда листа и выбор редакции базы знаний.

Вход:  image.tif, layout.json (legend_boxes), meta.json, kb/
Выход: 04_legend/legend.json (contracts.LegendResult), 04_legend/samples/*.png

1) oldmap2vec.kb.select_edition(map_type, scale, year_edition) → kb_edition;
2) вырезать значки легенды, OCR подписей, средний цвет в Lab;
3) сопоставить с символами KB (цвет + подпись); легенда листа ПЕРЕКРЫВАЕТ KB.
"""

from __future__ import annotations

from typing import Any, Optional

from ..workdir import WorkDir
from .labels import match_label
from .ocr import extract_items

__all__ = ["match_label", "extract_items", "run"]


def _lab_de(a: Any, b: Any) -> float:
    return float(sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5)


def _kb_color_labs(ed: Any) -> list:
    """[(symbol, lab, tol)] для знаков редакции, у которых заданы цвета."""
    import numpy as np
    from skimage.color import rgb2lab

    out = []
    for s in ed.symbols:
        for col in s.get("colors") or []:
            lab = rgb2lab(np.array([[col["rgb"]]], np.uint8) / 255.0)[0, 0]
            out.append((s, tuple(float(v) for v in lab), float(col.get("tol_lab", 10.0))))
    return out


def run(wd: WorkDir, kb_root: Any = None, **opts: Any) -> None:
    import numpy as np
    from PIL import Image

    from .. import kb
    from ..contracts import Layout, LegendResult, SheetMeta

    layout = wd.read_model(wd.layout_json, Layout)
    meta: Optional[SheetMeta] = None
    if wd.meta_json.exists():
        meta = wd.read_model(wd.meta_json, SheetMeta)

    ed = None
    if meta is not None and meta.map_type.value != "unknown":
        ed = kb.select_edition(
            meta.map_type.value, meta.scale, meta.year_edition or meta.year_survey, kb_root
        )

    items = []
    if layout.legend_boxes:
        Image.MAX_IMAGE_PIXELS = None
        img = np.asarray(Image.open(wd.image).convert("RGB"))
        items = extract_items(img, list(layout.legend_boxes))

    if ed is not None:
        by_class = {s["source_class"]: s for s in ed.symbols}
        colors = _kb_color_labs(ed)
        for it in items:
            if it.source_class in by_class and not it.source_class.startswith("legend_"):
                it.kb_symbol_id = by_class[it.source_class]["id"]
            elif it.source_class and it.source_class.startswith("legend_") and it.mean_lab and colors:
                best = min(colors, key=lambda t: _lab_de(t[1], it.mean_lab))
                if _lab_de(best[1], it.mean_lab) <= best[2]:
                    it.kb_symbol_id = best[0]["id"]
                    it.source_class = best[0]["source_class"]
                    it.confidence = 0.55

    wd.legend_samples_dir.mkdir(parents=True, exist_ok=True)
    if items:
        full = Image.open(wd.image).convert("RGB")
        for it in items:
            x0, y0, x1, y1 = it.bbox
            rel = f"04_legend/samples/{it.id}.png"
            full.crop((x0, y0, x1, y1)).save(wd.root / rel)
            it.sample = rel

    wd.write_model(wd.legend_json, LegendResult(kb_edition=ed.edition if ed else None, items=items))
