# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Синтетические карты с известной «правдой» для тестов."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "C:/Windows/Fonts/arial.ttf",
]

PAPER = (246, 242, 230)
INK = (20, 20, 20)
# класс -> (RGB заливки, подпись легенды)
CLASSES: Dict[str, Tuple[Tuple[int, int, int], str]] = {
    "arable": ((236, 214, 120), "Пашня"),
    "forest": ((120, 175, 95), "Лес"),
    "water": ((120, 170, 225), "Озера"),
    "hayfield": ((200, 230, 160), "Сенокосы"),
}

FRAME = (100, 120, 1300, 1020)  # x0, y0, x1, y1 внутренней рамки
SWATCH = (48, 28)


def find_font() -> Optional[str]:
    for f in FONT_CANDIDATES:
        if Path(f).exists():
            return f
    return None


def _font(size: int):
    f = find_font()
    return ImageFont.truetype(f, size) if f else ImageFont.load_default()


def landuse_plan(
    path: Path,
    with_legend: bool = True,
    title: str = "План землепользования колхоза «Заря»",
    subtitle: str = "Составлен в 1965 г.   Масштаб 1:10 000",
) -> Dict[str, np.ndarray]:
    """Рисует план 1700x1150: рамка, 4 класса угодий, подписи, легенда справа.

    Возвращает {класс: bool-маска} (правда для каждого класса) и "frame" -> углы.
    """
    W, H = 1700, 1150
    im = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(im)
    x0, y0, x1, y1 = FRAME
    masks: Dict[str, np.ndarray] = {}

    regions = {
        "arable": [(x0, y0, 700, 600)],
        "forest": [(700, y0, x1, 520)],
        "water": [(450, 650, 800, 900)],
        "hayfield": [(900, 600, x1, y1), (x0, 600, 400, y1)],
    }
    for cls, rects in regions.items():
        rgb = CLASSES[cls][0]
        m = np.zeros((H, W), bool)
        for (a, b, c, e) in rects:
            d.rectangle((a, b, c - 1, e - 1), fill=rgb)
            m[b:e, a:c] = True
        masks[cls] = m
    # перекрытия масок не допускаем: последний нарисованный побеждает
    order = list(regions)
    for i, cls in enumerate(order):
        for later in order[i + 1 :]:
            masks[cls] &= ~masks[later]

    # контуры угодий и шум: подписи и тонкие линии дорог
    for cls, rects in regions.items():
        for (a, b, c, e) in rects:
            d.rectangle((a, b, c - 1, e - 1), outline=INK, width=2)
    d.line((x0, 560, x1, 300), fill=(150, 60, 40), width=3)
    f_small = _font(18)
    for (tx, ty, t) in [(250, 300, "123"), (950, 300, "кв. 7"), (560, 760, "оз. Круглое"), (1000, 800, "45")]:
        d.text((tx, ty), t, fill=INK, font=f_small)

    # рамка
    d.rectangle((x0, y0, x1, y1), outline=INK, width=4)
    d.rectangle((x0 - 14, y0 - 14, x1 + 14, y1 + 14), outline=INK, width=2)

    # заголовок и зарамка
    d.text((x0, 30), title, fill=INK, font=_font(34))
    d.text((x0, 1060), subtitle, fill=INK, font=_font(24))

    if with_legend:
        lx, ly = 1360, 200
        d.text((lx, ly - 50), "Условные обозначения", fill=INK, font=_font(22))
        for i, cls in enumerate(CLASSES):
            rgb, label = CLASSES[cls]
            y = ly + i * 60
            d.rectangle((lx, y, lx + SWATCH[0], y + SWATCH[1]), fill=rgb, outline=INK, width=2)
            d.text((lx + SWATCH[0] + 16, y + 2), label, fill=INK, font=_font(24))

    im.save(path)
    masks["_frame"] = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
    return masks


def legend_swatch_boxes() -> List[Tuple[int, int, int, int]]:
    lx, ly = 1360, 200
    return [(lx, ly + i * 60, lx + SWATCH[0], ly + i * 60 + SWATCH[1]) for i in range(len(CLASSES))]


def color_blocks(h: int = 300, w: int = 400) -> Tuple[np.ndarray, np.ndarray]:
    """Три цветных блока + бумага + чёрный текст/линии. Возвращает (RGB, правда меток 0..3)."""
    img = np.full((h, w, 3), PAPER, np.uint8)
    truth = np.zeros((h, w), np.uint8)
    cols = [CLASSES["arable"][0], CLASSES["forest"][0], CLASSES["water"][0]]
    for i, c in enumerate(cols):
        img[20:280, 20 + i * 125 : 135 + i * 125] = c
        truth[20:280, 20 + i * 125 : 135 + i * 125] = i + 1
    rng = np.random.default_rng(0)
    img = np.clip(img.astype(int) + rng.integers(-6, 7, img.shape), 0, 255).astype(np.uint8)  # шум печати/скана
    img[140:143, :] = INK  # линия поверх
    img[60:75, 40:90] = INK  # «подпись»
    return img, truth
