# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""OCR областей изображения (Tesseract) с возвратом слов и строк в координатах всего изображения."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

BBox = Tuple[int, int, int, int]
MAX_OCR_SIDE = 7000  # px, предел длинной стороны фрагмента, отправляемого в Tesseract


@dataclass
class Word:
    text: str
    conf: float
    box: BBox  # x0, y0, x1, y1 в пикселях полного изображения
    line: Tuple[int, int, int, int]  # (block, par, line, rot) — идентификатор строки Tesseract


def ocr_words(
    img: Any,
    region: BBox,
    psm: int = 6,
    scale: Optional[float] = None,
    rotate: int = 0,
    lang: str = "rus+eng",
    min_conf: float = 0.0,
    clean: bool = False,
) -> List[Word]:
    """Слова во фрагменте region. rotate: 0 | 90 | 270 (поворот против часовой, чтобы читать вертикальный текст).

    Ошибки Tesseract не пробрасываются — возвращается пустой список.
    """
    import cv2
    import numpy as np

    a = np.asarray(img)
    H, W = a.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in region]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return []
    crop = np.ascontiguousarray(a[y0:y1, x0:x1, :3] if a.ndim == 3 else a[y0:y1, x0:x1])
    if rotate == 90:
        crop = np.ascontiguousarray(np.rot90(crop, 1))  # против часовой
    elif rotate == 270:
        crop = np.ascontiguousarray(np.rot90(crop, 3))
    ch, cw = crop.shape[:2]
    if scale is None:
        short = min(ch, cw)
        scale = 1.0 if short >= 250 else min(3.5, 300.0 / max(short, 1))
    scale = min(scale, MAX_OCR_SIDE / max(ch, cw))
    if abs(scale - 1.0) > 1e-3:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    if clean:
        crop = _clean_lines(crop)
    try:
        import pytesseract

        data = pytesseract.image_to_data(crop, lang=lang, config=f"--psm {psm}", output_type=pytesseract.Output.DICT)
    except Exception:
        return []
    out: List[Word] = []
    n = len(data["text"])
    for i in range(n):
        t = (data["text"][i] or "").strip()
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            conf = -1.0
        if not t or conf < min_conf:
            continue
        pad = 10 if clean else 0
        lx, ly = (data["left"][i] - pad) / scale, (data["top"][i] - pad) / scale
        lw, lh = data["width"][i] / scale, data["height"][i] / scale
        # обратно из повёрнутого фрагмента в исходный
        if rotate == 90:  # rot90 против часовой: (x, y) повёрнутого = (y_orig, cw_orig - x_orig)
            bx0, by0, bx1, by1 = ly, cw / scale - (lx + lw), ly + lh, cw / scale - lx
        elif rotate == 270:
            bx0, by0, bx1, by1 = ch / scale - (ly + lh), lx, ch / scale - ly, lx + lw
        else:
            bx0, by0, bx1, by1 = lx, ly, lx + lw, ly + lh
        box = (int(x0 + bx0), int(y0 + by0), int(x0 + bx1), int(y0 + by1))
        out.append(Word(t, conf, box, (data["block_num"][i], data["par_num"][i], data["line_num"][i], rotate)))
    return out


def _clean_lines(crop: Any) -> Any:
    """Бинаризация и удаление длинных линий (толстая рамка, шкала), чтобы подпись в разрыве читалась."""
    import cv2
    import numpy as np

    g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY) if crop.ndim == 3 else crop
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    ln = max(41, int(0.5 * min(bw.shape[:2])))
    h_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((1, ln), np.uint8))
    v_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((ln, 1), np.uint8))
    lines = cv2.dilate(h_lines | v_lines, np.ones((3, 3), np.uint8))
    out = np.where(lines > 0, 0, bw).astype(np.uint8)
    return cv2.copyMakeBorder(255 - out, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)


def group_lines(words: List[Word]) -> List[Tuple[str, BBox, float]]:
    """Слова → строки (текст, габарит, средняя уверенность) в порядке чтения Tesseract."""
    lines: dict = {}
    order: List[Any] = []
    for w in words:
        if w.line not in lines:
            lines[w.line] = []
            order.append(w.line)
        lines[w.line].append(w)
    res = []
    for k in order:
        ws = lines[k]
        text = " ".join(w.text for w in ws)
        box = (min(w.box[0] for w in ws), min(w.box[1] for w in ws), max(w.box[2] for w in ws), max(w.box[3] for w in ws))
        conf = sum(w.conf for w in ws) / len(ws)
        res.append((text, box, conf))
    return res


def good_word(w: Word) -> bool:
    """Слово — не мусор: достаточно уверенное и содержит буквы/цифры."""
    alnum = sum(ch.isalnum() for ch in w.text)
    return w.conf >= 50 and alnum >= 2 and alnum >= 0.5 * len(w.text)


def merge_boxes(boxes: List[BBox], gap: int) -> List[BBox]:
    """Объединяет перекрывающиеся/близкие (на расстоянии ≤ gap) прямоугольники в блоки."""
    bs = [list(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        out: List[List[int]] = []
        for b in bs:
            for o in out:
                if b[0] <= o[2] + gap and o[0] <= b[2] + gap and b[1] <= o[3] + gap and o[1] <= b[3] + gap:
                    o[0], o[1], o[2], o[3] = min(o[0], b[0]), min(o[1], b[1]), max(o[2], b[2]), max(o[3], b[3])
                    changed = True
                    break
            else:
                out.append(b)
        bs = out
    return [(b[0], b[1], b[2], b[3]) for b in bs]
