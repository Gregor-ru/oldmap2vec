# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""Этап meta: OCR зарамки → SheetMeta."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from ..contracts import Layout, MapType, SheetMeta
from ..workdir import WorkDir

BBox = Tuple[int, int, int, int]
SIDES = ("N", "S", "W", "E")
OPPOSITE = {"N": "S", "S": "N", "W": "E", "E": "W"}


def _frame_geometry(corners: List[Tuple[float, float]]) -> Tuple[int, int, int, int]:
    xs = [p[0] for p in corners]
    ys = [p[1] for p in corners]
    return int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))


def _side_windows(shape: Tuple[int, int], corners: List[Tuple[float, float]]) -> Dict[str, Tuple[BBox, Tuple[int, ...]]]:
    """Окна у середин сторон рамки, где подписаны соседние листы: {сторона: (окно, повороты для OCR)}."""
    h, w = shape[:2]
    x_l, t, r, b = _frame_geometry(corners)
    cx, cy = (x_l + r) // 2, (t + b) // 2
    hw, hh = int(0.13 * (r - x_l)), int(0.13 * (b - t))
    out: Dict[str, Tuple[BBox, Tuple[int, ...]]] = {}
    # подпись соседнего листа стоит в разрыве внешней рамки, у самого края: берём внешние ~45% зарамки
    if t >= 12:
        out["N"] = ((cx - hw, 0, cx + hw, max(12, int(0.45 * t))), (0,))
    if h - b >= 12:
        out["S"] = ((cx - hw, h - max(12, int(0.45 * (h - b))), cx + hw, h), (0,))
    if x_l >= 12:
        out["W"] = ((0, cy - hh, max(12, int(0.45 * x_l)), cy + hh), (270, 90))
    if w - r >= 12:
        out["E"] = ((w - max(12, int(0.45 * (w - r))), cy - hh, w, cy + hh), (270, 90))
    return out


def _corner_windows(shape: Tuple[int, int], corners: List[Tuple[float, float]]) -> Dict[str, BBox]:
    """Окна углов рамки с подписями градусов (снаружи рамки и немного внутрь)."""
    h, w = shape[:2]
    x_l, t, r, b = _frame_geometry(corners)
    d_out = max(120, int(0.04 * (r - x_l)))
    d_in = 70
    box = lambda x0, y0, x1, y1: (max(0, x0), max(0, y0), min(w, x1), min(h, y1))  # noqa: E731
    return {
        "TL": box(x_l - d_out, t - d_out, x_l + d_in + 50, t + d_in),
        "TR": box(r - d_in - 50, t - d_out, r + d_out, t + d_in),
        "BR": box(r - d_in - 50, b - d_in, r + d_out, b + d_out),
        "BL": box(x_l - d_out, b - d_in, x_l + d_in + 50, b + d_out),
    }


def _wide_window(shape: Tuple[int, int], corners: List[Tuple[float, float]], side: str) -> BBox:
    """Окно у середины стороны целиком (вся зарамка) — слова из него не идут в общий текст."""
    h, w = shape[:2]
    x_l, t, r, b = _frame_geometry(corners)
    cx, cy = (x_l + r) // 2, (t + b) // 2
    hw, hh = int(0.13 * (r - x_l)), int(0.13 * (b - t))
    return {
        "N": (cx - hw, 0, cx + hw, t),
        "S": (cx - hw, b, cx + hw, h),
        "W": (0, cy - hh, x_l, cy + hh),
        "E": (r, cy - hh, w, cy + hh),
    }[side]


def _inside(box: BBox, win: BBox) -> bool:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return win[0] <= cx <= win[2] and win[1] <= cy <= win[3]


def _auto(img: Any, corners: Optional[List[Tuple[float, float]]]) -> SheetMeta:
    from ..layout.stage import margin_strips
    from .ocrmeta import code_from_bounds, coord_labels, corner_bounds, lines_from_words, merge_variants, ocr_strip
    from .parse import parse_text

    shape = img.shape
    adjacent: Dict[str, str] = {}
    side_wins: Dict[str, Tuple[BBox, Tuple[int, ...]]] = {}
    side_texts: Dict[str, List[str]] = {}
    center_boxes: List[BBox] = []
    raw_extra: List[str] = []

    if corners is not None:
        side_wins = _side_windows(shape, corners)
        for side, (win, rots) in side_wins.items():
            texts: List[str] = []
            for rot in rots:
                for psm in (11, 6):
                    for scale in (None, 5.0):
                        words = ocr_strip(img, win, rotate=rot, psm=psm, scale=scale)
                        lines = lines_from_words(words, min_conf=0.0)
                        texts += [ln.text for ln in lines]
                        if lines:
                            texts.append(" ".join(ln.text for ln in lines))
            side_texts[side] = texts
            center_boxes.append(_wide_window(shape, corners, side))

    # --- общий текст зарамки ---
    gen_lines: List[str] = []
    # с рамкой — мелкий текст, читаем увеличенным (psm 11); без рамки — крупный текст плана: несколько режимов/масштабов
    variants = [(11, None, 1100), (11, 3.0, 1100)] if corners is not None else [(6, 1.0, 4000), (6, 0.5, 4000), (4, 0.5, 4000), (3, 1.0, 4000)]
    strips = [(s_, variants[:1]) for s_ in margin_strips(shape, corners) if (s_[3] - s_[1]) <= 3 * (s_[2] - s_[0])]  # боковые: текст вертикальный
    if corners is not None:
        # внешняя половина полосы: туда выносят «Издание …», масштаб, шифр — без шкал и километровых подписей
        h = shape[0]
        _, t, _, b = _frame_geometry(corners)
        strips += [((0, 0, shape[1], max(12, int(0.5 * t))), variants), ((0, h - max(12, int(0.5 * (h - b))), shape[1], h), variants)]
    for strip, vs in strips:
        for psm, sc, tile in vs:
            words = ocr_strip(img, strip, psm=psm, scale=sc, tile=tile)
            words = [w for w in words if not any(_inside(w.box, cb) for cb in center_boxes)]
            gen_lines += [ln.text for ln in lines_from_words(words)]

    meta = parse_text(gen_lines)

    # --- подписи градусов в углах рамки ---
    bounds: Optional[Tuple[float, float, float, float]] = None
    if corners is not None:
        labels = {}
        for name, win in _corner_windows(shape, corners).items():
            variants = [
                ocr_strip(img, win, psm=psm, tile=3000, scale=sc, clean=cl)
                for psm, sc, cl in ((11, None, False), (6, 3.0, False), (11, 3.0, True), (6, 3.0, True))
            ]
            labels[name] = coord_labels(merge_variants(variants))
            raw_extra.append(f"[{name}] " + " ".join(f"{v:.4f}" for v, _, _ in labels[name]))
        bounds = corner_bounds(labels)

    # --- собственная номенклатура ---
    from .adjacency import choose_own

    scale = None
    own, adjacent, full = choose_own(side_texts, direct=meta.nomenclature)
    for side in SIDES:
        if side in side_texts:
            raw_extra.append(f"[{side}] OCR: {full.get(side, '-')}; подтверждён: {adjacent.get(side, '-')}")
    if own is None:
        own = meta.nomenclature if meta.nomenclature not in full.values() else None
        adjacent = {}
    if own is None and bounds is not None:
        cb = code_from_bounds(bounds)
        if cb:
            own, scale = cb
    meta.nomenclature = own
    meta.adjacent = dict(adjacent)
    # границы из подписей согласуем с номенклатурой: при расхождении верим номенклатуре
    meta.bounds_deg = _check_bounds(bounds, own)
    if own and meta.scale is None:
        meta.scale = scale or _scale_of(own)
    if (own or adjacent) and meta.map_type == MapType.unknown:
        meta.map_type = MapType.topo
    meta.raw_text = list(meta.raw_text) + raw_extra
    return meta


def _check_bounds(bounds: Optional[Tuple[float, float, float, float]], own: Optional[str]) -> Optional[Tuple[float, float, float, float]]:
    if bounds is None or own is None:
        return bounds
    try:
        from ..georef.nomenclature import parse_nomenclature

        sb = parse_nomenclature(own).bounds
    except Exception:
        return bounds
    if all(abs(a - b) <= 0.02 for a, b in zip(bounds, sb)):
        return bounds
    return None


def _scale_of(code: str) -> Optional[int]:
    try:
        from ..georef.nomenclature import parse_nomenclature

        return parse_nomenclature(code).scale
    except Exception:
        from .parse import _scale_from_code

        return _scale_from_code(code)


def _own_from_adjacent(adjacent: Dict[str, str]) -> Optional[str]:
    """Собственная номенклатура = сосед сверху, сдвинутый на юг, и т. д.; при расхождении — большинство."""
    try:
        from ..georef.nomenclature import adjacent as step
    except Exception:
        return None
    votes: Dict[str, int] = {}
    for side, code in adjacent.items():
        try:
            c = step(code, OPPOSITE[side])
        except Exception:
            continue
        votes[c] = votes.get(c, 0) + 1
    if not votes:
        return None
    return max(votes.items(), key=lambda kv: kv[1])[0]


def run_meta(wd: WorkDir, overrides: Optional[Dict[str, Any]] = None, **opts: Any) -> None:
    from ..layout import detect_frame
    from ..layout.stage import load_image

    img = load_image(wd)
    corners: Optional[List[Tuple[float, float]]] = None
    if wd.layout_json.exists():
        corners = wd.read_model(wd.layout_json, Layout).frame_corners
    else:
        try:
            corners = detect_frame(img)
        except Exception:
            corners = None
    try:
        meta = _auto(img, corners)
    except Exception as e:  # ошибки OCR не должны ронять этап
        meta = SheetMeta(raw_text=[f"(ошибка OCR: {type(e).__name__}: {e})"])
    if overrides:
        applied: List[str] = []
        for k, v in overrides.items():
            if k not in SheetMeta.model_fields or k in ("contract_version", "manual_overrides"):
                continue
            if k == "map_type":
                v = MapType(v)
            setattr(meta, k, v)
            applied.append(k)
        meta.manual_overrides = sorted(set(meta.manual_overrides) | set(applied))
    wd.write_model(wd.meta_json, meta)
