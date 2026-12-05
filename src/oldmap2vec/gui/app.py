# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""Локальный сервер GUI (FastAPI). Тяжёлые библиотеки импортируются внутри функций."""

from __future__ import annotations

import io
import json
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException, UploadFile  # модуль грузится только при запуске GUI
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response

STATIC = Path(__file__).parent / "static"
OVERLAY_ALPHA = 140
PALETTE = [
    (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180),
    (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 190), (0, 128, 128), (170, 110, 40),
    (128, 0, 0), (128, 128, 0), (0, 0, 128), (170, 255, 195),
]


def _color(value: int) -> List[int]:
    return list(PALETTE[(int(value) - 1) % len(PALETTE)])


def create_app(workspace: Path):
    from .. import contracts as c
    from ..pipeline import STAGE_NAMES, run_stage, stage_status
    from ..workdir import WorkDir

    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    app = FastAPI(title="oldmap2vec")
    jobs: Dict[str, Dict[str, Any]] = {}
    lock = threading.Lock()

    def get_wd(sid: str) -> WorkDir:
        if not re.fullmatch(r"[\w\-]+", sid, flags=re.UNICODE) or not (workspace / sid / "sheet.json").exists():
            raise HTTPException(404, "Лист не найден")
        return WorkDir(workspace / sid)

    def sheet_state(sid: str) -> Dict[str, Any]:
        wd = WorkDir(workspace / sid)
        job = jobs.get(sid, {})
        info: Dict[str, Any] = {"id": sid, "stages": stage_status(wd), "stage_order": STAGE_NAMES}
        try:
            si = wd.sheet()
            info.update(width=si.width, height=si.height, preview_scale=si.preview_scale)
        except Exception:
            pass
        info.update(running=bool(job.get("running")), current=job.get("current"), error=job.get("error"), error_stage=job.get("error_stage"))
        info["has_report"] = wd.report_html.exists()
        info["has_result"] = wd.result_gpkg.exists()
        return info

    @app.get("/", response_class=HTMLResponse)
    def index():
        return HTMLResponse((STATIC / "index.html").read_text(encoding="utf-8"))

    @app.get("/api/formats")
    def formats():
        from ..export import FORMATS

        return {k: {"driver": v[0], "ext": v[1], "note": v[2]} for k, v in FORMATS.items()}

    @app.get("/api/sheets")
    def list_sheets():
        out = []
        for d in sorted(workspace.iterdir()) if workspace.exists() else []:
            if (d / "sheet.json").exists():
                out.append(sheet_state(d.name))
        return out

    @app.post("/api/sheets")
    async def upload(files: List[UploadFile]):
        from ..ingest import make_sheet_id
        from ..ingest import run as ingest_run

        created = []
        for f in files:
            name = Path(f.filename or "scan.png").name
            sid = base = make_sheet_id(Path(name))
            n = 2
            while (workspace / sid).exists():
                sid = f"{base}_{n}"
                n += 1
            up = workspace / sid / "upload"
            up.mkdir(parents=True)
            dst = up / name
            with dst.open("wb") as fh:
                shutil.copyfileobj(f.file, fh)
            wd = WorkDir(workspace / sid)
            try:
                ingest_run(wd, scan=dst)
            except Exception as e:  # noqa: BLE001
                shutil.rmtree(workspace / sid, ignore_errors=True)
                raise HTTPException(400, f"Не удалось прочитать {name}: {e}") from e
            created.append(sheet_state(sid))
        return created

    def _worker(sid: str, start: str):
        wd = WorkDir(workspace / sid)
        job = jobs[sid]
        try:
            for name in STAGE_NAMES[STAGE_NAMES.index(start):]:
                job["current"] = name
                try:
                    run_stage(name, wd)
                except Exception as e:  # noqa: BLE001
                    job["error"] = f"{type(e).__name__}: {e}"
                    job["error_stage"] = name
                    break
        finally:
            job["running"] = False
            job["current"] = None

    @app.post("/api/sheets/{sid}/run")
    def run(sid: str, start: str = "layout"):
        get_wd(sid)
        if start not in STAGE_NAMES or start == "ingest":
            raise HTTPException(400, "Неизвестный этап")
        with lock:
            if jobs.get(sid, {}).get("running"):
                raise HTTPException(409, "Обработка уже идёт")
            jobs[sid] = {"running": True, "current": start, "error": None, "error_stage": None, "started": time.time()}
        threading.Thread(target=_worker, args=(sid, start), daemon=True).start()
        return sheet_state(sid)

    @app.get("/api/sheets/{sid}/status")
    def status(sid: str):
        get_wd(sid)
        return sheet_state(sid)

    @app.get("/api/sheets/{sid}/preview")
    def preview(sid: str):
        wd = get_wd(sid)
        if not wd.preview.exists():
            raise HTTPException(404, "Нет превью")
        return FileResponse(wd.preview, media_type="image/jpeg")

    def _preview_size(wd: WorkDir):
        from PIL import Image

        with Image.open(wd.preview) as im:
            return im.size

    @app.get("/api/sheets/{sid}/legend")
    def legend(sid: str):
        wd = get_wd(sid)
        if not wd.segments_json.exists():
            return []
        seg = wd.read_model(wd.segments_json, c.SegmentsIndex)
        return [
            {"value": k.value, "name": k.name_ru or k.source_class or f"класс {k.value}", "color": _color(k.value),
             "geometry": k.geometry.value if hasattr(k.geometry, "value") else str(k.geometry)}
            for k in seg.classes if k.value != 0
        ]

    @app.get("/api/sheets/{sid}/overlay.png")
    def overlay(sid: str):
        import numpy as np
        import rasterio
        from PIL import Image

        wd = get_wd(sid)
        if not wd.classes_tif.exists():
            raise HTTPException(404, "Классы ещё не посчитаны")
        pw, ph = _preview_size(wd)
        with rasterio.open(wd.classes_tif) as ds:
            # читаем сразу в размере превью (nearest), без загрузки всего растра
            arr = ds.read(1, out_shape=(ph, pw), resampling=rasterio.enums.Resampling.nearest)
        rgba = np.zeros((ph, pw, 4), dtype=np.uint8)
        for v in np.unique(arr):
            if v == 0:
                continue
            m = arr == v
            rgba[m, :3] = _color(int(v))
            rgba[m, 3] = OVERLAY_ALPHA
        buf = io.BytesIO()
        Image.fromarray(rgba).save(buf, format="PNG")
        return Response(buf.getvalue(), media_type="image/png")

    @app.get("/api/sheets/{sid}/layout")
    def layout(sid: str):
        wd = get_wd(sid)
        if not wd.layout_json.exists():
            return JSONResponse({})
        lay = wd.read_model(wd.layout_json, c.Layout)
        s = wd.sheet().preview_scale
        k = lambda pts: [[x * s, y * s] for x, y in pts]  # noqa: E731
        return {
            "map_body": k(lay.map_body),
            "frame": k(lay.frame_corners) if lay.frame_corners else None,
            "legend_boxes": [[b[0] * s, b[1] * s, b[2] * s, b[3] * s] for b in lay.legend_boxes],
        }

    @app.post("/api/sheets/{sid}/export")
    def export(sid: str, body: Dict[str, Any]):
        from ..export import FORMATS, export_result
        from ..export.writers import make_zip

        wd = get_wd(sid)
        fmts = body.get("formats") or []
        enc = str(body.get("encoding") or "UTF-8")
        if not fmts or any(f not in FORMATS for f in fmts):
            raise HTTPException(400, "Выберите форматы из: " + ", ".join(FORMATS))
        if enc.upper() not in ("UTF-8", "CP1251"):
            raise HTTPException(400, "Кодировка: UTF-8 или CP1251")
        if not wd.result_gpkg.exists():
            raise HTTPException(409, "Нет result.gpkg: сначала обработайте лист")
        out = wd.root / "09_gui_export"
        shutil.rmtree(out, ignore_errors=True)
        try:
            files = export_result(wd.result_gpkg, out / "files", formats=fmts, encoding=enc)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(500, f"Ошибка экспорта: {e}") from e
        make_zip(out / "files", out / "export.zip")
        return {"zip": f"/api/sheets/{sid}/export.zip", "formats": {k: [p.name for p in v] for k, v in files.items()},
                "report": f"/api/sheets/{sid}/report.html" if wd.report_html.exists() else None}

    @app.get("/api/sheets/{sid}/export.zip")
    def export_zip(sid: str):
        wd = get_wd(sid)
        z = wd.root / "09_gui_export" / "export.zip"
        if not z.exists():
            raise HTTPException(404, "Экспорт ещё не делали")
        return FileResponse(z, media_type="application/zip", filename=f"{sid}.zip")

    @app.get("/api/sheets/{sid}/report.html")
    def report(sid: str):
        wd = get_wd(sid)
        if not wd.report_html.exists():
            raise HTTPException(404, "Отчёта ещё нет")
        return FileResponse(wd.report_html, media_type="text/html")

    _ = json
    return app


def serve(workspace: Path, host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    import uvicorn

    app = create_app(workspace)
    if open_browser:
        import webbrowser

        threading.Timer(1.0, lambda: webbrowser.open(f"http://{host}:{port}")).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")
