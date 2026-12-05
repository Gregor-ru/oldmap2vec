# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""GUI: загрузка, обработка в фоне, статус, overlay, экспорт."""
import io
import time
import zipfile

import pytest
import synth

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytestmark = [pytest.mark.geo, pytest.mark.ocr]


def test_gui_flow(tmp_path):
    from fastapi.testclient import TestClient

    from oldmap2vec.gui.app import create_app

    scan = tmp_path / "plan.png"
    synth.landuse_plan(scan)
    cl = TestClient(create_app(tmp_path / "ws"))
    assert "oldmap2vec" in cl.get("/").text
    r = cl.post("/api/sheets", files=[("files", ("plan.png", scan.read_bytes(), "image/png"))])
    assert r.status_code == 200, r.text
    sid = r.json()[0]["id"]
    assert cl.get(f"/api/sheets/{sid}/preview").status_code == 200
    assert cl.post(f"/api/sheets/{sid}/run").status_code == 200
    for _ in range(600):
        st = cl.get(f"/api/sheets/{sid}/status").json()
        if not st["running"]:
            break
        time.sleep(0.5)
    assert not st["error"], st
    assert all(st["stages"].values())
    ov = cl.get(f"/api/sheets/{sid}/overlay.png")
    assert ov.status_code == 200 and ov.content[:4] == b"\x89PNG"
    assert cl.get(f"/api/sheets/{sid}/legend").json()
    assert "map_body" in cl.get(f"/api/sheets/{sid}/layout").json()
    r = cl.post(f"/api/sheets/{sid}/export", json={"formats": ["gpkg", "geojson"], "encoding": "UTF-8"})
    assert r.status_code == 200, r.text
    z = zipfile.ZipFile(io.BytesIO(cl.get(r.json()["zip"]).content))
    names = z.namelist()
    assert any(n.startswith("gpkg/") for n in names) and any(n.startswith("geojson/") for n in names)
    assert cl.post(f"/api/sheets/{sid}/export", json={"formats": ["nope"]}).status_code == 400
