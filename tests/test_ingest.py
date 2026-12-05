# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
from PIL import Image

from oldmap2vec.contracts import SheetInfo
from oldmap2vec.ingest import make_sheet_id
from oldmap2vec.ingest import run as ingest
from oldmap2vec.workdir import WorkDir


def test_ingest_creates_image_and_sheet(tmp_path):
    scan = tmp_path / "Колхоз Заря 1965.png"
    Image.new("L", (120, 80), 200).save(scan, dpi=(300, 300))
    wd = WorkDir(tmp_path / "work")
    info = ingest(wd, scan=scan)
    assert wd.image.exists() and wd.sheet_json.exists()
    assert (info.width, info.height) == (120, 80)
    assert info.dpi and round(info.dpi) == 300
    assert wd.read_model(wd.sheet_json, SheetInfo) == info
    with Image.open(wd.image) as im:
        assert im.mode == "RGB"
    assert wd.preview.exists() and info.preview_scale == 1.0


def test_preview_is_downscaled(tmp_path, monkeypatch):
    import oldmap2vec.ingest as ing

    monkeypatch.setattr(ing, "PREVIEW_MAX", 50)
    scan = tmp_path / "big.png"
    Image.new("RGB", (200, 100), (10, 20, 30)).save(scan)
    info = ingest(WorkDir(tmp_path / "w"), scan=scan)
    with Image.open(tmp_path / "w" / "00_ingest" / "preview.jpg") as im:
        assert im.size == (50, 25)
    assert info.preview_scale == 0.25


def test_stage_status(tmp_path):
    from oldmap2vec.pipeline import stage_status

    scan = tmp_path / "s.png"
    Image.new("RGB", (10, 10)).save(scan)
    wd = WorkDir(tmp_path / "w")
    assert not any(stage_status(wd).values())
    ingest(wd, scan=scan)
    st = stage_status(wd)
    assert st["ingest"] and not st["layout"]


def test_sheet_id():
    from pathlib import Path

    assert make_sheet_id(Path("N-37-56-А-б (1963).tif")) == "N-37-56-А-б_1963"
