# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
import shutil
from pathlib import Path

import pytest

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


def pytest_collection_modifyitems(config, items):
    no_tess = shutil.which("tesseract") is None
    for item in items:
        if no_tess and "ocr" in item.keywords:
            item.add_marker(pytest.mark.skip(reason="нет tesseract"))


@pytest.fixture
def sample():
    def _get(name: str) -> Path:
        p = SAMPLES / name
        if not p.exists():
            pytest.skip(f"нет образца {p}")
        return p

    return _get
