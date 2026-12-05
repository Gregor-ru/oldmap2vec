# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
import shutil
from pathlib import Path

import pytest

from oldmap2vec.kb import default_kb_root, list_editions, load_crosswalk, load_edition, select_edition

KB = default_kb_root()


def test_all_editions_valid():
    eds = list_editions()
    assert eds, "в kb/ нет ни одной редакции"


def test_template_is_valid():
    load_edition(KB / "topo" / "_template.yaml")


def test_symbols_reference_crosswalk():
    cw = load_crosswalk()
    for e in list_editions():
        ids = [s["id"] for s in e.symbols]
        assert len(ids) == len(set(ids)), f"{e.edition}: повтор id знака"
        for s in e.symbols:
            assert s["source_class"] in cw, f"{e.edition}/{s['id']}: {s['source_class']} нет в crosswalk.csv"
            assert s["geometry"] == cw[s["source_class"]]["geometry"], f"{e.edition}/{s['id']}: тип геометрии"


@pytest.fixture
def kb_tmp(tmp_path: Path) -> Path:
    root = tmp_path / "kb"
    (root / "topo").mkdir(parents=True)
    shutil.copy(KB / "schema.json", root / "schema.json")
    tpl = (KB / "topo" / "_template.yaml").read_text(encoding="utf-8")
    for year, to in [(1956, 1962), (1963, None), (1973, None)]:
        txt = tpl.replace("topo_25k-100k_yyyy", f"topo_25k-100k_{year}").replace("valid_from: 1963", f"valid_from: {year}")
        txt = txt.replace("valid_to: null", f"valid_to: {to if to else 'null'}")
        (root / "topo" / f"{year}.yaml").write_text(txt, encoding="utf-8")
    return root


@pytest.mark.parametrize(
    "scale,year,expected",
    [
        (25000, 1960, "topo_25k-100k_1956"),
        (25000, 1963, "topo_25k-100k_1963"),
        (50000, 1970, "topo_25k-100k_1963"),
        (100000, 1985, "topo_25k-100k_1973"),
        (25000, 1950, None),
        (10000, 1985, None),
        (25000, None, None),
    ],
)
def test_select_edition(kb_tmp, scale, year, expected):
    e = select_edition("topo", scale, year, kb_root=kb_tmp)
    assert (e.edition if e else None) == expected
