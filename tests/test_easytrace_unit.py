# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Юнит-тесты читалки Easy Trace на синтетических данных (без unknown_data/)."""
import struct

import pytest

from oldmap2vec.io import easytrace as et


def _line_block(rings):
    """Блок объектов из линий: элементы по 38 байт, затем пул координат."""
    recs, pool = b"", b""
    for i, pts in enumerate(rings):
        recs += b"\0\0\0\0" + struct.pack("<4i", 0, 0, 1, 1) + struct.pack("<I", i + 1)
        recs += struct.pack("<HII", 0, len(pool), len(pts)) + b"\0\0\0\0"
        pool += struct.pack("<H", 8 * len(pts)) + b"".join(struct.pack("<ii", *p) for p in pts)
    return recs + pool


def test_parse_block_lines():
    ring = [(0, 0), (10000, 0), (10000, 10000), (0, 0)]
    objs = et._parse_block(_line_block([ring, [(1, 2), (3, 4)]]))
    assert [o.id for o in objs] == [1, 2]
    assert objs[0].pts == ring and objs[1].pts == [(1, 2), (3, 4)]


def test_parse_block_point_item():
    item = b"\x04\x00\x30\x00" + struct.pack("<4i", 0, 0, 2, 2) + struct.pack("<I", 7)
    item += b"\0\0" + b"\xff\xff\xff\xff" + struct.pack("<ii", 1, 1) + struct.pack("<I", 306) + b"\0\0"
    assert len(item) == 44
    (o,) = et._parse_block(item)
    assert o.is_point and o.pts == [(1, 1)] and o.id == 7 and o.code == 306


def test_parse_block_bad_pool():
    blk = bytearray(_line_block([[(0, 0), (1, 1)]]))
    blk[38] = 99  # длина пула не 8*n
    with pytest.raises(ValueError):
        et._parse_block(bytes(blk))


def test_read_jet_rejects_foreign_file(tmp_path):
    p = tmp_path / "x.jet"
    p.write_bytes(b"not a jet file" * 10)
    with pytest.raises(ValueError):
        et.read_jet(p)
