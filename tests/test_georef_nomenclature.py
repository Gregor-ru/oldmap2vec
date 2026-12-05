# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Номенклатура советских топокарт → границы листа (чистая математика, без GDAL)."""
import pytest

from oldmap2vec.georef.nomenclature import adjacent, gk_zone, parse_nomenclature, sk42_epsg

M = 1 / 60


@pytest.mark.parametrize(
    "nom,scale,bounds",
    [
        ("N-37", 1_000_000, (36, 52, 42, 56)),
        ("N-37-Б", 500_000, (39, 54, 42, 56)),
        ("E-43-VII", 200_000, (72, 18 + 40 * M, 73, 19 + 20 * M)),  # лист «Бомбей», проверен по скану
        ("N-37-56", 100_000, (39.5, 54 + 20 * M, 40.0, 54 + 40 * M)),
        ("N-37-56-А", 50_000, (39.5, 54.5, 39.75, 54 + 40 * M)),
        ("N-37-56-А-б", 25_000, (39.625, 54 + 35 * M, 39.75, 54 + 40 * M)),
        ("N-37-56-А-б-1", 10_000, (39.625, 54 + 37.5 * M, 39.6875, 54 + 40 * M)),
        # севернее 60° листы 1:100 000 сдвоены; проверено по скану Нижневартовск-1979
        ("P-43-115,116", 100_000, (75.0, 60 + 40 * M, 76.0, 61.0)),
    ],
)
def test_bounds(nom, scale, bounds):
    s = parse_nomenclature(nom)
    assert s.scale == scale
    assert s.bounds == pytest.approx(bounds, abs=1e-9)
    assert s.code == nom.replace("А", "А")  # нормализованный код возвращается


@pytest.mark.parametrize(
    "raw,norm",
    [
        ("Р-43-115,116", "P-43-115,116"),  # кириллическая «Р» из OCR
        ("n-37-56", "N-37-56"),
        ("N - 37 - 56 - A", "N-37-56-А"),  # латинская A вместо кириллической, пробелы
        ("Е-43-VII", "E-43-VII"),
    ],
)
def test_normalization(raw, norm):
    assert parse_nomenclature(raw).code == norm


@pytest.mark.parametrize("bad", ["", "Z-99", "N-37-145", "N-37-XXXVII", "hello", "N-61"])
def test_invalid(bad):
    with pytest.raises(ValueError):
        parse_nomenclature(bad)


@pytest.mark.parametrize(
    "nom,d,expected",
    [
        ("P-43-115,116", "N", "P-43-103,104"),
        ("P-43-115,116", "S", "P-43-127,128"),
        ("N-37-56", "E", "N-37-57"),
        ("N-37-56", "W", "N-37-55"),
        ("N-37-60", "E", "N-38-49"),  # переход через границу листа миллионки
        ("N-37-5", "N", "O-37-137"),
        ("E-43-VII", "N", "E-43-I"),
    ],
)
def test_adjacent(nom, d, expected):
    assert adjacent(nom, d) == expected


def test_adjacent_roundtrip():
    # своя номенклатура по подписи северного соседа на рамке
    assert adjacent(adjacent("P-43-115,116", "N"), "S") == "P-43-115,116"


@pytest.mark.parametrize("lon,zone", [(75.5, 13), (72.0, 13), (39.6, 7), (30.0, 6), (179.9, 30)])
def test_gk_zone(lon, zone):
    assert gk_zone(lon) == zone


def test_sk42_epsg():
    assert sk42_epsg(13) == 28413
    assert sk42_epsg(7) == 28407
    with pytest.raises(ValueError):
        sk42_epsg(2)  # у EPSG зоны СК-42 ГК только 4..32
