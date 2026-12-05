# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Разбор текста зарамочного оформления (без OCR)."""
import pytest

from oldmap2vec.contracts import MapType
from oldmap2vec.meta.parse import parse_coord_label, parse_text


@pytest.mark.parametrize(
    "lines,field,value",
    [
        (["Издание 1979 г."], "year_edition", 1979),
        (["Первое издание 1954"], "year_edition", 1954),
        (["Съемка 1952 г.", "Издание 1954 г."], "year_survey", 1952),
        (["Составлен в 1965 г."], "year_edition", 1965),
        (["Изследованіе 1898 и 1899 годовъ."], "year_survey", 1899),
        (["Масштаб 1:100 000"], "scale", 100000),
        (["М 1:25000"], "scale", 25000),
        (["Составлен в 1965 г.   Масштаб 1:10 000"], "scale", 10000),
        (["в 1 сантиметре 1 километр"], "scale", 100000),
        (["в 1 сантиметре 500 метров"], "scale", 50000),
        (["в 1 сантиметре 2 километра"], "scale", 200000),
        (["Генеральный штаб"], "publisher", "ГШ"),
        (["ГУГК при Совете Министров СССР"], "publisher", "ГУГК"),
    ],
)
def test_fields(lines, field, value):
    assert getattr(parse_text(lines), field) == value


@pytest.mark.parametrize(
    "lines,mt",
    [
        (["План землепользования колхоза «Заря»"], MapType.landuse),
        (["Почвенная карта совхоза"], MapType.soil),
        (["Карта киргизскаго землепользованія и пастбищныхъ районовъ"], MapType.landuse),
        (["E-43-VII", "Издание 1954 г."], MapType.topo),
        (["что-то непонятное"], MapType.unknown),
    ],
)
def test_map_type(lines, mt):
    assert parse_text(lines).map_type == mt


def test_nomenclature_normalized():
    assert parse_text(["лист Р-43-115,116 вдоль рамки"]).nomenclature == "P-43-115,116"


def test_raw_text_kept():
    m = parse_text(["Издание 1979 г.", "мусор"])
    assert m.raw_text == ["Издание 1979 г.", "мусор"]


@pytest.mark.parametrize(
    "label,deg",
    [("61°00'", 61.0), ("75°30′", 75.5), ("60° 40'", 60 + 40 / 60), ("18°40'", 18 + 40 / 60), ("72°00", 72.0)],
)
def test_coord_label(label, deg):
    assert parse_coord_label(label) == pytest.approx(deg)


def test_coord_label_bad():
    assert parse_coord_label("Локосово 23 км") is None
