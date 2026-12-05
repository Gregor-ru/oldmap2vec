# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""QGIS-плагин oldmap2vec (GPL). Не импортирует ядро oldmap2vec — только вызывает его CLI."""


def classFactory(iface):  # noqa: N802 (имя требует QGIS)
    from .plugin import Oldmap2VecPlugin

    return Oldmap2VecPlugin(iface)
