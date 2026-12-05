# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""Processing-провайдер: по алгоритму на этап конвейера (реализует chat-7).

Граница лицензий: здесь НЕЛЬЗЯ делать `import oldmap2vec`. Ядро вызывается
как внешняя программа: `oldmap2vec <этап> WORKDIR` через subprocess.
Путь к исполняемому файлу — настройка плагина (ядро может стоять в отдельном
conda-окружении, чтобы не ломать Python QGIS).
"""

import shutil
import subprocess

from qgis.core import (
    QgsProcessingAlgorithm,
    QgsProcessingException,
    QgsProcessingParameterFile,
    QgsProcessingProvider,
)

STAGES = ["layout", "meta", "georef", "legend", "segment", "vectorize", "classify", "export", "qa"]


def oldmap2vec_exe():
    # TODO(chat-7): брать из настроек плагина
    exe = shutil.which("oldmap2vec")
    if not exe:
        raise QgsProcessingException("Не найден исполняемый файл oldmap2vec (pip install oldmap2vec)")
    return exe


class StageAlgorithm(QgsProcessingAlgorithm):
    WORKDIR = "WORKDIR"

    def __init__(self, stage):
        super().__init__()
        self.stage = stage

    def createInstance(self):  # noqa: N802
        return StageAlgorithm(self.stage)

    def name(self):
        return self.stage

    def displayName(self):  # noqa: N802
        return f"{STAGES.index(self.stage) + 1:02d}. {self.stage}"

    def initAlgorithm(self, config=None):  # noqa: N802
        self.addParameter(
            QgsProcessingParameterFile(self.WORKDIR, "Рабочий каталог листа", behavior=QgsProcessingParameterFile.Folder)
        )

    def processAlgorithm(self, parameters, context, feedback):  # noqa: N802
        workdir = self.parameterAsFile(parameters, self.WORKDIR, context)
        proc = subprocess.run([oldmap2vec_exe(), self.stage, workdir], capture_output=True, text=True)
        feedback.pushInfo(proc.stdout)
        if proc.returncode != 0:
            raise QgsProcessingException(proc.stderr or f"oldmap2vec {self.stage}: код {proc.returncode}")
        return {}


class Oldmap2VecProvider(QgsProcessingProvider):
    def loadAlgorithms(self):  # noqa: N802
        for s in STAGES:
            self.addAlgorithm(StageAlgorithm(s))

    def id(self):
        return "oldmap2vec"

    def name(self):
        return "oldmap2vec — старые карты"
