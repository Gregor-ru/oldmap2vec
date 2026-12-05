# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""Этап «qa» (ответственный: chat-6).

QA-отчёт.

Вход:  все артефакты рабочего каталога
Выход: report.html

Превью листа с наложением результата, RMSE привязки, легенда и сопоставление
с KB, статистика по классам, список объектов needs_review.
"""

from __future__ import annotations

from typing import Any

from ..workdir import WorkDir


def run(wd: WorkDir, **opts: Any) -> None:
    from .report import build_report

    wd.report_html.parent.mkdir(parents=True, exist_ok=True)
    wd.report_html.write_text(build_report(wd), encoding="utf-8")
