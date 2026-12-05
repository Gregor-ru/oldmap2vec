# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""Визуальный интерфейс (ответственный: chat-7). Запуск: ``oldmap2vec gui``.

Архитектура: локальный веб-сервер (FastAPI + uvicorn, extras ``[gui]``) и
одностраничный интерфейс в браузере (``gui/static/``, без сборки: HTML + JS,
Leaflet). Команда сама открывает браузер на http://127.0.0.1:<port>.
Работает офлайн; данные не уходят с компьютера.

Экраны:

1. **Импорт.** Перетаскивание одного или нескольких сканов (TIFF/JPEG/PNG; позже PDF).
   Для каждого создаётся рабочий каталог (этап ingest), список листов с их статусом.
2. **Обработка.** Кнопка «Обработать автоматически» (весь конвейер) и прогресс по
   этапам (pipeline.stage_status). Ошибки этапа видны прямо на листе.
3. **Просмотр разметки.** Превью скана (00_ingest/preview.jpg, Leaflet CRS.Simple)
   с переключаемыми слоями: рамка и легенда (layout.json), области по классам
   (areas/lines/points из raw.gpkg/result.gpkg, раскраска по src_class),
   подписи OCR. Клик по объекту: класс, уверенность, источник класса.
   Если лист привязан — вкладка «На карте» с подложкой OSM.
4. **Проверка (минимум).** Поменять класс объекта или пометить «проверено»;
   поправить год/масштаб/тип карты (meta overrides) и перезапустить с этапа.
   Добавить 3+ опорные точки «скан ↔ карта», если автопривязка не удалась.
5. **Экспорт.** Множественный выбор форматов (чекбоксы из export.FORMATS),
   кодировка, CRS вывода → zip для скачивания + QA-отчёт.

API (черновик, уточняет chat-7 вместе с оркестратором):
``POST /api/sheets`` (загрузка) · ``GET /api/sheets`` · ``POST /api/sheets/{id}/run``
· ``GET /api/sheets/{id}/status`` · ``GET /api/sheets/{id}/preview`` ·
``GET /api/sheets/{id}/layers/{layer}.geojson`` (в пикселях превью) ·
``PATCH /api/sheets/{id}/features/{fid}`` · ``POST /api/sheets/{id}/export``.

Обработка тяжёлая — запускать этапы в фоновом потоке/процессе, статус опрашивать.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional


def serve(workspace: Path, host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    from ..pipeline import StageNotImplemented

    raise StageNotImplemented("Визуальный интерфейс пока не реализован (ответственный: chat-7).")


def default_workspace(path: Optional[Path] = None) -> Path:
    return Path(path) if path else Path.cwd() / "work"
