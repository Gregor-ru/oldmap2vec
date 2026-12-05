# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Гребенкин Егор Дмитриевич, Иванова Дарья Сергеевна and the oldmap2vec contributors
"""Командная строка: ``oldmap2vec <этап> WORKDIR``.

Каждый этап — отдельная команда; ``run`` прогоняет весь конвейер.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import typer

from . import __version__
from .pipeline import STAGE_NAMES, STAGES, StageNotImplemented, run_stage
from .workdir import WorkDir

app = typer.Typer(
    help="oldmap2vec — оцифровка сканов старых советских карт в векторные данные.",
    no_args_is_help=True,
    add_completion=False,
)
kb_app = typer.Typer(help="База знаний условных знаков.", no_args_is_help=True)
app.add_typer(kb_app, name="kb")

EXIT_NOT_IMPLEMENTED = 3


def _parse_opts(opts: Optional[List[str]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for o in opts or []:
        if "=" not in o:
            raise typer.BadParameter(f"--opt ожидает key=value, получено: {o}")
        k, v = o.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _run(name: str, workdir: Path, opts: Dict[str, Any]) -> None:
    try:
        run_stage(name, WorkDir(workdir), **opts)
    except StageNotImplemented as e:
        typer.secho(str(e), fg=typer.colors.YELLOW, err=True)
        raise typer.Exit(EXIT_NOT_IMPLEMENTED) from None
    except FileNotFoundError as e:
        hint = "" if "предыдущий этап" in str(e) else " — сначала выполните предыдущий этап конвейера"
        typer.secho(f"Ошибка: {e}{hint}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from None


@app.command()
def version() -> None:
    """Версия пакета."""
    typer.echo(__version__)


@app.command("stages")
def list_stages() -> None:
    """Список этапов конвейера по порядку."""
    for i, s in enumerate(STAGES):
        typer.echo(f"{i:>2}. {s.name:<10} [{s.owner}] {s.help}")


@app.command()
def ingest(
    scan: Path = typer.Argument(..., exists=True, dir_okay=False, help="Файл скана"),
    workdir: Path = typer.Argument(..., help="Рабочий каталог листа (будет создан)"),
) -> None:
    """Этап 0: скан → нормализованное изображение + sheet.json."""
    _run("ingest", workdir, {"scan": scan})


def _make_stage_command(name: str, help_text: str) -> None:
    def cmd(
        workdir: Path = typer.Argument(..., exists=True, file_okay=False, help="Рабочий каталог листа"),
        opt: Optional[List[str]] = typer.Option(None, "--opt", "-o", help="Параметр этапа key=value"),
    ) -> None:
        _run(name, workdir, _parse_opts(opt))

    cmd.__doc__ = help_text
    app.command(name)(cmd)


for _s in STAGES:
    if _s.name != "ingest":
        _make_stage_command(_s.name, _s.help)


@app.command("run")
def run_pipeline(
    scan: Path = typer.Argument(..., exists=True, dir_okay=False),
    workdir: Path = typer.Argument(...),
    start: str = typer.Option("ingest", "--from", help="С какого этапа"),
    stop: str = typer.Option("qa", "--to", help="По какой этап включительно"),
) -> None:
    """Весь конвейер: ingest → … → qa."""
    for name in (start, stop):
        if name not in STAGE_NAMES:
            raise typer.BadParameter(f"Неизвестный этап {name}")
    i, j = STAGE_NAMES.index(start), STAGE_NAMES.index(stop)
    for name in STAGE_NAMES[i : j + 1]:
        typer.echo(f"▶ {name}")
        _run(name, workdir, {"scan": scan} if name == "ingest" else {})


@app.command()
def gui(
    workspace: Optional[Path] = typer.Argument(None, help="Каталог с рабочими каталогами листов (по умолчанию ./work)"),
    port: int = typer.Option(8765, help="Порт локального сервера"),
    no_browser: bool = typer.Option(False, "--no-browser", help="Не открывать браузер"),
) -> None:
    """Визуальный интерфейс: импорт сканов, просмотр разметки, экспорт."""
    from .gui import default_workspace, serve

    try:
        serve(default_workspace(workspace), port=port, open_browser=not no_browser)
    except StageNotImplemented as e:
        typer.secho(str(e), fg=typer.colors.YELLOW, err=True)
        raise typer.Exit(EXIT_NOT_IMPLEMENTED) from None


@kb_app.command("list")
def kb_list(kb_root: Optional[Path] = typer.Option(None, help="Каталог kb/")) -> None:
    """Редакции условных знаков в базе знаний."""
    from .kb import list_editions

    for e in list_editions(kb_root):
        scales = ", ".join(f"1:{s}" for s in e.scales)
        typer.echo(f"{e.edition:<28} {e.map_type:<8} {e.valid_from}–{e.valid_to or '…'}  {scales}  ({len(e.symbols)} знаков)")


@kb_app.command("select")
def kb_select(
    map_type: str = typer.Argument(..., help="topo | landuse | soil"),
    scale: Optional[int] = typer.Option(None, help="Знаменатель масштаба, например 25000"),
    year: Optional[int] = typer.Option(None, help="Год издания"),
    kb_root: Optional[Path] = typer.Option(None),
) -> None:
    """Какая редакция будет выбрана для карты."""
    from .kb import select_edition

    e = select_edition(map_type, scale, year, kb_root)
    if e is None:
        typer.echo("Подходящей редакции нет — нужен выбор вручную или только легенда листа.")
        raise typer.Exit(1) from None
    typer.echo(f"{e.edition}: {e.title}")


if __name__ == "__main__":  # pragma: no cover
    app()
