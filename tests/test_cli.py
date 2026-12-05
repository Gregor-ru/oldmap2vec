# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
from typer.testing import CliRunner

from oldmap2vec.cli import EXIT_NOT_IMPLEMENTED, app
from oldmap2vec.pipeline import STAGE_NAMES

runner = CliRunner()


def test_help_lists_all_stages():
    res = runner.invoke(app, ["--help"])
    assert res.exit_code == 0
    for name in STAGE_NAMES + ["run", "kb", "gui"]:
        assert name in res.output


def test_stage_without_inputs_fails_clearly(tmp_path):
    res = runner.invoke(app, ["layout", str(tmp_path)])
    assert res.exit_code == 1
    assert "предыдущий этап" in res.output


def test_bad_opt(tmp_path):
    res = runner.invoke(app, ["layout", str(tmp_path), "--opt", "novalue"])
    assert res.exit_code != 0


def test_kb_select_cli():
    res = runner.invoke(app, ["kb", "select", "landuse", "--scale", "10000", "--year", "1985"])
    assert res.exit_code == 0, res.output
    assert "landuse_1980" in res.output


def test_gui_stub(tmp_path):
    res = runner.invoke(app, ["gui", str(tmp_path), "--no-browser"])
    assert res.exit_code == EXIT_NOT_IMPLEMENTED
