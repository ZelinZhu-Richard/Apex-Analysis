"""Tests for tools/check_no_dynamic_exec.py and the app-wide no-exec guarantee."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import check_no_dynamic_exec as checker  # noqa: E402


def test_application_code_has_no_dynamic_execution():
    targets = [ROOT / t for t in checker.DEFAULT_TARGETS]
    violations, n_files = checker.check_paths(targets, ROOT)
    assert n_files > 10
    assert violations == [], "\n".join(str(v) for v in violations)


def test_cli_exit_code_clean_repo(capsys):
    assert checker.main([]) == 0
    assert "0 dynamic-execution violations" in capsys.readouterr().out


@pytest.mark.parametrize(
    "snippet",
    [
        "exec('x = 1')",
        "eval('1 + 1')",
        "compile('1', 'f', 'eval')",
        "__import__('os')",
        "f = eval",
        "builtins.exec('x')",
        "import builtins",
        "getattr(__builtins__, 'eval')",
        "__builtins__['exec']('x')",
        "importlib.import_module('os')",
        "import importlib",
        "import importlib.util",
        "from importlib import import_module",
        "import runpy",
        "from runpy import run_path",
        "import code",
        "from code import InteractiveConsole",
        "import codeop",
        "from os import system as exec",
        "def compile(x):\n    return x",
    ],
)
def test_checker_flags_dynamic_execution(snippet):
    assert checker.check_source(snippet, "snippet.py"), snippet


@pytest.mark.parametrize(
    "snippet",
    [
        "model.compile(optimizer='adam', loss='mse')",
        "import re\nre.compile('a+')",
        "x.eval()",
        "self.exec_count = 1",
        "import codecs",
        "from src.strategy_lang import compile_strategy",
        "evaluate = 1",
    ],
)
def test_checker_allows_attribute_calls_and_lookalikes(snippet):
    assert checker.check_source(snippet, "snippet.py") == []


def test_checker_reports_position():
    (v,) = checker.check_source("x = 1\ny = eval('2')\n", "snippet.py")
    assert (v.line, v.col) == (2, 5)
    assert "eval" in v.message


def test_checker_on_directory(tmp_path):
    (tmp_path / "ok.py").write_text("print(1)\n")
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "bad.py").write_text("exec('1')\n")
    violations, n_files = checker.check_paths([tmp_path], tmp_path)
    assert n_files == 2
    assert [v.path for v in violations] == [str(Path("pkg") / "bad.py")]
    assert checker.main([str(tmp_path)]) == 1


def test_unparseable_file_is_a_violation():
    assert checker.check_source("def (:\n", "broken.py")
