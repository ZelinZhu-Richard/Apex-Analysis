"""Tests for tools/check_no_dynamic_exec.py (a regression tripwire, not a proof)."""

import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import check_no_dynamic_exec as checker


def test_application_code_passes_and_allowlist_is_tight():
    files = checker.discover_app_files(ROOT)
    rels = {f.relative_to(ROOT).as_posix() for f in files}
    assert {"streamlit_app.py", "main.py", "src/utils.py", "src/strategy_lang/evaluator.py"} <= rels
    assert not any(r.startswith(("tests/", "tools/")) for r in rels)
    violations, n_files, used = checker.check_files(files, ROOT)
    assert n_files == len(files) > 25
    assert violations == [], "\n".join(str(v) for v in violations)
    assert checker.unused_allowlist(used) == []


def test_cli_exit_code_clean_repo(capsys):
    assert checker.main([]) == 0
    assert "0 dynamic-execution violations" in capsys.readouterr().out


def test_discovery_falls_back_to_directory_walk(tmp_path):
    # tmp_path is not a git repository, so git ls-files fails and the walk is used.
    (tmp_path / "app.py").write_text("x = 1\n")
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text("x = 1\n")
    for skipped in ("tests", "tools", "venv", ".git"):
        (tmp_path / skipped).mkdir()
        (tmp_path / skipped / "skip.py").write_text("exec('1')\n")
    found = sorted(p.relative_to(tmp_path).as_posix() for p in checker.discover_app_files(tmp_path))
    assert found == ["app.py", "pkg/mod.py"]


# Every spelling from the S1 review, plus close variants. Each must be flagged.
BYPASS_CORPUS = {
    # direct
    "exec_call": "exec('x = 1')",
    "eval_call": "eval('1 + 1')",
    "compile_call": "compile('1', 'f', 'eval')",
    "dunder_import": "__import__('os')",
    "breakpoint": "breakpoint()",
    "alias_eval": "f = eval",
    "class_named_exec": "class exec:\n    pass",
    "def_named_compile": "def compile(x):\n    return x",
    "arg_named_eval": "def f(eval=1):\n    return 1",
    "keyword_named_exec": "f(exec=1)",
    "import_alias_exec": "from os import system as exec",
    # builtins module and dunders
    "import_builtins": "import builtins",
    "builtins_attr": "builtins.exec('x')",
    "sys_modules_builtins": "getattr(sys.modules['builtins'], 'ex' + 'ec')('x')",
    "sys_modules_plain": "m = sys.modules",
    "from_sys_import_modules": "from sys import modules",
    "sys_dunder_builtins": "sys.__builtins__['eval']('x')",
    "os_dunder_builtins": "os.__builtins__['exec']('x')",
    "globals_builtins": "globals()['__builtins__']['eval']('x')",
    "builtins_subscript": "__builtins__['exec']('x')",
    "getattr_dunder_builtins": "getattr(__builtins__, 'eval')",
    "func_globals": "f.__globals__['os']",
    "func_code": "f.__code__",
    "module_dict": "os.__dict__['system']('x')",
    "subclasses": "().__class__.__bases__[0].__subclasses__()",
    "mro": "x.__class__.__mro__",
    # reflection with non-literal / forbidden names
    "getattr_nonliteral": "getattr(obj, name)",
    "getattr_concat_exec": "getattr(m, 'ex' + 'ec')",
    "getattr_join_eval": "getattr(m, ''.join(['ev', 'al']))",
    "getattr_fstring_eval": "getattr(m, f\"{'ev'}al\")",
    "getattr_dunder_literal": "getattr(x, '__class__')",
    "setattr_nonliteral": "setattr(obj, name, value)",
    "delattr_nonliteral": "delattr(obj, name)",
    "getattr_alias": "g = getattr",
    "globals_call": "globals()",
    "vars_call": "vars(obj)",
    "locals_call": "locals()",
    "string_eval_key": "table['eval']",
    "string_builtins_exec": "pkgutil.resolve_name('builtins:exec')",
    "string_resolve_only": "resolve('builtins:exec')",
    # expression evaluators
    "pd_eval": "pd.eval(x)",
    "df_eval": "df.eval(x)",
    "df_query": "df.query(x)",
    "query_alias": "q = df.query",
    "numexpr_evaluate": "numexpr.evaluate(x)",
    "import_numexpr": "import numexpr",
    "from_numexpr": "from numexpr import evaluate",
    # other execution modules
    "pdb_run": "import pdb\npdb.run(x)",
    "pdb_attr_only": "pdb.run(x)",
    "timeit_str": "import timeit\ntimeit.timeit(x)",
    "trace": "import trace",
    "pkgutil": "import pkgutil",
    "marshal": "import marshal\nmarshal.loads(b)",
    "runpy": "import runpy",
    "from_runpy": "from runpy import run_path",
    "code_module": "from code import InteractiveConsole",
    "codeop": "import codeop",
    "importlib": "import importlib",
    "importlib_util": "import importlib.util",
    "importlib_import_module": "importlib.import_module('os')",
    "from_importlib": "from importlib import import_module",
    "ctypes": "import ctypes",
    "types_function_type": "types.FunctionType(code, {})",
    "types_code_type": "types.CodeType(*args)",
    "from_types_function_type": "from types import FunctionType",
    "from_types_star": "from types import *",
    # commands and deserialization outside the pinned sites
    "subprocess_import": "import subprocess",
    "subprocess_run": "subprocess.run(cmd, shell=True)",
    "from_subprocess": "from subprocess import Popen",
    "os_system": "os.system(cmd)",
    "os_popen": "os.popen(cmd)",
    "os_execv": "os.execv('/bin/sh', [])",
    "os_spawnl": "os.spawnl(0, 'x')",
    "from_os_system": "from os import system",
    "pickle_import_new_file": "import pickle",
    "pickle_loads_new_file": "pickle.loads(data)",
}


@pytest.mark.parametrize("case", sorted(BYPASS_CORPUS))
def test_bypass_corpus_is_flagged(case):
    violations = checker.check_source(BYPASS_CORPUS[case], "src/new_module.py")
    assert violations, f"{case} was not flagged: {BYPASS_CORPUS[case]!r}"


def test_bypass_corpus_size():
    assert len(BYPASS_CORPUS) >= 70


ALLOWED_SNIPPETS = {
    "keras_compile_in_allowlisted_site": (
        "src/ml_models.py",
        "class LSTMPricePredictor:\n    def build_model(self, s):\n        model.compile(optimizer='adam')\n",
    ),
    "clear_screen": ("src/ui.py", "def _clear_screen():\n    os.system('clear')\n"),
    "setattr_update_user": (
        "src/auth.py",
        "class AuthManager:\n    def update_user(self, u, **kw):\n        setattr(u, k, v)\n",
    ),
    "pickle_cache_utils": (
        "src/utils.py",
        "import pickle\ndef cache_data():\n    pickle.dump(p, fh)\ndef load_cache():\n    pickle.load(fh)\n",
    ),
    "re_compile_anywhere": ("src/new_module.py", "import re\nPAT = re.compile('a+')\n"),
    "getattr_harmless_literal": ("src/new_module.py", "getattr(entry, 'title', 'No title')\n"),
    "attribute_named_like_but_not_forbidden": ("src/new_module.py", "x.evaluate_ops\nself.exec_count = 1\n"),
    "prose_strings_are_fine": ("src/new_module.py", "msg = 'never pass text to eval or exec'\n"),
    "compile_strategy_name": ("src/new_module.py", "from src.strategy_lang import compile_strategy\n"),
}


@pytest.mark.parametrize("case", sorted(ALLOWED_SNIPPETS))
def test_allowlisted_and_harmless_sites_are_not_flagged(case):
    path, source = ALLOWED_SNIPPETS[case]
    assert checker.check_source(source, path) == []


@pytest.mark.parametrize(
    "path,source",
    [
        # Same call, wrong function.
        ("src/ui.py", "def other():\n    os.system('clear')\n"),
        # Same call, wrong file.
        ("src/aggregator.py", "def _clear_screen():\n    os.system('clear')\n"),
        # One more occurrence than pinned.
        ("src/ui.py", "def _clear_screen():\n    os.system('clear')\n    os.system('clear')\n"),
        # Keras-style compile outside the pinned method.
        ("src/ml_models.py", "class TrendClassifier:\n    def build(self):\n        model.compile()\n"),
        # pickle in a function that is not pinned.
        ("src/utils.py", "import pickle\ndef new_loader():\n    pickle.loads(b)\n"),
    ],
)
def test_new_call_sites_fail_even_next_to_allowlisted_ones(path, source):
    assert checker.check_source(source, path)


def test_every_allowlist_entry_names_a_call_site():
    for (path, qualname, rule), limit in checker.ALLOWLIST.items():
        assert path.endswith(".py") and qualname and ":" in rule and limit >= 1


def test_checker_reports_position():
    (v,) = checker.check_source("x = 1\ny = eval('2')\n", "src/m.py")
    assert (v.line, v.col) == (2, 5)
    assert "eval" in v.message


def test_checker_on_explicit_paths(tmp_path):
    (tmp_path / "ok.py").write_text("print(1)\n")
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "bad.py").write_text("exec('1')\n")
    violations, n_files = checker.check_paths([tmp_path], tmp_path)
    assert n_files == 2
    assert [v.path for v in violations] == ["pkg/bad.py"]
    assert checker.main([str(tmp_path)]) == 1


def test_stale_allowlist_entries_are_reported():
    assert checker.unused_allowlist(Counter()) == sorted(checker.ALLOWLIST)


def test_unparseable_file_is_a_violation():
    assert checker.check_source("def (:\n", "src/broken.py")


def test_base_commit_exec_would_be_caught():
    snippet = (
        "def run_custom_backtest(code_str):\n"
        "    local_scope = {'pd': pd, 'np': np}\n"
        "    exec(code_str, globals(), local_scope)\n"
    )
    messages = [v.message for v in checker.check_source(snippet, "streamlit_app.py")]
    assert any("'exec'" in m for m in messages)
    assert any("globals" in m for m in messages)
