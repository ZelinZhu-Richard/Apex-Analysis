#!/usr/bin/env python3
"""AST-based guard against dynamic code execution in application code.

Usage (from the repository root)::

    python tools/check_no_dynamic_exec.py            # scan the default app paths
    python tools/check_no_dynamic_exec.py FILE_OR_DIR ...

Exit status is 0 when no violations are found and 1 otherwise.

The check parses every file with :mod:`ast` (it never imports or runs the code)
and reports:

* any reference to the bare names ``exec``, ``eval``, ``compile``,
  ``__import__`` or ``__builtins__`` (calls, aliases such as ``e = eval``, and
  definitions that would shadow them all count);
* any attribute access on the names ``builtins`` / ``__builtins__``
  (``builtins.exec``, ``builtins.eval`` ...);
* ``importlib.import_module`` (and any other ``importlib.*`` attribute);
* importing ``runpy``, ``code``, ``codeop``, ``importlib`` or ``builtins``
  (``import x``, ``import x.y`` and ``from x import y``).

Attribute calls on other objects are allowed, so ``model.compile(...)`` (Keras)
and ``re.compile(...)`` do not trigger it.
"""

from __future__ import annotations

import ast
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TARGETS: Sequence[str] = ("streamlit_app.py", "main.py", "src")

FORBIDDEN_NAMES = frozenset({"exec", "eval", "compile", "__import__", "__builtins__"})
FORBIDDEN_ATTR_BASES = frozenset({"builtins", "__builtins__", "importlib"})
FORBIDDEN_MODULES = frozenset({"runpy", "code", "codeop", "importlib", "builtins"})


@dataclass(frozen=True)
class Violation:
    path: str
    line: int
    col: int
    message: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}:{self.col}: {self.message}"


class _Visitor(ast.NodeVisitor):
    def __init__(self, path: str) -> None:
        self.path = path
        self.violations: list[Violation] = []

    def _add(self, node: ast.AST, message: str) -> None:
        self.violations.append(
            Violation(self.path, getattr(node, "lineno", 0), getattr(node, "col_offset", 0) + 1, message)
        )

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in FORBIDDEN_NAMES:
            self._add(node, f"forbidden name '{node.id}'")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if isinstance(node.value, ast.Name) and node.value.id in FORBIDDEN_ATTR_BASES:
            self._add(node, f"forbidden attribute access '{node.value.id}.{node.attr}'")
            # Do not also report the base name for __builtins__.
            return
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if node.name in FORBIDDEN_NAMES:
            self._add(node, f"definition shadows forbidden name '{node.name}'")
        self.generic_visit(node)

    visit_AsyncFunctionDef = visit_FunctionDef  # type: ignore[assignment]

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root = alias.name.split(".")[0]
            if root in FORBIDDEN_MODULES:
                self._add(node, f"forbidden import '{alias.name}'")
            if alias.asname in FORBIDDEN_NAMES:
                self._add(node, f"import aliased to forbidden name '{alias.asname}'")

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = node.module or ""
        if node.level == 0 and module.split(".")[0] in FORBIDDEN_MODULES:
            self._add(node, f"forbidden import from '{module}'")
        for alias in node.names:
            bound = alias.asname or alias.name
            if bound in FORBIDDEN_NAMES:
                self._add(node, f"import binds forbidden name '{bound}'")


def check_source(source: str, path: str = "<string>") -> list[Violation]:
    """Return the violations found in a piece of Python source."""
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError as exc:
        return [Violation(path, exc.lineno or 0, exc.offset or 0, f"could not parse: {exc.msg}")]
    visitor = _Visitor(path)
    visitor.visit(tree)
    return visitor.violations


def iter_python_files(targets: Iterable[Path]) -> list[Path]:
    files: list[Path] = []
    for target in targets:
        if target.is_dir():
            files.extend(sorted(p for p in target.rglob("*.py") if "__pycache__" not in p.parts))
        elif target.suffix == ".py":
            files.append(target)
        else:
            raise FileNotFoundError(f"not a Python file or directory: {target}")
    return files


def check_paths(targets: Iterable[Path], root: Path = REPO_ROOT) -> tuple[list[Violation], int]:
    files = iter_python_files(targets)
    violations: list[Violation] = []
    for file in files:
        try:
            display = str(file.resolve().relative_to(root))
        except ValueError:
            display = file.name
        violations.extend(check_source(file.read_text(encoding="utf-8"), display))
    return violations, len(files)


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    targets = [Path(a) for a in args] if args else [REPO_ROOT / t for t in DEFAULT_TARGETS]
    missing = [t for t in targets if not t.exists()]
    if missing:
        for t in missing:
            print(f"error: target does not exist: {t.name}", file=sys.stderr)
        return 2
    violations, n_files = check_paths(targets)
    for v in violations:
        print(v)
    if violations:
        print(f"FAIL: {len(violations)} dynamic-execution violation(s) in {n_files} files")
        return 1
    print(f"OK: {n_files} files checked, 0 dynamic-execution violations")
    return 0


if __name__ == "__main__":
    sys.exit(main())
