#!/usr/bin/env python3
"""AST-based tripwire against dynamic code execution in application code.

Usage (from the repository root)::

    python tools/check_no_dynamic_exec.py              # scan all application code
    python tools/check_no_dynamic_exec.py PATH ...     # scan specific files/directories

Exit status: 0 = no violations, 1 = violations found, 2 = bad arguments.

This is a *regression tripwire*, not a proof. It catches direct and common
indirect spellings of dynamic execution and reflection so they cannot creep
back in unnoticed. It cannot catch every possible spelling in a dynamic
language. The security guarantee for user strategies comes from the strategy
language itself, which has no path to Python objects (see
docs/security/S1-strategy-language.md).

Scope: every tracked (or untracked, non-ignored) ``*.py`` file in the
repository except ``tests/`` and ``tools/``. If git is unavailable, a directory
walk is used instead. Files are parsed with :mod:`ast` and never imported.

Rules (each finding has a rule key; see ALLOWLIST for pinned exceptions):

* Forbidden identifiers (FORBIDDEN_IDENTIFIERS) are flagged wherever they
  appear: as a name, an attribute, a def/class/argument/keyword/import alias,
  or inside a string constant (including constant concatenations such as
  ``'ex' + 'ec'``, ``''.join([...])`` and constant f-strings), e.g.
  ``x['eval']`` or ``'builtins:exec'``. Exception: ``re.compile``.
* Reflection is denied by default: ``getattr``/``setattr``/``delattr`` unless
  the attribute name is a harmless string literal; ``globals()``, ``vars()``,
  ``locals()`` and ``sys.modules`` always. Bare references (``g = getattr``)
  are flagged too.
* ``.query`` attribute access (pandas query strings are evaluated), anything on
  ``numexpr``, and ``types.FunctionType`` / ``CodeType`` / ``LambdaType``.
* Imports of FORBIDDEN_MODULES.
* ``pickle``, ``subprocess`` and ``os.system``/``os.popen``/``os.exec*``/
  ``os.spawn*`` are allowed only at the pinned sites in ALLOWLIST.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
EXCLUDED_TOP_DIRS = ("tests", "tools")
WALK_SKIP_DIRS = {".git", "__pycache__", "venv", ".venv", "env", "node_modules", "site-packages", "build", "dist"}

FORBIDDEN_IDENTIFIERS = frozenset({
    "exec", "eval", "compile", "__import__", "breakpoint",
    "__builtins__", "__globals__", "__code__", "__dict__",
    "__subclasses__", "__bases__", "__mro__",
})
# Module names that are suspicious when they show up inside string constants
# (e.g. sys.modules['builtins'], pkgutil.resolve_name('builtins:exec')).
FORBIDDEN_STRING_MODULES = frozenset({
    "builtins", "importlib", "runpy", "codeop", "ctypes", "marshal", "numexpr", "pkgutil",
})
FORBIDDEN_MODULES = frozenset({
    "builtins", "importlib", "runpy", "code", "codeop", "pdb", "timeit", "trace",
    "pkgutil", "numexpr", "marshal", "ctypes",
})
PINNED_MODULES = frozenset({"pickle", "subprocess"})
REFLECTION_ATTR_CALLS = frozenset({"getattr", "setattr", "delattr"})
REFLECTION_SCOPE_CALLS = frozenset({"globals", "vars", "locals"})
FORBIDDEN_TYPES_ATTRS = frozenset({"FunctionType", "CodeType", "LambdaType"})
OS_EXEC_ATTRS = frozenset({"system", "popen", "posix_spawn", "posix_spawnp", "startfile"})

# Pinned exceptions: (repo-relative file, enclosing qualified name, rule) -> the
# maximum number of occurrences. A new call site (another function, another
# file, or one more occurrence in the same function) is flagged.
ALLOWLIST = {
    # Keras: model.compile(optimizer=..., loss=...) compiles a neural network, not code.
    ("src/ml_models.py", "LSTMPricePredictor.build_model", "attr:compile"): 1,
    # AuthManager.update_user: setattr(user, key, value) only for keys that hasattr() confirms.
    ("src/auth.py", "AuthManager.update_user", "call:setattr"): 1,
    # CLI screen clear with a constant command ("cls" / "clear").
    ("src/ui.py", "_clear_screen", "call:os.system"): 1,
    # Local disk cache (pre-existing; reads only files the app wrote itself).
    ("src/utils.py", "<module>", "import:pickle"): 1,
    ("src/utils.py", "cache_data", "attr:pickle.dump"): 1,
    ("src/utils.py", "load_cache", "attr:pickle.load"): 1,
    # Redis / file cache (pre-existing).
    ("src/cache_manager.py", "<module>", "import:pickle"): 1,
    ("src/cache_manager.py", "CacheManager._serialize", "attr:pickle.dumps"): 1,
    ("src/cache_manager.py", "CacheManager._deserialize", "attr:pickle.loads"): 1,
    ("src/cache_manager.py", "CacheManager.get", "attr:pickle.load"): 1,
    ("src/cache_manager.py", "CacheManager.set", "attr:pickle.dump"): 1,
}

_SPLIT_RE = re.compile(r"[^A-Za-z0-9_]+")


@dataclass(frozen=True)
class Violation:
    path: str
    line: int
    col: int
    message: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}:{self.col}: {self.message}"


def _const_str(node: ast.AST) -> str | None:
    """Statically fold a string built only from constants, else None."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mod)):
        left, right = _const_str(node.left), _const_str(node.right)
        if isinstance(node.op, ast.Add) and left is not None and right is not None:
            return left + right
        return None
    if isinstance(node, ast.JoinedStr):
        parts = []
        for value in node.values:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                parts.append(value.value)
            elif isinstance(value, ast.FormattedValue):
                inner = _const_str(value.value)
                if inner is None:
                    return None
                parts.append(inner)
            else:
                return None
        return "".join(parts)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "join"
        and len(node.args) == 1
        and isinstance(node.args[0], (ast.List, ast.Tuple))
    ):
        sep = _const_str(node.func.value)
        items = [_const_str(e) for e in node.args[0].elts]
        if sep is not None and all(i is not None for i in items):
            return sep.join(i for i in items if i is not None)
    return None


def _suspicious_string(value: str) -> str | None:
    """Return the forbidden component of an identifier-like string, if any."""
    if not value or len(value) > 200 or any(ch.isspace() for ch in value):
        return None  # prose, docstrings and messages are not identifier-like
    for part in _SPLIT_RE.split(value):
        if part in FORBIDDEN_IDENTIFIERS or part in FORBIDDEN_STRING_MODULES:
            return part
    return None


def _is_harmless_attr_literal(node: ast.AST) -> bool:
    value = _const_str(node)
    return (
        value is not None
        and value.isidentifier()
        and not value.startswith("__")
        and _suspicious_string(value) is None
    )


class _Visitor(ast.NodeVisitor):
    def __init__(self, path: str) -> None:
        self.path = path
        self.scope: list[str] = []
        self.violations: list[Violation] = []
        self.allow_used: Counter = Counter()
        self._folded: set[int] = set()

    # -- reporting -----------------------------------------------------------
    @property
    def qualname(self) -> str:
        return ".".join(self.scope) if self.scope else "<module>"

    def _violation(self, node: ast.AST, message: str) -> None:
        self.violations.append(
            Violation(self.path, getattr(node, "lineno", 0), getattr(node, "col_offset", 0) + 1, message)
        )

    def _pinned(self, node: ast.AST, rule: str, message: str) -> None:
        """Report unless this (file, function, rule) is in the allowlist with budget left."""
        key = (self.path, self.qualname, rule)
        limit = ALLOWLIST.get(key, 0)
        if self.allow_used[key] < limit:
            self.allow_used[key] += 1
            return
        self._violation(node, f"{message} [{rule} in {self.qualname}]")

    def _ident(self, node: ast.AST, name: str | None, what: str) -> None:
        if name in FORBIDDEN_IDENTIFIERS:
            self._violation(node, f"forbidden identifier '{name}' ({what})")

    # -- scopes --------------------------------------------------------------
    def _visit_scope(self, node, kind: str) -> None:
        self._ident(node, node.name, f"{kind} name")
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_scope(node, "def")

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_scope(node, "def")

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._visit_scope(node, "class")

    def visit_arg(self, node: ast.arg) -> None:
        self._ident(node, node.arg, "argument name")
        self.generic_visit(node)

    def visit_keyword(self, node: ast.keyword) -> None:
        self._ident(node, node.arg, "keyword argument")
        self.generic_visit(node)

    def visit_Global(self, node: ast.Global) -> None:
        for name in node.names:
            self._ident(node, name, "global name")

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        for name in node.names:
            self._ident(node, name, "nonlocal name")

    # -- names, attributes, strings ------------------------------------------
    def visit_Name(self, node: ast.Name) -> None:
        self._ident(node, node.id, "name")
        if node.id in REFLECTION_ATTR_CALLS | REFLECTION_SCOPE_CALLS:
            # Calls are handled in visit_Call; any other reference is an alias.
            self._violation(node, f"reference to reflective builtin '{node.id}'")

    def visit_Attribute(self, node: ast.Attribute) -> None:
        base = node.value.id if isinstance(node.value, ast.Name) else None
        attr = node.attr
        if attr in FORBIDDEN_IDENTIFIERS:
            if attr == "compile" and base == "re":
                pass  # regular-expression compilation
            elif attr == "compile":
                self._pinned(node, "attr:compile", "attribute '.compile'")
            else:
                self._violation(node, f"forbidden identifier '{attr}' (attribute)")
        if attr == "query":
            self._violation(node, "'.query' evaluates expression strings")
        if attr in FORBIDDEN_TYPES_ATTRS:
            self._violation(node, f"code-object constructor '{attr}'")
        if base == "numexpr":
            self._violation(node, f"'numexpr.{attr}' evaluates expression strings")
        if base == "sys" and attr == "modules":
            self._pinned(node, "attr:sys.modules", "'sys.modules' access")
        if base in PINNED_MODULES:
            self._pinned(node, f"attr:{base}.{attr}", f"'{base}.{attr}'")
        if base == "os" and (attr in OS_EXEC_ATTRS or attr.startswith(("exec", "spawn"))):
            self._pinned(node, f"call:os.{attr}", f"'os.{attr}' runs commands")
        if base in FORBIDDEN_MODULES:
            self._violation(node, f"use of forbidden module '{base}.{attr}'")
        self.generic_visit(node)

    def _check_string(self, node: ast.AST) -> None:
        if id(node) in self._folded:
            return
        value = _const_str(node)
        if value is None:
            return
        for sub in ast.walk(node):
            self._folded.add(id(sub))
        hit = _suspicious_string(value)
        if hit is not None:
            self._violation(node, f"string constant contains forbidden identifier '{hit}'")

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str):
            self._check_string(node)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        self._check_string(node)
        self.generic_visit(node)

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        self._check_string(node)
        self.generic_visit(node)

    # -- calls ---------------------------------------------------------------
    def visit_Call(self, node: ast.Call) -> None:
        self._check_string(node)
        func = node.func
        if isinstance(func, ast.Name) and func.id in REFLECTION_ATTR_CALLS:
            if len(node.args) >= 2 and _is_harmless_attr_literal(node.args[1]):
                pass
            else:
                self._pinned(node, f"call:{func.id}", f"'{func.id}' with a non-literal or forbidden attribute")
            for child in [*node.args, *node.keywords]:
                self.visit(child)
            return
        if isinstance(func, ast.Name) and func.id in REFLECTION_SCOPE_CALLS:
            self._pinned(node, f"call:{func.id}", f"'{func.id}()' exposes namespaces")
            for child in [*node.args, *node.keywords]:
                self.visit(child)
            return
        self.generic_visit(node)

    # -- imports -------------------------------------------------------------
    def _check_module(self, node: ast.AST, module: str, names: Sequence[ast.alias]) -> None:
        root = module.split(".")[0]
        if root in FORBIDDEN_MODULES:
            self._violation(node, f"forbidden import of '{module}'")
        if root in PINNED_MODULES:
            self._pinned(node, f"import:{root}", f"import of '{module}'")
        if root == "types":
            for alias in names:
                if alias.name in FORBIDDEN_TYPES_ATTRS or alias.name == "*":
                    self._violation(node, f"import of code-object constructor 'types.{alias.name}'")
        if root == "os":
            for alias in names:
                if alias.name in OS_EXEC_ATTRS or alias.name.startswith(("exec", "spawn")) or alias.name == "*":
                    self._pinned(node, f"call:os.{alias.name}", f"import of 'os.{alias.name}'")
        if root == "sys":
            for alias in names:
                if alias.name in ("modules", "*"):
                    self._pinned(node, "attr:sys.modules", "import of 'sys.modules'")
        for alias in names:
            self._ident(node, alias.name, "imported name")
            self._ident(node, alias.asname, "import alias")

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._check_module(node, alias.name, [])
            self._ident(node, alias.asname, "import alias")

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level == 0 and node.module:
            self._check_module(node, node.module, node.names)
        else:
            for alias in node.names:
                self._ident(node, alias.name, "imported name")
                self._ident(node, alias.asname, "import alias")


def check_source(source: str, path: str = "<string>", allow_used: Counter | None = None) -> list[Violation]:
    """Return the violations in ``source``; ``path`` is the repo-relative path used for the allowlist."""
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError as exc:
        return [Violation(path, exc.lineno or 0, exc.offset or 0, f"could not parse: {exc.msg}")]
    visitor = _Visitor(path)
    visitor.visit(tree)
    if allow_used is not None:
        allow_used.update(visitor.allow_used)
    return visitor.violations


def _is_app_path(rel: str) -> bool:
    parts = Path(rel).parts
    return bool(parts) and parts[0] not in EXCLUDED_TOP_DIRS and rel.endswith(".py")


def discover_app_files(root: Path = REPO_ROOT) -> list[Path]:
    """All application .py files: tracked + untracked-not-ignored, minus tests/ and tools/."""
    try:
        out = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", "*.py"],
            cwd=root, capture_output=True, check=True, timeout=60,
        ).stdout.decode("utf-8", "surrogateescape")
        rels = sorted({r for r in out.split("\0") if r})
    except (OSError, subprocess.SubprocessError):
        rels = []
        for p in root.rglob("*.py"):
            rel = p.relative_to(root)
            if not WALK_SKIP_DIRS.intersection(rel.parts):
                rels.append(rel.as_posix())
        rels.sort()
    return [root / r for r in rels if _is_app_path(r) and (root / r).is_file()]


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


def _display(file: Path, root: Path) -> str:
    try:
        return file.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return file.name


def check_files(files: Iterable[Path], root: Path = REPO_ROOT) -> tuple[list[Violation], int, Counter]:
    violations: list[Violation] = []
    used: Counter = Counter()
    count = 0
    for file in files:
        count += 1
        violations.extend(check_source(file.read_text(encoding="utf-8"), _display(file, root), used))
    return violations, count, used


def check_paths(targets: Iterable[Path], root: Path = REPO_ROOT) -> tuple[list[Violation], int]:
    violations, count, _ = check_files(iter_python_files(targets), root)
    return violations, count


def unused_allowlist(used: Counter) -> list[tuple]:
    """Allowlist entries whose budget is not fully used (the allowlist must stay tight)."""
    return sorted(key for key, limit in ALLOWLIST.items() if used[key] != limit)


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args:
        targets = [Path(a) for a in args]
        missing = [t for t in targets if not t.exists()]
        if missing:
            for t in missing:
                print(f"error: target does not exist: {t.name}", file=sys.stderr)
            return 2
        violations, n_files = check_paths(targets)
        stale: list[tuple] = []
    else:
        violations, n_files, used = check_files(discover_app_files())
        stale = unused_allowlist(used)
    for v in violations:
        print(v)
    for key in stale:
        print(f"stale allowlist entry (site no longer matches): {key}")
    if violations or stale:
        print(f"FAIL: {len(violations)} violation(s), {len(stale)} stale allowlist entr(y/ies) in {n_files} files")
        return 1
    print(f"OK: {n_files} files checked, 0 dynamic-execution violations")
    return 0


if __name__ == "__main__":
    sys.exit(main())
