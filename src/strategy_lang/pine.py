"""Translate a small PineScript subset into strategy-language source.

Supported, line by line:

* blank lines and ``//`` comments (whole-line or trailing), ``//@version=N``
* header lines ``study(...)``, ``strategy(...)``, ``indicator(...)`` whose
  arguments are string literals, numbers, names or ``key=value`` pairs of those
  (the header is dropped)
* assignments ``name = expression`` where the expression uses only price
  fields, numbers, earlier names, ``sma``/``ema``/``rsi``/``crossover``/
  ``crossunder`` (optionally with the v5 ``ta.`` prefix), arithmetic,
  comparisons, ``and``/``or``/``not`` and parentheses

Assignments to ``long``/``buy``-style names become ``entry when`` rules and
``short``/``sell``-style names become ``exit when`` rules; every other
assignment becomes a ``let``. Anything else raises :class:`UnsupportedPine`
with the line number. Nothing is passed through: the output is rebuilt from
validated tokens, and the result is then compiled under the normal language
limits.

Note: PineScript's ``rsi`` uses Wilder smoothing; the translated program uses
this language's ``rsi`` (simple moving averages, same as the built-in
strategies), so values can differ from TradingView.
"""

from __future__ import annotations

import re

from .ast import FIELDS
from .errors import LexError, LimitExceeded, UnsupportedPine, snippet
from .lexer import COMMA, IDENT, KEYWORD, LPAREN, NUMBER, OP, RPAREN, Token, tokenize
from .limits import MAX_IDENT_LEN, MAX_SOURCE_CHARS

PINE_FUNCTIONS = frozenset({"sma", "ema", "rsi", "crossover", "crossunder"})
ENTRY_NAMES = frozenset({
    "long", "longcondition", "long_condition", "buy", "buycondition", "buy_condition",
    "enterlong", "enter_long", "longentry", "long_entry", "golong", "go_long",
})
EXIT_NAMES = frozenset({
    "short", "shortcondition", "short_condition", "sell", "sellcondition", "sell_condition",
    "exitlong", "exit_long", "longexit", "long_exit", "goshort", "go_short",
})
_EXPR_KEYWORDS = frozenset({"and", "or", "not"})

_STR = r"""(?:"[^"\\\n]{0,200}"|'[^'\\\n]{0,200}')"""
_ATOM = rf"(?:{_STR}|[A-Za-z0-9_.]{{1,64}})"
_ARG = rf"(?:[A-Za-z_][A-Za-z0-9_]{{0,63}}\s*=\s*{_ATOM}|{_ATOM})"
_HEADER_RE = re.compile(
    rf"(?:study|strategy|indicator)\s*\(\s*(?:{_ARG}(?:\s*,\s*{_ARG})*)?\s*\)"
)
_ASSIGN_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)\s*(.*)")
_TA_PREFIX_RE = re.compile(r"\bta\.(sma|ema|rsi|crossover|crossunder)\b")
_DEFAULT_NAMES = ("long", "short")


def _strip_trailing_comment(line: str) -> str:
    # Assignments contain no string literals in the supported subset, so the
    # first '//' always starts a comment.
    idx = line.find("//")
    return line if idx == -1 else line[:idx]


def _is_unary_minus(tokens: list[Token], i: int) -> bool:
    tok = tokens[i]
    if tok.kind != OP or tok.text != "-":
        return False
    return i == 0 or tokens[i - 1].kind in (OP, LPAREN, COMMA, KEYWORD)


def _format(tokens: list[Token]) -> str:
    """Re-join validated tokens with conventional spacing."""
    parts: list[str] = []
    for i, tok in enumerate(tokens):
        if i == 0:
            parts.append(tok.text)
            continue
        prev = tokens[i - 1]
        tight = (
            tok.kind in (RPAREN, COMMA)
            or prev.kind == LPAREN
            or (tok.kind == LPAREN and prev.kind == IDENT)
            or _is_unary_minus(tokens, i - 1)
        )
        parts.append(tok.text if tight else " " + tok.text)
    return "".join(parts)


def _translate_expr(expr: str, lineno: int, col_offset: int, known: set[str]) -> str:
    expr = _TA_PREFIX_RE.sub(r"\1", expr)
    try:
        tokens = tokenize(expr)[:-1]  # drop EOF
    except (LexError, LimitExceeded) as exc:
        col = (exc.column or 1) + col_offset - 1 if exc.line == 1 else None
        raise UnsupportedPine(exc.message, lineno, col) from None
    if not tokens:
        raise UnsupportedPine("assignment has no value", lineno, col_offset)
    for i, tok in enumerate(tokens):
        col = tok.col + col_offset - 1
        if tok.kind == IDENT:
            is_call = i + 1 < len(tokens) and tokens[i + 1].kind == LPAREN
            if is_call:
                if tok.text not in PINE_FUNCTIONS:
                    raise UnsupportedPine(f"function {snippet(tok.text)} is not supported", lineno, col)
            elif tok.text not in FIELDS and tok.text not in known:
                raise UnsupportedPine(f"unknown name {snippet(tok.text)}", lineno, col)
        elif tok.kind == KEYWORD:
            if tok.text not in _EXPR_KEYWORDS:
                raise UnsupportedPine(f"{snippet(tok.text)} is not supported here", lineno, col)
        elif tok.kind == OP:
            if tok.text == "=":
                raise UnsupportedPine("'=' is not allowed inside an expression", lineno, col)
        elif tok.kind not in (NUMBER, LPAREN, RPAREN, COMMA):
            raise UnsupportedPine(f"unexpected {snippet(tok.text)}", lineno, col)
    return _format(tokens)


def translate_pine(source: str) -> str:
    """Return strategy-language source equivalent to ``source``.

    Raises :class:`UnsupportedPine` for anything outside the supported subset.
    """
    if not isinstance(source, str):
        raise UnsupportedPine("PineScript source must be text")
    if len(source) > MAX_SOURCE_CHARS:
        raise LimitExceeded(
            f"PineScript is {len(source)} characters long; the maximum is {MAX_SOURCE_CHARS}"
        )
    for i, ch in enumerate(source):
        code = ord(ch)
        if code > 127 or (code < 32 and ch not in "\t\n\r") or code == 127:
            line = source.count("\n", 0, i) + 1
            col = i - source.rfind("\n", 0, i)
            raise UnsupportedPine(
                f"character U+{code:04X} is not allowed; PineScript input must be plain ASCII",
                line,
                col,
            )

    out: list[str] = ["# translated from PineScript"]
    known: set[str] = set()
    has_rule = False
    lines = source.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    for lineno, raw in enumerate(lines, start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("//"):
            continue
        if _HEADER_RE.fullmatch(stripped) or _HEADER_RE.fullmatch(
            _strip_trailing_comment(stripped).rstrip()
        ):
            continue
        indent = len(raw) - len(raw.lstrip())
        statement = _strip_trailing_comment(stripped).rstrip()
        m = _ASSIGN_RE.fullmatch(statement)
        if not m:
            raise UnsupportedPine(
                "only comments, a study()/strategy()/indicator() header and "
                "'name = expression' assignments are supported",
                lineno,
                indent + 1,
            )
        name, expr = m.group(1), m.group(2)
        if len(name) > MAX_IDENT_LEN:
            raise UnsupportedPine(f"name {snippet(name)} is too long", lineno, indent + 1)
        lowered = name.lower()
        if name in FIELDS or name in PINE_FUNCTIONS or name in ("let", "entry", "exit", "when", "and", "or", "not"):
            raise UnsupportedPine(f"{snippet(name)} cannot be assigned", lineno, indent + 1)
        if name in known:
            raise UnsupportedPine(f"{snippet(name)} is assigned twice (reassignment is not supported)", lineno, indent + 1)
        translated = _translate_expr(expr, lineno, indent + m.start(2) + 1, known)
        out.append(f"let {name} = {translated}")
        known.add(name)
        if lowered in ENTRY_NAMES:
            out.append(f"entry when {name}")
            has_rule = True
        elif lowered in EXIT_NAMES:
            out.append(f"exit when {name}")
            has_rule = True

    if not has_rule:
        raise UnsupportedPine(
            "no entry/exit condition found; assign one to 'long' (buy) and/or 'short' (sell)",
            len(lines),
        )
    return "\n".join(out)
