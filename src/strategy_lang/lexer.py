"""Hand-written tokenizer for the strategy language.

The lexer accepts plain ASCII only. Numbers are recognised with a strict
regular expression and converted with ``float()``; nothing in this package
hands user text to Python's ``eval``/``compile``/``ast`` machinery.
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass

from .errors import LexError, LimitExceeded, snippet
from .limits import (
    MAX_IDENT_LEN,
    MAX_NUMBER_CHARS,
    MAX_NUMERIC_LITERAL,
    MAX_SOURCE_CHARS,
    MAX_TOKENS,
)

KEYWORDS = frozenset({"let", "entry", "exit", "when", "and", "or", "not"})

NUMBER = "NUMBER"
IDENT = "IDENT"
KEYWORD = "KEYWORD"
OP = "OP"
LPAREN = "LPAREN"
RPAREN = "RPAREN"
COMMA = "COMMA"
EOF = "EOF"

_NUMBER_RE = re.compile(r"[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
_INT_RE = re.compile(r"[0-9]+")
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TWO_CHAR_OPS = frozenset({"<=", ">=", "==", "!="})
_ONE_CHAR_OPS = frozenset({"<", ">", "=", "+", "-", "*", "/"})

_CHAR_HINTS = {
    "'": "string literals are not supported",
    '"': "string literals are not supported",
    "`": "string literals are not supported",
    ";": "semicolons are not supported; write one statement per line",
    ".": "attribute access is not supported (numbers must start with a digit, e.g. 0.5)",
    "\\": "backslashes are not supported",
    "[": "indexing and lists are not supported",
    "]": "indexing and lists are not supported",
    "{": "braces are not supported",
    "}": "braces are not supported",
    ":": "':' is not supported",
    "&": "use 'and' instead of '&'",
    "|": "use 'or' instead of '|'",
    "!": "use 'not' instead of '!' ('!=' means not equal)",
    "%": "'%' is not supported",
    "@": "'@' is not supported",
    "$": "'$' is not supported",
    "?": "the ternary operator is not supported",
    "^": "'^' is not supported",
    "~": "use 'not' instead of '~'",
}


@dataclass(frozen=True)
class Token:
    kind: str
    text: str
    line: int
    col: int
    value: float | None = None


def _position(source: str, index: int) -> tuple[int, int]:
    line = source.count("\n", 0, index) + 1
    last_nl = source.rfind("\n", 0, index)
    return line, index - last_nl


def _check_characters(source: str) -> None:
    """Reject non-ASCII text and control characters with a precise position."""
    for i, ch in enumerate(source):
        code = ord(ch)
        if code > 127:
            line, col = _position(source, i)
            name = unicodedata.name(ch, "unnamed character")
            ascii_twin = unicodedata.normalize("NFKC", ch)
            hint = ""
            if ascii_twin.isascii() and ascii_twin != ch:
                hint = f" (looks like {ascii_twin!r})"
            elif unicodedata.category(ch).startswith("L"):
                hint = " (letters must be ASCII; this may be a look-alike character)"
            raise LexError(
                f"non-ASCII character U+{code:04X} {name}{hint} is not allowed; "
                "strategy source must be plain ASCII",
                line,
                col,
            )
        if (code < 32 and ch not in "\t\n\r") or code == 127:
            line, col = _position(source, i)
            raise LexError(f"control character U+{code:04X} is not allowed", line, col)


def tokenize(source: str) -> list[Token]:
    """Split ``source`` into tokens, ending with an ``EOF`` token."""
    if not isinstance(source, str):
        raise LexError("strategy source must be text")
    if len(source) > MAX_SOURCE_CHARS:
        raise LimitExceeded(
            f"program is {len(source)} characters long; the maximum is {MAX_SOURCE_CHARS}"
        )
    # Treat '\r\n' and a lone '\r' as line breaks, so a '#' comment always
    # ends at a visible line break and line numbers match what the user sees.
    source = source.replace("\r\n", "\n").replace("\r", "\n")
    _check_characters(source)

    tokens: list[Token] = []
    i = 0
    n = len(source)
    line = 1
    line_start = 0

    def add(tok: Token) -> None:
        tokens.append(tok)
        if len(tokens) > MAX_TOKENS:
            raise LimitExceeded(
                f"program has more than {MAX_TOKENS} tokens", tok.line, tok.col
            )

    while i < n:
        ch = source[i]
        col = i - line_start + 1

        if ch == "\n":
            i += 1
            line += 1
            line_start = i
            continue
        if ch in " \t\r":
            i += 1
            continue
        if ch == "#":
            nl = source.find("\n", i)
            i = n if nl == -1 else nl
            continue

        if ch.isdigit():
            m = _NUMBER_RE.match(source, i)
            assert m is not None
            text = m.group(0)
            end = m.end()
            if end < n and (source[end].isalnum() or source[end] in "_."):
                raise LexError(f"malformed number starting with {snippet(text)}", line, col)
            if len(text) > MAX_NUMBER_CHARS:
                raise LimitExceeded(
                    f"numeric literal is {len(text)} characters long; the maximum is "
                    f"{MAX_NUMBER_CHARS}",
                    line,
                    col,
                )
            value = float(text)
            if not math.isfinite(value) or abs(value) > MAX_NUMERIC_LITERAL:
                raise LimitExceeded(
                    f"numeric literal {snippet(text)} is out of range; the maximum absolute value is "
                    f"{MAX_NUMERIC_LITERAL:g}",
                    line,
                    col,
                )
            add(Token(NUMBER, text, line, col, value))
            i = end
            continue

        if ch.isalpha() or ch == "_":
            m = _IDENT_RE.match(source, i)
            assert m is not None
            text = m.group(0)
            if len(text) > MAX_IDENT_LEN:
                raise LimitExceeded(
                    f"identifier is {len(text)} characters long; the maximum is {MAX_IDENT_LEN}",
                    line,
                    col,
                )
            add(Token(KEYWORD if text in KEYWORDS else IDENT, text, line, col))
            i = m.end()
            continue

        two = source[i:i + 2]
        if two in _TWO_CHAR_OPS:
            add(Token(OP, two, line, col))
            i += 2
            continue
        if ch in _ONE_CHAR_OPS:
            add(Token(OP, ch, line, col))
            i += 1
            continue
        if ch == "(":
            add(Token(LPAREN, ch, line, col))
            i += 1
            continue
        if ch == ")":
            add(Token(RPAREN, ch, line, col))
            i += 1
            continue
        if ch == ",":
            add(Token(COMMA, ch, line, col))
            i += 1
            continue

        hint = _CHAR_HINTS.get(ch, "")
        raise LexError(f"unexpected character {ch!r}" + (f": {hint}" if hint else ""), line, col)

    tokens.append(Token(EOF, "", line, n - line_start + 1))
    return tokens


def is_int_literal(text: str) -> bool:
    return _INT_RE.fullmatch(text) is not None
