"""Error hierarchy for the strategy language.

Every error raised while lexing, parsing, type-checking, compiling or
evaluating a user strategy is a :class:`StrategyError`. Errors tied to a place
in the source carry a 1-based ``line`` and ``column``. ``str(err)`` is a short,
user-facing message without a traceback, suitable for ``st.error``.
"""

from __future__ import annotations

MAX_SNIPPET_CHARS = 20


def snippet(text: str, limit: int = MAX_SNIPPET_CHARS) -> str:
    """Quote user-supplied text for an error message, capped at ``limit`` characters."""
    text = str(text)
    if len(text) > limit:
        return repr(text[:limit]) + "..."
    return repr(text)


class StrategyError(Exception):
    """Base class for all user-facing strategy errors."""

    kind = "Strategy error"

    def __init__(self, message: str, line: int | None = None, column: int | None = None) -> None:
        self.message = message
        self.line = line
        self.column = column
        super().__init__(self.__str__())

    def __str__(self) -> str:
        if self.line is not None and self.column is not None:
            return f"{self.kind} at line {self.line}, column {self.column}: {self.message}"
        if self.line is not None:
            return f"{self.kind} at line {self.line}: {self.message}"
        return f"{self.kind}: {self.message}"


class LexError(StrategyError):
    """The source contains a character or token that is not part of the language."""

    kind = "Syntax error"


class ParseError(StrategyError):
    """The tokens do not form a valid program (grammar, unknown names, ...)."""

    kind = "Syntax error"


class TypeError_(StrategyError):
    """An expression has the wrong type (number vs condition) or wrong arguments."""

    kind = "Type error"


class LimitExceeded(StrategyError):
    """A resource limit from :mod:`src.strategy_lang.limits` was exceeded."""

    kind = "Limit exceeded"


class DataError(StrategyError):
    """The price data handed to the evaluator is unusable (missing/non-numeric columns)."""

    kind = "Data error"


class UnsupportedPine(StrategyError):
    """A PineScript construct outside the supported subset."""

    kind = "Unsupported PineScript"
