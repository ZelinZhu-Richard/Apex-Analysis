"""Lexer, parser and error-position tests for the strategy language."""

import pytest

from src.strategy_lang import (
    LexError,
    LimitExceeded,
    ParseError,
    StrategyError,
    TypeError_,
    compile_strategy,
    parse,
)
from src.strategy_lang import ast as A
from src.strategy_lang.lexer import EOF, IDENT, KEYWORD, NUMBER, OP, tokenize


def expr_of(source):
    """Parse 'entry when <source>' and return the condition AST."""
    (rule,) = parse(f"entry when {source}").statements
    return rule.condition


# --- lexer ------------------------------------------------------------------

def test_tokenize_kinds_and_positions():
    toks = tokenize("let x = sma(close, 20)\nentry when x >= 1.5")
    kinds = [(t.kind, t.text, t.line, t.col) for t in toks]
    assert kinds[0] == (KEYWORD, "let", 1, 1)
    assert kinds[1] == (IDENT, "x", 1, 5)
    assert kinds[2] == (OP, "=", 1, 7)
    assert (NUMBER, "20", 1, 20) in kinds
    assert (OP, ">=", 2, 14) in kinds
    assert kinds[-1][0] == EOF


@pytest.mark.parametrize("text,value", [("0", 0.0), ("20", 20.0), ("1.5", 1.5), ("2e3", 2000.0), ("1E-2", 0.01)])
def test_number_literals(text, value):
    (tok, _eof) = tokenize(text)
    assert tok.kind == NUMBER and tok.value == value


def test_comments_and_whitespace_are_ignored():
    toks = tokenize("# hello\n\tentry  when\r\nclose > 1 # trailing\n")
    assert [t.text for t in toks[:-1]] == ["entry", "when", "close", ">", "1"]


@pytest.mark.parametrize(
    "source,col",
    [
        ("entry when close > 'x'", 20),
        ("entry when close.x", 17),
        ("entry when close; 1", 17),
        ("entry when close \\ 1", 18),
        ("entry when close > 1.", 20),
        ("entry when close > 12abc", 20),
        ("entry when close > 1..2", 20),
        ("entry when close ! 1", 18),
        ("entry when [close]", 12),
    ],
)
def test_lex_error_positions(source, col):
    with pytest.raises(LexError) as exc:
        tokenize(source)
    assert (exc.value.line, exc.value.column) == (1, col)


def test_non_ascii_is_rejected_with_name():
    with pytest.raises(LexError) as exc:
        tokenize("entry when \u0441lose > 1")  # Cyrillic es
    assert "CYRILLIC SMALL LETTER ES" in str(exc.value)
    assert (exc.value.line, exc.value.column) == (1, 12)


def test_fullwidth_digit_is_rejected_with_ascii_hint():
    with pytest.raises(LexError) as exc:
        tokenize("entry when close > \uff11")
    assert "looks like '1'" in str(exc.value)


def test_control_character_is_rejected():
    with pytest.raises(LexError) as exc:
        tokenize("entry when close > 1\n\x00")
    assert (exc.value.line, exc.value.column) == (2, 1)


def test_non_string_source_is_rejected():
    with pytest.raises(LexError):
        tokenize(b"entry when close > 1")  # type: ignore[arg-type]


# --- parser: grammar and precedence ------------------------------------------

def test_precedence_multiplicative_over_additive():
    e = expr_of("close > 1 + 2 * 3")
    assert isinstance(e, A.Compare)
    add = e.right
    assert isinstance(add, A.BinOp) and add.op == "+"
    assert isinstance(add.right, A.BinOp) and add.right.op == "*"


def test_additive_is_left_associative():
    e = expr_of("close > 1 - 2 - 3")
    sub = e.right
    assert sub.op == "-" and isinstance(sub.left, A.BinOp) and sub.left.op == "-"
    assert sub.right.value == 3


def test_unary_minus_binds_tighter_than_multiplication():
    e = expr_of("-close * 2 > 1")
    mul = e.left
    assert isinstance(mul, A.BinOp) and mul.op == "*"
    assert isinstance(mul.left, A.Neg)


def test_and_binds_tighter_than_or_and_not_tighter_than_and():
    e = expr_of("close > 1 or not close > 2 and close > 3")
    assert isinstance(e, A.BoolOp) and e.op == "or"
    right = e.right
    assert isinstance(right, A.BoolOp) and right.op == "and"
    assert isinstance(right.left, A.Not)
    assert isinstance(right.left.operand, A.Compare)


def test_parentheses_override_precedence():
    e = expr_of("(close + 1) * 2 > 1")
    assert e.left.op == "*" and e.left.left.op == "+"


@pytest.mark.parametrize("op", ["<", "<=", ">", ">=", "==", "!="])
def test_every_comparison_operator_parses(op):
    e = expr_of(f"close {op} open")
    assert isinstance(e, A.Compare) and e.op == op


def test_let_and_rules():
    prog = parse("let a = close\nentry when a > 1\nexit when a < 1\nentry when a > 2")
    kinds = [type(s).__name__ for s in prog.statements]
    assert kinds == ["Let", "Rule", "Rule", "Rule"]
    assert prog.statements[1].kind == "entry" and prog.statements[2].kind == "exit"


def test_node_and_call_counts():
    prog = parse("entry when sma(close, 20) > 1")
    # Call, Field, Number(20), Number(1), Compare
    assert prog.node_count == 5
    assert prog.call_count == 1


def test_newlines_are_whitespace():
    assert parse("entry\nwhen\nclose\n>\n1").statements[0].kind == "entry"


# --- parse errors with positions ----------------------------------------------

@pytest.mark.parametrize(
    "source,line,col,fragment",
    [
        ("let a = close", 1, 14, "at least one"),
        ("x = close", 1, 1, "did you mean 'let x"),
        ("entry close > 1", 1, 7, "'when'"),
        ("entry when close > 1 and", 1, 25, "expected an expression"),
        ("entry when (close > 1", 1, 22, "')'"),
        ("entry when close > open > high", 1, 25, "chained"),
        ("entry when foo > 1", 1, 12, "unknown name 'foo'"),
        ("entry when foo(close) > 1", 1, 12, "unknown function 'foo'"),
        ("entry when close(1) > 1", 1, 12, "not a function"),
        ("entry when sma > 1", 1, 12, "must be called"),
        ("let close = 1\nentry when close > 1", 1, 5, "built-in name"),
        ("let a = 1\nlet a = 2\nentry when a > 1", 2, 5, "already defined"),
        ("let a = a\nentry when a > 1", 1, 9, "unknown name 'a'"),
        ("entry when let > 1", 1, 12, "keyword"),
        ("entry when close > 1\nexit when", 2, 10, "expected an expression"),
        ("let 1 = close", 1, 5, "expected a name"),
        ("entry when sma(close 20) > 1", 1, 22, "',' or ')'"),
    ],
)
def test_parse_error_positions(source, line, col, fragment):
    with pytest.raises(ParseError) as exc:
        parse(source)
    assert (exc.value.line, exc.value.column) == (line, col)
    assert fragment in str(exc.value)


# --- type errors with positions -------------------------------------------------

# Binary nodes (comparisons, arithmetic, and/or) are positioned at their operator.
@pytest.mark.parametrize(
    "source,line,col,fragment",
    [
        ("entry when close", 1, 12, "true/false condition"),
        ("entry when close and open > 1", 1, 12, "true/false condition"),
        ("entry when not close", 1, 16, "true/false condition"),
        ("entry when -(close > 1) > 1", 1, 20, "number series"),
        ("entry when (close > 1) + 1 > 0", 1, 19, "number series"),
        ("entry when (close > 1) < 1", 1, 19, "number series"),
        ("entry when sma(close > 1, 3) > 1", 1, 22, "series argument 1"),
        ("entry when crossover(close, open > 1)", 1, 34, "series argument 2"),
        ("let n = 5\nentry when sma(close, n) > 1", 2, 23, "whole-number literal"),
        ("entry when sma(close, 2.5) > 1", 1, 23, "whole-number literal"),
        ("entry when sma(close, 2e1) > 1", 1, 23, "whole-number literal"),
        ("entry when sma(close, -5) > 1", 1, 23, "whole-number literal"),
        ("entry when sma(close) > 1", 1, 12, "takes 2 argument"),
        ("entry when atr(close, 14) > 1", 1, 12, "takes 1 argument"),
        ("entry when bbands_upper(close, 20, close) > 1", 1, 36, "numeric literal"),
        ("let c = close > 1\nentry when c * 2 > 1", 2, 12, "number series"),
    ],
)
def test_type_error_positions(source, line, col, fragment):
    with pytest.raises(TypeError_) as exc:
        compile_strategy(source)
    assert (exc.value.line, exc.value.column) == (line, col)
    assert fragment in str(exc.value)


def test_limit_error_carries_position():
    with pytest.raises(LimitExceeded) as exc:
        compile_strategy("entry when\n  sma(close, 1001) > 1")
    assert (exc.value.line, exc.value.column) == (2, 14)


def test_error_hierarchy_and_message_format():
    for cls in (LexError, ParseError, TypeError_, LimitExceeded):
        assert issubclass(cls, StrategyError)
    err = ParseError("boom", 3, 7)
    assert str(err) == "Syntax error at line 3, column 7: boom"
    assert str(LimitExceeded("too big")) == "Limit exceeded: too big"
    assert "Traceback" not in str(err)


# --- line endings (I3) --------------------------------------------------------------

@pytest.mark.parametrize("nl", ["\n", "\r\n", "\r"])
def test_comment_ends_at_any_line_break(nl):
    source = f"entry when close > 1 # comment{nl}exit when close > 2"
    plan = compile_strategy(source)
    assert len(plan.entries) == 1 and len(plan.exits) == 1


@pytest.mark.parametrize("nl", ["\r\n", "\r"])
def test_line_numbers_count_cr_line_breaks(nl):
    with pytest.raises(ParseError) as exc:
        parse(f"entry when close > 1{nl}{nl}exit when foo > 1")
    assert (exc.value.line, exc.value.column) == (3, 11)
    with pytest.raises(LexError) as exc:
        tokenize(f"entry when close > 1{nl}с")
    assert (exc.value.line, exc.value.column) == (2, 1)


# --- echoed user text is capped (I4) -------------------------------------------------

LONG = "a" * 30


@pytest.mark.parametrize(
    "source,cls",
    [
        ("entry when close > " + "1" * 3000 + "x", LexError),          # malformed number
        ("entry when close > " + "1" * 31 + "x", LexError),
        ("entry when close > 1e" + "9" * 20, LimitExceeded),          # out-of-range literal
        (f"entry when {LONG} > 1", ParseError),                       # unknown name
        (f"entry when {LONG}(close) > 1", ParseError),                # unknown function
        (f"let {LONG} = 1\nlet {LONG} = 2\nentry when close > 1", ParseError),  # duplicate
        (f"entry when close > 1 {LONG}", ParseError),                 # unexpected token
        (f"{LONG} = close", ParseError),                              # did-you-mean hint
    ],
)
def test_error_messages_cap_echoed_input(source, cls):
    with pytest.raises(cls) as exc:
        compile_strategy(source)
    msg = str(exc.value)
    # No run of 21+ identical characters from the input is echoed back.
    assert "a" * 21 not in msg and "1" * 21 not in msg and "9" * 21 not in msg, msg
    assert len(msg) < 300


def test_pine_error_messages_cap_echoed_input():
    from src.strategy_lang import UnsupportedPine, translate_pine

    for source in (
        f"long = close > {LONG}",
        f"long = {LONG}(close)",
        "b" * 200 + " = close\nlong = close > 1",
        f"{LONG} = 1\n{LONG} = 2\nlong = close > 1",
        "long = close > " + "1" * 3000 + "x",
    ):
        with pytest.raises(UnsupportedPine) as exc:
            translate_pine(source)
        msg = str(exc.value)
        for ch in "ab1":
            assert ch * 21 not in msg, msg


def test_snippet_helper():
    from src.strategy_lang.errors import snippet

    assert snippet("abc") == "'abc'"
    assert snippet("x" * 50) == "'" + "x" * 20 + "'..."
