"""Property-based fuzzing of the strategy language.

Property: for any input, ``compile_strategy`` + ``evaluate`` either returns a
pd.Series with the data's index and values in {-1, 0, 1}, or raises a
StrategyError subclass. No other exception, no forbidden audit event (exec,
compile, import, os.system, subprocess.Popen, open) and each example finishes
in under 2 s (bounded by the language limits, not by a timeout plugin).
"""

import string
import time

import numpy as np
import pandas as pd
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from src.strategy_lang import StrategyError, compile_strategy, evaluate, translate_pine
from src.strategy_lang.compiler import SIGNATURES
from tests.strategy_lang.helpers import FIRED, audit_armed, golden_ohlcv, warm_up

DF = golden_ohlcv()[47]
EXAMPLES = 2000
FUZZ_SETTINGS = settings(
    max_examples=EXAMPLES,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large, HealthCheck.filter_too_much],
)
COUNTS = {"random_text": 0, "token_soup": 0, "grammar": 0, "pine_text": 0}

warm_up()


def check(source, *, pine=False):
    fired_before = len(FIRED)
    t0 = time.perf_counter()
    try:
        with audit_armed():
            program = translate_pine(source) if pine else source
            out = evaluate(compile_strategy(program), DF)
    except StrategyError as exc:
        assert str(exc)
        out = None
    elapsed = time.perf_counter() - t0
    assert len(FIRED) == fired_before, FIRED[fired_before:]
    assert elapsed < 2.0, f"example took {elapsed:.2f}s"
    if out is not None:
        assert isinstance(out, pd.Series)
        assert out.index.equals(DF.index)
        assert set(np.unique(out.to_numpy())).issubset({-1, 0, 1})
    return out


# --- (a) random text ------------------------------------------------------------

@FUZZ_SETTINGS
@given(st.text(max_size=400))
def test_fuzz_random_text(source):
    COUNTS["random_text"] += 1
    check(source)


SOUP = [
    "let", "entry", "exit", "when", "and", "or", "not", "close", "open", "high", "low",
    "volume", "x", "y", "(", ")", ",", "=", "+", "-", "*", "/", "<", "<=", ">", ">=", "==",
    "!=", "0", "1", "2", "14", "20", "1000", "1001", "1e9", "1e10", "0.5", "\n", " ", "#",
    "'", ".", ";", "_", "\\", "\x00", "\u0441", *SIGNATURES,
]


@FUZZ_SETTINGS
@given(st.lists(st.sampled_from(SOUP), max_size=80).map(" ".join))
def test_fuzz_token_soup(source):
    COUNTS["token_soup"] += 1
    check(source)


@FUZZ_SETTINGS
@given(st.text(alphabet=string.printable, max_size=300))
def test_fuzz_random_pine_text(source):
    COUNTS["pine_text"] += 1
    check(source, pine=True)


# --- (b) grammar-shaped programs ---------------------------------------------------

FIELDS = st.sampled_from(["open", "high", "low", "close", "volume"])
BAD_WINDOWS = ["0", "1001", "2.5", "-3", "n", "close"]
BAD_NUMBERS = ["1e10", "-1e999"]


def rarely(good, bad, one_in=20):
    """Mostly ``good`` values, with roughly one bad value in ``one_in``.

    Hypothesis favours small integers, so the rare branch is the largest value.
    """
    return st.integers(0, one_in - 1).flatmap(lambda k: st.sampled_from(bad) if k == one_in - 1 else good)


WINDOWS = rarely(st.one_of(st.integers(1, 60), st.sampled_from([200, 999, 1000])).map(str), BAD_WINDOWS)
NUMBERS = rarely(
    st.one_of(
        st.integers(0, 200).map(str),
        st.floats(0, 1e3, allow_nan=False).map(lambda f: f"{f:.3f}"),
        st.sampled_from(["0", "1e9", "0.0"]),
    ),
    BAD_NUMBERS,
)


@st.composite
def programs(draw):
    num_names, bool_names = [], []

    def num_expr(depth):
        choices = ["field", "number"] + (["name"] if num_names else [])
        if depth > 0:
            choices += ["arith", "neg", "call", "call", "paren"]
        kind = draw(st.sampled_from(choices))
        if kind == "field":
            return draw(FIELDS)
        if kind == "number":
            return draw(NUMBERS)
        if kind == "name":
            return draw(st.sampled_from(num_names))
        if kind == "arith":
            op = draw(st.sampled_from(["+", "-", "*", "/"]))
            return f"{num_expr(depth - 1)} {op} {num_expr(depth - 1)}"
        if kind == "neg":
            return f"-{num_expr(depth - 1)}"
        if kind == "paren":
            return f"({num_expr(depth - 1)})"
        fn = draw(st.sampled_from(sorted(f for f, (_, t) in SIGNATURES.items() if t == "num")))
        params, _ = SIGNATURES[fn]
        args = []
        for p in params:
            if p == "series":
                args.append(num_expr(depth - 1))
            elif p == "window":
                args.append(draw(WINDOWS))
            else:
                args.append(draw(NUMBERS))
        if draw(st.integers(0, 30)) == 30:  # occasional arity error
            args.append("1")
        return f"{fn}({', '.join(args)})"

    def bool_expr(depth):
        kinds = ["cmp", "cmp", "cross"] + (["name"] if bool_names else [])
        if depth > 0:
            kinds += ["and", "or", "not", "paren"]
        kind = draw(st.sampled_from(kinds))
        if kind == "cmp":
            op = draw(st.sampled_from(["<", "<=", ">", ">=", "==", "!="]))
            return f"{num_expr(depth)} {op} {num_expr(depth)}"
        if kind == "cross":
            fn = draw(st.sampled_from(["crossover", "crossunder"]))
            return f"{fn}({num_expr(depth)}, {num_expr(depth)})"
        if kind == "name":
            return draw(st.sampled_from(bool_names))
        if kind == "not":
            return f"not {bool_expr(depth - 1)}"
        if kind == "paren":
            return f"({bool_expr(depth - 1)})"
        return f"{bool_expr(depth - 1)} {kind} {bool_expr(depth - 1)}"

    lines = []
    for i in range(draw(st.integers(0, 4))):
        name = f"v{i}"
        if draw(st.booleans()):
            lines.append(f"let {name} = {num_expr(2)}")
            num_names.append(name)
        else:
            lines.append(f"let {name} = {bool_expr(1)}")
            bool_names.append(name)
    for _ in range(draw(st.integers(1, 3))):
        kind = draw(st.sampled_from(["entry", "exit"]))
        cond = num_expr(1) if draw(st.integers(0, 15)) == 15 else bool_expr(2)  # occasional type error
        lines.append(f"{kind} when {cond}")
    return "\n".join(lines)


@FUZZ_SETTINGS
@given(programs())
def test_fuzz_grammar_shaped_programs(source):
    COUNTS["grammar"] += 1
    check(source)


def test_fuzz_example_counts():
    """Runs after the fuzz tests in this module; records how many examples ran."""
    ran = {k: v for k, v in COUNTS.items() if v}
    if not ran:
        import pytest

        pytest.skip("fuzz tests were not run in this session")
    print("hypothesis examples:", ran)
    for name, count in ran.items():
        assert count >= EXAMPLES, (name, count)


def test_grammar_generator_produces_mostly_valid_programs():
    # Guard against the grammar fuzzer degenerating into pure error paths.
    ok = []

    @settings(max_examples=300, deadline=None, derandomize=True, database=None)
    @given(programs())
    def inner(source):
        try:
            compile_strategy(source)
            ok.append(True)
        except StrategyError:
            ok.append(False)

    inner()
    valid = sum(ok)
    print(f"grammar fuzzer: {valid}/{len(ok)} generated programs compiled")
    assert valid >= len(ok) * 0.5, f"only {valid}/{len(ok)} generated programs compiled"
