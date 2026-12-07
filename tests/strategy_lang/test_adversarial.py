"""Run the adversarial corpus: every case must fail with its expected error class,
quickly, without firing any forbidden audit event."""

import time

import pytest

import src.strategy_lang as lang
from src.strategy_lang import StrategyError, compile_strategy, evaluate, translate_pine
from tests.strategy_lang.adversarial.corpus import CASES, PINE
from tests.strategy_lang.helpers import FIRED, audit_armed, golden_ohlcv, warm_up

DF = golden_ohlcv()[11]


@pytest.fixture(scope="module", autouse=True)
def _warm():
    warm_up()


def run_case(mode, source):
    if mode == PINE:
        source = translate_pine(source)
    return evaluate(compile_strategy(source), DF)


def test_corpus_is_large_and_ids_unique():
    ids = [c[0] for c in CASES]
    assert len(ids) == len(set(ids))
    assert len(CASES) >= 100


@pytest.mark.parametrize("case_id,mode,source,expected", CASES, ids=[c[0] for c in CASES])
def test_adversarial_case(case_id, mode, source, expected):
    expected_cls = getattr(lang, expected)
    fired_before = len(FIRED)
    t0 = time.perf_counter()
    with pytest.raises(StrategyError) as exc, audit_armed():
        run_case(mode, source)
    elapsed = time.perf_counter() - t0
    assert type(exc.value) is expected_cls, f"{case_id}: got {type(exc.value).__name__}: {exc.value}"
    assert len(FIRED) == fired_before
    assert elapsed < 2.0
    msg = str(exc.value)
    assert "Traceback" not in msg and len(msg) < 400
    if expected in ("LexError", "ParseError", "TypeError_", "UnsupportedPine"):
        assert exc.value.line is not None


def test_audit_hook_actually_fires():
    """Sanity check that the hook would catch a forbidden event."""
    import importlib.util  # noqa: F401  (ensure importlib is loaded before arming)

    before = len(FIRED)
    with pytest.raises(RuntimeError, match="forbidden audit event"), audit_armed():
        compile("1", "<test>", "eval")
    assert len(FIRED) == before + 1
    FIRED.pop()


# --- audit-hooked programs that compile AND evaluate (I5) ---------------------------

def _valid_programs():
    from src.strategy_lang import EXAMPLES
    from tests.strategy_lang.test_golden_equivalence import EQUIVALENTS

    programs = {f"example:{title}": src for title, src in EXAMPLES}
    programs.update({f"builtin:{name}": src for name, src in EQUIVALENTS.items()})
    programs["every_function"] = (
        "let a = sma(close, 3) + ema(close, 3) - rsi(close, 3) * atr(3) / highest(high, 3)\n"
        "let b = lowest(low, 3) + shift(close, 1) + macd_line(close, 2, 4)\n"
        "let c = macd_signal(close, 2, 4, 3) + macd_hist(close, 2, 4, 3)\n"
        "let d = bbands_upper(close, 3, 2) + bbands_mid(close, 3, 2) + bbands_lower(close, 3, 2)\n"
        "entry when crossover(a, b) or not crossunder(c, d) and -volume != 1\n"
        "exit when a <= b or c >= d or a == d or open < 1 or high > 1 or close / 0 > 1"
    )
    programs["pine_translated"] = translate_pine(
        "//@version=5\nstrategy('x', overlay=true)\nf = ta.ema(close, 12)\ns = ta.ema(close, 26)\n"
        "long = crossover(f, s)\nshort = crossunder(f, s)"
    )
    return programs


VALID_PROGRAMS = _valid_programs()


@pytest.mark.parametrize("name", sorted(VALID_PROGRAMS))
def test_valid_program_evaluates_under_audit_hook(name):
    fired_before = len(FIRED)
    with audit_armed():
        plan = compile_strategy(VALID_PROGRAMS[name])
        out = evaluate(plan, DF)
    assert len(FIRED) == fired_before, FIRED[fired_before:]
    assert out.index.equals(DF.index)
    assert set(out.unique()) <= {-1, 0, 1}


def test_valid_programs_produce_signals():
    # Make sure the hooked cases really exercise evaluation, not an early exit.
    nonzero = sum(int((evaluate(compile_strategy(src), DF) != 0).any()) for src in VALID_PROGRAMS.values())
    assert nonzero >= len(VALID_PROGRAMS) - 2
