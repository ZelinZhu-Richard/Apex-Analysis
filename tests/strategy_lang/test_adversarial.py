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
