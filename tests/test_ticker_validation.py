"""Regression tests: ticker symbols must never escape REPORTS_DIR."""

import builtins
import os

import pytest

from src import config, utils
from src.utils import (
    InvalidTickerError,
    cleanup_company_reports,
    get_company_dir,
    get_latest_report,
    save_dataframe,
    validate_ticker,
)

BAD_TICKERS = [
    "..", "../x", "/etc", "A/B", ".", "", "   ", "..\\x", "A\\B", "A..B", "...",
    "~", "~/x", "A B", "A\x00B", "\u0441LOSE", "AAAAAAAAAAAAAAAA", "^", "-A", "=X",
    "../../../../etc/passwd", "C:\\Windows", "A/../B",
]
GOOD_TICKERS = {
    "AAPL": "AAPL", "aapl": "AAPL", " msft ": "MSFT", "BRK.B": "BRK.B", "BRK-B": "BRK-B",
    "^GSPC": "^GSPC", "^gspc": "^GSPC", "EURUSD=X": "EURUSD=X", "GC=F": "GC=F",
    "7203.T": "7203.T", "A": "A", "ABCDEFGHIJKLMNO": "ABCDEFGHIJKLMNO",
}


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """REPORTS_DIR inside a sandbox with sentinel files around it."""
    reports = tmp_path / "reports"
    reports.mkdir()
    monkeypatch.setattr(config, "REPORTS_DIR", reports)
    monkeypatch.setattr(utils, "REPORTS_DIR", reports)
    sentinels = [
        tmp_path / "outside.txt",
        reports / "in_reports_root.txt",
        tmp_path / "x" / "sibling.txt",
        tmp_path / "B" / "b.txt",
    ]
    for s in sentinels:
        s.parent.mkdir(parents=True, exist_ok=True)
        s.write_text("keep")
    return reports, sentinels


def snapshot(root):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


@pytest.mark.parametrize("ticker", BAD_TICKERS)
def test_validate_rejects(ticker):
    with pytest.raises(InvalidTickerError):
        validate_ticker(ticker)


@pytest.mark.parametrize("ticker,expected", GOOD_TICKERS.items())
def test_validate_accepts(ticker, expected):
    assert validate_ticker(ticker) == expected


@pytest.mark.parametrize("ticker", [None, 123, b"AAPL", ["AAPL"]])
def test_validate_rejects_non_strings(ticker):
    with pytest.raises(InvalidTickerError):
        validate_ticker(ticker)


@pytest.mark.parametrize("ticker", BAD_TICKERS)
def test_cleanup_with_bad_ticker_deletes_nothing(sandbox, ticker, tmp_path):
    _reports, sentinels = sandbox
    before = snapshot(tmp_path)
    with pytest.raises(InvalidTickerError):
        cleanup_company_reports(ticker)
    assert snapshot(tmp_path) == before
    assert all(s.read_text() == "keep" for s in sentinels)


@pytest.mark.parametrize("fn", [get_company_dir, get_latest_report])
@pytest.mark.parametrize("ticker", ["..", "../x", "/etc", "A/B", "."])
def test_other_path_helpers_reject(sandbox, fn, ticker, tmp_path):
    before = snapshot(tmp_path)
    with pytest.raises(InvalidTickerError):
        fn(ticker)
    assert snapshot(tmp_path) == before


def test_save_dataframe_rejects_bad_ticker(sandbox, tmp_path):
    import pandas as pd

    before = snapshot(tmp_path)
    with pytest.raises(InvalidTickerError):
        save_dataframe(pd.DataFrame({"a": [1]}), "x", ticker="../x", optimize=False)
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("ticker", ["AAPL", "BRK.B", "^GSPC"])
def test_good_tickers_work_and_cleanup_stays_inside(sandbox, ticker):
    reports, sentinels = sandbox
    d = get_company_dir(ticker)
    assert d.parent == reports.resolve()
    assert d.name == ticker
    (d / "old.csv").write_text("x")
    (d / "old.png").write_text("x")
    cleanup_company_reports(ticker)
    assert list(d.iterdir()) == []
    assert all(s.read_text() == "keep" for s in sentinels)


def test_symlinked_company_dir_is_rejected(sandbox, tmp_path):
    reports, _sentinels = sandbox
    target = tmp_path / "x"
    try:
        os.symlink(target, reports / "EVIL", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not available")
    with pytest.raises(InvalidTickerError):
        cleanup_company_reports("EVIL")
    assert (target / "sibling.txt").read_text() == "keep"


def test_analysis_pipeline_rejects_bad_ticker_before_network(monkeypatch):
    from src import aggregator

    def no_network(*a, **k):
        raise AssertionError("network fetch attempted for an invalid ticker")

    monkeypatch.setattr(aggregator, "fetch_stock_data", no_network)
    with pytest.raises(InvalidTickerError):
        aggregator._analyze_single_ticker("../x")
    out = aggregator.aggregate_analysis(["../x"])
    assert "Invalid ticker" in out["../X"]["error"]


def test_cli_rejects_bad_tickers(monkeypatch, capsys):
    from src import ui

    inputs = iter(["../x, /etc, A/B", "..", "quit"])
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(inputs))
    monkeypatch.setattr(ui, "_clear_screen", lambda: None)

    def forbidden(*a, **k):
        raise AssertionError("called with invalid input")

    monkeypatch.setattr(ui, "cleanup_company_reports", forbidden)
    monkeypatch.setattr(ui, "aggregate_analysis", forbidden)
    ui.run_cli()
    out = capsys.readouterr().out
    assert out.count("Invalid ticker") == 4


def test_cli_passes_only_valid_tickers(monkeypatch):
    from src import ui

    inputs = iter(["aapl, ../x, aapl", "quit"])
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(inputs))
    monkeypatch.setattr(ui, "_clear_screen", lambda: None)
    cleaned, analysed = [], []
    monkeypatch.setattr(ui, "cleanup_company_reports", cleaned.append)
    monkeypatch.setattr(ui, "aggregate_analysis", lambda t: analysed.append(t) or {})
    monkeypatch.setattr(ui, "generate_report", lambda *a: None)
    monkeypatch.setattr(ui, "_print_ticker_summary", lambda *a: None)
    ui.run_cli()
    assert cleaned == ["AAPL"]
    assert analysed == [["AAPL"]]
