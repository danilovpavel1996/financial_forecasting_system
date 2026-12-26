"""The live report must survive having no prices at all.

A fresh container has no price cache, so no week can be scored and the IC
table is an empty frame with no columns. That crashed the Railway run on
2026-12-25 with KeyError: 'date'.
"""
from src.live import report


def test_build_report_without_prices(monkeypatch):
    monkeypatch.setattr(report, "load_prices", lambda: {})
    rep = report.build_report()

    assert rep.signals, "precondition: the repo ships published signals"
    assert rep.ic.empty
    assert rep.stats["n_weeks"] == 0
    assert rep.stats["prices_through"] is None
    # Nothing scored means every signal is unscored, not none of them.
    assert rep.stats["unscored_signals"] == [s["date"] for s in rep.signals]
