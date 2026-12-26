"""Shared data layer for the live forex report.

One source of truth for the live-trading numbers, consumed by both
``scripts/live_report.py`` (writes the markdown report) and ``app.py`` (the
Streamlit dashboard). No Streamlit or printing here — pure data.

What it answers, and why these metrics:
  1. Weekly cross-sectional rank IC — Spearman(predicted, realized h-day
     forward log return) across all 15 pairs each week. With ~10 weeks of
     live data this is the ONLY metric with real statistical power: each
     week contributes 15 cross-sectional points, where portfolio PnL
     contributes one noisy number.
  2. Execution fidelity — reconstructs the MT5 position book at the end of
     each signal day from trade history and diffs it against the signal.
  3. PnL — realized (closed trades) split per demo account, floating P&L
     from the account snapshot, and the paper equivalent of the signal.

Deliberately NOT computed: live Sharpe. At this sample size its standard
error is roughly ±2.2 annualized, so the number would be noise dressed as
a result.
"""
from __future__ import annotations

import csv
import datetime
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT       = Path(__file__).resolve().parents[2]
SIGNAL_DIR = ROOT / "outputs" / "signals"
LIVE_DIR   = ROOT / "data" / "live"
REPORT_DIR = ROOT / "outputs" / "reports"
EXEC_DIR   = ROOT / "outputs" / "executions"
SNAPSHOT   = LIVE_DIR / "account_snapshot.json"
# Fusion demo accounts expire after 30 days, so the live record spans a chain
# of them. Each account's trades live in their own file, named by MT5 login, so
# a new account never overwrites an old one's history. Add a row here when you
# create the next demo; `active` marks the one the executor trades and the one
# fetch_mt5_history.py refreshes (every other file is frozen history).
ACCOUNTS: dict[str, dict] = {
    "372709": {"start_balance": 2000.00, "active": False,
               "source": "transcribed from an MT5 screenshot"},
    # Traded 2026-08-14 → 2026-10-02. Its MetaApi account was deleted on
    # 2026-10-02, so this file can no longer be refreshed and is frozen; the
    # six positions it still held at Fusion are orphaned and never realize.
    "438689": {"start_balance": 2000.00, "active": False,
               "source": "MetaApi (frozen; account deleted 2026-10-02)"},
    # Live from 2026-10-02. `active_from` exists because this account also
    # holds a stray book opened 2026-09-11 by a switch that never reached
    # production and closed out on 2026-10-02 for -21.79. Those were held for
    # three weeks rather than one rebalance period, so they are not strategy
    # trades. The cut-off is enforced on every load, which matters because the
    # weekly fetch rewrites this file from MetaApi and would otherwise keep
    # pulling them back in.
    "471278": {"start_balance": 1970.37, "active": False,
               "source": "MetaApi (frozen; demo expired, broker unreachable "
                         "2026-11-20)",
               "active_from": "2026-10-02 00:00:00"},
    # DEMO_004, opened 2026-11-20 with the 2,015.36 that 471278 had banked
    # (its balance, not its equity - the +18.76 floating on the six positions
    # that died with it was never realized and is not carried over).
    "585060": {"start_balance": 2015.36, "active": True,
               "source": "MetaApi"},
}


def history_path(login: str) -> Path:
    return LIVE_DIR / f"mt5_history_{login}.csv"


MT5_CSVS = [history_path(login) for login in ACCOUNTS]

HORIZON       = 5
COST_BPS      = 3.0        # per side, same as the backtest charges
BACKTEST_RIC  = 0.071      # Phase 20 OOS cross-sectional rank IC (mean)
BACKTEST_SHARPE = 1.32     # Phase 20 OOS Sharpe, for context only
START_BALANCE = 2000.0     # original capital in June 2026; the base every
                           # cumulative percentage in the report is measured
                           # against, regardless of what later demo accounts
                           # happened to open with.
# Fusion demos live 30 days. Override per environment with DEMO_EXPIRES;
# scripts/preflight_check.py reads the same value to decide when to page.
DEMO_EXPIRES_DEFAULT = "2026-12-20"   # 585060, created 2026-11-20 (30-day demo)


def demo_expiry() -> datetime.date:
    return datetime.date.fromisoformat(
        os.environ.get("DEMO_EXPIRES", DEMO_EXPIRES_DEFAULT))

PAIR_NAMES = {
    "EURUSD": "EUR/USD", "GBPUSD": "GBP/USD", "USDJPY": "USD/JPY",
    "AUDUSD": "AUD/USD", "USDCAD": "USD/CAD", "USDCHF": "USD/CHF",
    "NZDUSD": "NZD/USD", "EURJPY": "EUR/JPY", "GBPJPY": "GBP/JPY",
    "EURGBP": "EUR/GBP", "AUDJPY": "AUD/JPY", "EURAUD": "EUR/AUD",
    "GBPAUD": "GBP/AUD", "AUDNZD": "AUD/NZD", "CADJPY": "CAD/JPY",
}


# ── Loaders ───────────────────────────────────────────────────────────────────

def load_signals() -> list[dict]:
    """Every weekly forex signal, oldest first."""
    return [json.loads(p.read_text())
            for p in sorted(SIGNAL_DIR.glob("signal_forex_*.json"))]


def load_prices() -> dict[str, pd.Series]:
    """Close series per MT5 symbol, from the most recent live price cache."""
    dirs = sorted(d for d in LIVE_DIR.iterdir()
                  if d.is_dir() and (d / "prices").is_dir())
    if not dirs:
        return {}
    out: dict[str, pd.Series] = {}
    for p in (dirs[-1] / "prices").glob("*_eq_X_*.parquet"):
        out[p.name.split("_eq_X_")[0]] = pd.read_parquet(p)["Close"].dropna()
    return out


def refresh_prices() -> str:
    """Download forex closes up to today into a fresh cache directory.

    A signal week's IC can only be computed once its 5-day forward returns
    have realized, which needs prices from AFTER the signal date. The weekly
    cron has them (it fetches prices at the start of every run), but a local
    checkout does not: ``data/live/<date>/`` is gitignored, so the newest
    local prices are from whenever rebalance.py last ran here. Call this to
    catch up. Returns the cache directory used.
    """
    from src.config import load_config
    from src.data import universe
    from src.data.prices import fetch_all_tickers

    cfg   = load_config()
    today = datetime.date.today()
    cache = LIVE_DIR / today.strftime("%Y-%m-%d")
    cache.mkdir(parents=True, exist_ok=True)
    fetch_all_tickers(
        universe.forex_price_tickers(cfg),
        universe.forex_start_date(cfg),
        (today + datetime.timedelta(days=1)).strftime("%Y-%m-%d"),
        cache, force_refresh=True,
    )
    return cache.name


def load_mt5_trades() -> list[dict]:
    """All trades across both demo accounts, oldest first."""
    rows = []
    for path in MT5_CSVS:
        if not path.exists():
            continue
        # Which account a trade belongs to cannot be decided from timestamps
        # (the transcribed file is broker-local, MetaApi returns UTC), but the
        # filename carries the MT5 login.
        account = path.stem.replace("mt5_history_", "")
        # Trades opened before an account went live are not strategy trades.
        cutoff = ACCOUNTS.get(account, {}).get("active_from")
        cutoff = pd.Timestamp(cutoff) if cutoff else None
        with open(path) as f:
            for row in csv.DictReader(l for l in f if not l.startswith("#")):
                if cutoff is not None and pd.Timestamp(row["open_time"]) < cutoff:
                    continue
                rows.append({
                    "account":    account,
                    "open_time":  pd.Timestamp(row["open_time"]),
                    "symbol":     row["symbol"].upper(),
                    "side":       row["side"],
                    "close_time": (pd.Timestamp(row["close_time"])
                                   if row["close_time"] else None),
                    "profit":     float(row["profit"]) if row["profit"] else None,
                    "note":       row["note"],
                })
    return sorted(rows, key=lambda t: t["open_time"])


def load_account_snapshot() -> dict | None:
    """Balance / equity / floating P&L recorded by the last cron run."""
    if not SNAPSHOT.exists():
        return None
    return json.loads(SNAPSHOT.read_text())


def load_executions() -> list[dict]:
    return [json.loads(p.read_text())
            for p in sorted(EXEC_DIR.glob("execution_*.json"))]


# ── Realized returns ──────────────────────────────────────────────────────────

def fwd_log_return(prices: pd.Series, asof: datetime.date,
                   h: int = HORIZON) -> float | None:
    """h-trading-day forward log return from the last close at or before asof."""
    if prices is None or len(prices) == 0:
        return None
    idx = prices.index[prices.index <= pd.Timestamp(asof)]
    if len(idx) == 0:
        return None
    i0 = prices.index.get_loc(idx[-1])
    i1 = i0 + h
    if i1 >= len(prices):
        return None
    return math.log(prices.iloc[i1] / prices.iloc[i0])


# ── 1. Weekly cross-sectional rank IC ─────────────────────────────────────────

def ic_table(sigs: list[dict], prices: dict[str, pd.Series]) -> pd.DataFrame:
    """One row per signal week whose forward returns have realized."""
    rows = []
    for s in sigs:
        asof = datetime.date.fromisoformat(s["feature_date"])
        pred, real, hits, n_act = [], [], 0, 0
        for r in s["rankings"]:
            fr = fwd_log_return(prices.get(r["mt5"]), asof)
            if fr is None:
                continue
            pred.append(r["predicted_return"])
            real.append(fr)
            if r["position"] in ("LONG", "SHORT"):
                n_act += 1
                hits += int((1.0 if r["position"] == "LONG" else -1.0) * fr > 0)
        if len(pred) < 10:              # week not realizable yet
            continue
        # Paper portfolio: equal-weight 1/6 of the active book, charged both sides.
        act = [(r["mt5"], 1.0 if r["position"] == "LONG" else -1.0)
               for r in s["rankings"] if r["position"] in ("LONG", "SHORT")]
        paper = float(np.mean([sgn * fwd_log_return(prices[t], asof)
                               for t, sgn in act])) - 2 * COST_BPS / 1e4
        rows.append({
            "date": s["date"],
            "cs_ric": spearmanr(pred, real).statistic,
            "n_pairs": len(pred),
            "active_hit": f"{hits}/{n_act}",
            "hit_rate": hits / n_act if n_act else np.nan,
            "paper_ret_net": paper,
            "reconstructed": bool(s.get("reconstructed")),
        })
    return pd.DataFrame(rows)


# ── 2. Execution fidelity ─────────────────────────────────────────────────────

def book_at(trades: list[dict], t: pd.Timestamp) -> dict[str, str]:
    """Open positions at instant t, as {symbol: 'buy'|'sell'}."""
    return {tr["symbol"]: tr["side"] for tr in trades
            if tr["open_time"] <= t
            and (tr["close_time"] is None or tr["close_time"] > t)}


def fidelity_table(sigs: list[dict], trades: list[dict]) -> pd.DataFrame:
    """Did the account actually hold what each signal asked for?"""
    rows = []
    for s in sigs:
        d = datetime.date.fromisoformat(s["date"])
        target = {r["mt5"]: ("buy" if r["position"] == "LONG" else "sell")
                  for r in s["rankings"] if r["position"] in ("LONG", "SHORT")}
        actual = book_at(trades,
                         pd.Timestamp(d) + pd.Timedelta(hours=23, minutes=59))
        missing = sorted(t for t in target if t not in actual)
        extra   = sorted(t for t in actual if t not in target)
        wrong   = sorted(t for t in target
                         if t in actual and target[t] != actual[t])
        rows.append({
            "date": s["date"],
            "ok": not (missing or extra or wrong),
            "match": "✓" if not (missing or extra or wrong) else "✗",
            "missing": ",".join(missing) or "—",
            "extra": ",".join(extra) or "—",
            "wrong_dir": ",".join(wrong) or "—",
        })
    return pd.DataFrame(rows)


# ── Assembled report ──────────────────────────────────────────────────────────

def pnl_timeseries(trades: list[dict]) -> pd.DataFrame:
    """Daily cumulative REALIZED P&L, total and per pair.

    Profit is attributed to the day a trade closed, because that is when the
    broker realized it — so the curve is a step function that only moves on
    closing days. Open positions contribute nothing until they close; their
    unrealized P&L is reported separately from the account snapshot.

    Marking open positions to market daily would need per-pair contract sizes
    and cross-rate conversion into USD, which is easy to get subtly wrong;
    realized P&L comes straight from the broker and needs no modelling.

    Returns a frame indexed by date with one column per symbol plus "TOTAL",
    each a running cumulative sum in USD.
    """
    closed = [t for t in trades
              if t["profit"] is not None and t["close_time"] is not None]
    if not closed:
        return pd.DataFrame()

    df = pd.DataFrame([{"date": t["close_time"].normalize(),
                        "symbol": t["symbol"],
                        "profit": t["profit"]} for t in closed])
    daily = (df.pivot_table(index="date", columns="symbol", values="profit",
                            aggfunc="sum")
               .sort_index())
    # Reindex to every calendar day so the step curve reads continuously.
    full = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full).fillna(0.0)
    cum = daily.cumsum()
    cum["TOTAL"] = cum.sum(axis=1)
    return cum


def project_wallet(weekly_pnl: pd.Series, start_value: float, weeks: int = 12,
                   n_paths: int = 4000, seed: int = 7) -> pd.DataFrame:
    """Bootstrap where the wallet lands if future weeks resemble past ones.

    This is NOT a forecast. It resamples the weekly P&L actually observed, with
    replacement, and reports the spread of resulting paths. It says only: "if
    the next `weeks` weeks are drawn from the same hat as the last ones, here
    is how wide the outcomes are." It cannot know whether the model has an
    edge — the live sample is far too small to establish one — so the centre
    of the fan is simply the historical mean, not a prediction of profit.

    Returns a frame indexed 0..weeks with p10/p50/p90 wallet values.
    """
    obs = weekly_pnl.dropna().values
    if len(obs) < 4:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    draws = rng.choice(obs, size=(n_paths, weeks), replace=True)
    paths = start_value + np.cumsum(draws, axis=1)
    paths = np.hstack([np.full((n_paths, 1), start_value), paths])
    return pd.DataFrame({
        "week": range(weeks + 1),
        "p10": np.percentile(paths, 10, axis=0),
        "p50": np.percentile(paths, 50, axis=0),
        "p90": np.percentile(paths, 90, axis=0),
    })


@dataclass
class LiveReport:
    signals: list[dict]
    trades: list[dict]
    ic: pd.DataFrame
    fidelity: pd.DataFrame
    pnl: pd.DataFrame
    snapshot: dict | None
    stats: dict = field(default_factory=dict)

    @property
    def latest_signal(self) -> dict | None:
        return self.signals[-1] if self.signals else None

    def weekly_pnl(self) -> pd.Series:
        """Realized P&L per week, in USD — the money view of each week."""
        if self.pnl.empty:
            return pd.Series(dtype=float)
        weekly = self.pnl["TOTAL"].resample("W-FRI").last().ffill()
        return weekly.diff().fillna(weekly.iloc[0])

    def per_pair_pnl(self) -> pd.Series:
        """Realized P&L per currency pair, worst first."""
        if self.pnl.empty:
            return pd.Series(dtype=float)
        finals = self.pnl.drop(columns="TOTAL").iloc[-1]
        return finals[finals != 0].sort_values()

    def weekly_pair_pnl(self) -> pd.DataFrame:
        """Realized P&L per pair per week — who contributed what, each Friday.

        Rows are week-ending Fridays, columns are pairs, values are USD banked
        that week. Pairs that never traded are dropped. This is the per-week
        decomposition of the wallet curve: each row sums to that week's total.
        """
        if self.pnl.empty:
            return pd.DataFrame()
        cum = self.pnl.drop(columns="TOTAL").resample("W-FRI").last().ffill()
        wk = cum.diff()
        wk.iloc[0] = cum.iloc[0]          # first week is its own change
        return wk.loc[:, wk.abs().sum() > 0].fillna(0.0)

    def per_pair_stats(self) -> pd.DataFrame:
        """P&L, trade count and wins per pair — how many trades made that money.

        A pair's total means something different over 2 trades than over 8, so
        the count travels with the figure everywhere it is shown.
        """
        pnl = self.per_pair_pnl()
        if pnl.empty:
            return pd.DataFrame()
        closed = [t for t in self.trades if t["profit"] is not None]
        rows = []
        for sym, total in pnl.items():
            trades = [t for t in closed if t["symbol"] == sym]
            wins = [t for t in trades if t["profit"] > 0]
            rows.append({"symbol": sym, "pnl": total, "n_trades": len(trades),
                         "n_wins": len(wins)})
        return pd.DataFrame(rows).set_index("symbol")

    def positions(self) -> pd.DataFrame:
        """The current target book with live per-position P&L when available."""
        sig = self.latest_signal
        if sig is None:
            return pd.DataFrame()
        live = {p["symbol"]: p for p in (self.snapshot or {}).get("positions", [])}
        rows = []
        for r in sig["rankings"]:
            if r["position"] not in ("LONG", "SHORT"):
                continue
            p = live.get(r["mt5"], {})
            rows.append({
                "Pair": PAIR_NAMES.get(r["mt5"], r["mt5"]),
                "Symbol": r["mt5"],
                "Side": "BUY" if r["position"] == "LONG" else "SELL",
                "Predicted": r["predicted_return"],
                "Open price": p.get("openPrice"),
                "Floating P&L": p.get("profit"),
            })
        return pd.DataFrame(rows)


def build_report() -> LiveReport:
    """Load everything from disk and compute the full picture."""
    sigs     = load_signals()
    prices   = load_prices()
    trades   = load_mt5_trades()
    snapshot = load_account_snapshot()

    ic   = ic_table(sigs, prices)
    fid  = fidelity_table(sigs, trades)
    pnl  = pnl_timeseries(trades)

    # How far the price data reaches decides how many weeks can be scored:
    # a signal week needs HORIZON trading days of prices after its date.
    last_price = max((p.index[-1] for p in prices.values() if len(p)),
                     default=None)

    closed  = [t for t in trades if t["profit"] is not None]
    fumbles = [t for t in closed if "fumble" in t["note"]]
    n_weeks = len(ic)

    stats = {
        "n_weeks":     n_weeks,
        "window_from": ic["date"].iloc[0] if n_weeks else None,
        "window_to":   ic["date"].iloc[-1] if n_weeks else None,
        "mean_ric":    float(ic["cs_ric"].mean()) if n_weeks else float("nan"),
        "se_ric":      (float(ic["cs_ric"].std(ddof=1) / math.sqrt(n_weeks))
                        if n_weeks > 1 else float("nan")),
        "pos_weeks":   int((ic["cs_ric"] > 0).sum()) if n_weeks else 0,
        "closed_pnl":  sum(t["profit"] for t in closed),
        # One row per demo account in the chain, oldest first.
        "per_account": [
            {"login": login,
             "active": meta["active"],
             "source": meta["source"],
             "start_balance": meta["start_balance"],
             "closed_pnl": sum(t["profit"] for t in closed
                               if t["account"] == login),
             "n_trades": sum(1 for t in closed if t["account"] == login),
             "n_open": sum(1 for t in trades if t["close_time"] is None
                           and t["account"] == login)}
            for login, meta in ACCOUNTS.items()
        ],
        "fumble_pnl":  sum(t["profit"] for t in fumbles),
        "n_fumbles":   len(fumbles),
        "n_open":      sum(1 for t in trades if t["close_time"] is None
                           and ACCOUNTS.get(t["account"], {}).get("active")),
        "paper_total": float(ic["paper_ret_net"].sum()) if n_weeks else 0.0,
        "reconstructed_weeks": [s["date"] for s in sigs if s.get("reconstructed")],
        "n_clean_fidelity": int(fid["ok"].sum()) if len(fid) else 0,
        "n_fidelity": len(fid),
    }
    # A missing history file silently understates P&L and makes every affected
    # week look like an execution failure, so surface it rather than absorb it.
    # (This happened for real: .dockerignore's "data/live/*/" was cleaned to
    # "data/live/*" and dropped the transcribed history from the image.)
    stats["missing_history"] = [p.name for p in MT5_CSVS if not p.exists()]
    # ── The money view ────────────────────────────────────────────────────
    # Account balances reset whenever a demo is replaced, so the honest
    # "what would 2,000 be worth" figure is the original capital plus every
    # realized trade since, plus what is currently floating.
    floating = (snapshot or {}).get("floating_pnl")
    stats["wallet_value"] = (START_BALANCE + stats["closed_pnl"]
                             + (floating or 0.0))
    stats["total_pnl"] = stats["closed_pnl"] + (floating or 0.0)
    winners = [t for t in closed if t["profit"] > 0]
    stats["n_closed_trades"] = len(closed)
    stats["n_winners"] = len(winners)
    stats["win_rate"] = len(winners) / len(closed) if closed else float("nan")
    stats["avg_win"] = (sum(t["profit"] for t in winners) / len(winners)
                        if winners else 0.0)
    losers = [t for t in closed if t["profit"] <= 0]
    stats["avg_loss"] = (sum(t["profit"] for t in losers) / len(losers)
                         if losers else 0.0)
    if closed:
        best = max(closed, key=lambda t: t["profit"])
        worst = min(closed, key=lambda t: t["profit"])
        stats["best_trade"] = (best["symbol"], best["profit"])
        stats["worst_trade"] = (worst["symbol"], worst["profit"])
    else:
        stats["best_trade"] = stats["worst_trade"] = (None, 0.0)

    # Expectancy per trade = hit_rate*avg_win + (1-hit_rate)*avg_loss. This is
    # the number that decides whether winning 54% of the time actually pays,
    # given that the average loser is bigger than the average winner.
    wr = stats["win_rate"]
    stats["expectancy"] = (wr * stats["avg_win"] + (1 - wr) * stats["avg_loss"]
                           if closed else float("nan"))

    stats["prices_through"] = (last_price.date().isoformat()
                               if last_price is not None else None)
    # Guard on n_weeks like every other read of `ic` above: an empty frame has
    # no 'date' column at all, so ic["date"] raises KeyError rather than
    # returning nothing. That is reachable whenever no signal can be scored
    # yet — a fresh container with no price cache, which is exactly what
    # crashed the Railway run on 2026-12-25. With nothing scored, every signal
    # is unscored.
    scored = set(ic["date"]) if n_weeks else set()
    stats["unscored_signals"] = [s["date"] for s in sigs
                                 if s["date"] not in scored]
    stats["floating_pnl"] = (snapshot or {}).get("floating_pnl")
    stats["balance"]      = (snapshot or {}).get("balance")
    stats["equity"]       = (snapshot or {}).get("equity")
    stats["snapshot_at"]  = (snapshot or {}).get("fetched_at")

    return LiveReport(signals=sigs, trades=trades, ic=ic, fidelity=fid,
                      pnl=pnl, snapshot=snapshot, stats=stats)
