"""Fetch MT5 trade history from MetaApi into a CSV for live_report.py.

Pulls all deals for the connected account, pairs entry/exit deals by position
id, and writes ``data/live/mt5_history_<login>.csv``. Naming the file after the
MT5 login means switching to a new demo account (Fusion demos expire after 30
days) writes a new file rather than overwriting the retired account's record.
Still-open positions get an empty close_time.

The ``profit`` column is the raw MT5 profit; swap and commission are summed
into the ``note`` column so the report can quantify carry drag separately.

Usage:
    .venv/bin/python scripts/fetch_mt5_history.py              # fetch only
    .venv/bin/python scripts/fetch_mt5_history.py --undeploy   # + stop the
        MetaApi cloud terminal afterwards (stops hourly billing; positions
        remain open at the broker; the executor redeploys automatically)
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import datetime
import json
import os
from pathlib import Path

ROOT     = Path(__file__).resolve().parent.parent
SNAPSHOT = ROOT / "data" / "live" / "account_snapshot.json"
# Wide enough to cover any demo account in the chain; deals before an account
# existed simply do not come back.
ACCOUNT_START = datetime.datetime(2026, 6, 1)


# A cold cloud-g2 terminal takes well over the SDK's 300s default to deploy
# and log in to the Fusion demo server. Measured 2026-11-27 after the 15:00
# UTC run aborted in wait_connected(): a cold deploy was still DISCONNECTED
# at t+398s and only reached CONNECTED later. The 19:00 retry only succeeded
# because the failed 15:00 attempt had left the terminal warm for four hours
# — which is not a mechanism to rely on now that we undeploy on failure.
CONNECT_TIMEOUT_S = 900


def deals_to_trades(deals: list[dict]) -> list[dict]:
    """Pair DEAL_ENTRY_IN / DEAL_ENTRY_OUT deals into closed/open trades."""
    by_pos: dict[str, dict] = {}
    for d in deals:
        if d.get("type") not in ("DEAL_TYPE_BUY", "DEAL_TYPE_SELL"):
            continue                                # skip balance/credit deals
        pid = d.get("positionId")
        if pid is None:
            continue
        t = by_pos.setdefault(pid, {
            "symbol": d.get("symbol", ""), "volume": d.get("volume", ""),
            "open_time": "", "open_price": "", "side": "",
            "close_time": "", "close_price": "", "profit": None,
            "swap": 0.0, "commission": 0.0,
        })
        t["swap"] += d.get("swap", 0.0) or 0.0
        t["commission"] += d.get("commission", 0.0) or 0.0
        if d.get("entryType") == "DEAL_ENTRY_IN":
            t["open_time"]  = d["time"].strftime("%Y-%m-%d %H:%M:%S")
            t["open_price"] = d.get("price", "")
            t["side"] = "buy" if d["type"] == "DEAL_TYPE_BUY" else "sell"
        elif d.get("entryType") == "DEAL_ENTRY_OUT":
            t["close_time"]  = d["time"].strftime("%Y-%m-%d %H:%M:%S")
            t["close_price"] = d.get("price", "")
            t["profit"] = (t["profit"] or 0.0) + (d.get("profit", 0.0) or 0.0)
    trades = sorted(by_pos.values(), key=lambda t: t["open_time"])
    for t in trades:
        extras = f"swap={t.pop('swap'):.2f};commission={t.pop('commission'):.2f}"
        t["note"] = ("still_open;" if not t["close_time"] else "") + extras
        t["symbol"] = t["symbol"].lower()
        if t["profit"] is not None:
            t["profit"] = round(t["profit"], 2)
        else:
            t["profit"] = ""
    return trades


def write_csv(trades: list[dict], out_csv: Path, login: str) -> None:
    """Write one account's history. Named by login so that switching to a new
    demo account never overwrites a retired account's record."""
    cols = ["open_time", "symbol", "side", "volume", "open_price",
            "close_time", "close_price", "profit", "note"]
    with open(out_csv, "w", newline="") as f:
        f.write(f"# MT5 history for demo login {login}, fetched from MetaApi.\n"
                "# Regenerate with scripts/fetch_mt5_history.py — "
                "do not edit by hand.\n")
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for t in trades:
            w.writerow({c: t.get(c, "") for c in cols})


async def run(args: argparse.Namespace) -> None:
    from dotenv import load_dotenv
    load_dotenv()
    token      = os.environ.get("METAAPI_TOKEN")
    account_id = os.environ.get("METAAPI_ACCOUNT_ID")
    if not token or not account_id:
        raise SystemExit("METAAPI_TOKEN / METAAPI_ACCOUNT_ID missing from .env.")

    from metaapi_cloud_sdk import MetaApi

    api     = MetaApi(token)
    account = await api.metatrader_account_api.get_account(account_id)
    if account.state != "DEPLOYED":
        print("  Deploying account…")
        await account.deploy()
    try:
        await account.wait_connected(CONNECT_TIMEOUT_S)
        connection = account.get_rpc_connection()
        await connection.connect()
        await connection.wait_synchronized(CONNECT_TIMEOUT_S)
    except Exception as exc:
        # A terminal that cannot reach the broker is useless AND billable, so
        # never leave it deployed on the way out. See execute_mt5._undeploy.
        print(f"\n⛔ Could not reach the broker: {exc}. History not refreshed.")
        await _undeploy(account)
        raise SystemExit(2)

    end = datetime.datetime.now() + datetime.timedelta(days=1)
    res = await connection.get_deals_by_time_range(ACCOUNT_START, end)
    trades = deals_to_trades(res.get("deals", []))

    # Ask the account which login it is rather than assuming: the file is named
    # after it, so pointing this script at a new demo writes a new file instead
    # of clobbering the retired account's history.
    info  = await connection.get_account_information()
    login = str(info.get("login"))
    out_csv = ROOT / "data" / "live" / f"mt5_history_{login}.csv"
    write_csv(trades, out_csv, login)

    # Snapshot balance/equity/floating P&L so the dashboard can show the real
    # account total without deploying the terminal on every page load.
    positions = await connection.get_positions()
    SNAPSHOT.write_text(json.dumps({
        "fetched_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "login": info.get("login"),
        "balance": info.get("balance"),
        "equity": info.get("equity"),
        "margin": info.get("margin"),
        "floating_pnl": round(sum(p.get("profit", 0.0) for p in positions), 2),
        "positions": [{
            "symbol": p["symbol"],
            "side": "buy" if p["type"] == "POSITION_TYPE_BUY" else "sell",
            "volume": p.get("volume"),
            "openPrice": p.get("openPrice"),
            "currentPrice": p.get("currentPrice"),
            "profit": p.get("profit"),
            "swap": p.get("swap"),
        } for p in positions],
    }, indent=2), encoding="utf-8")
    print(f"  Account: balance {info.get('balance'):.2f}, equity "
          f"{info.get('equity'):.2f}, floating "
          f"{sum(p.get('profit', 0.0) for p in positions):+.2f} USD")
    print(f"  Snapshot → {SNAPSHOT.relative_to(ROOT)}")

    closed = [t for t in trades if t["profit"] != ""]
    total  = sum(t["profit"] for t in closed)
    print(f"  {len(trades)} trades ({len(closed)} closed, "
          f"{len(trades) - len(closed)} open), closed profit {total:+.2f} USD")
    print(f"  Written → {out_csv.relative_to(ROOT)}")

    if args.undeploy:
        print("  Undeploying account (stops MetaApi hourly billing; "
              "positions stay open at the broker)…")
        await _undeploy(account, connection)


async def _undeploy(account, connection=None) -> None:
    """Close the RPC subscription first, then undeploy — see execute_mt5.

    MetaApi does not honour an undeploy while a connection is still
    subscribed, which left the terminal deployed and billing from
    2026-11-27 15:00 UTC until it was undeployed by hand.
    """
    if connection is not None:
        try:
            await connection.close()
        except Exception as exc:
            print(f"  (could not close RPC connection: {exc})")
    try:
        await account.undeploy()
    except Exception as exc:
        print(f"  WARNING: undeploy failed ({exc}) — the MetaApi terminal may "
              "still be deployed and billing. Check app.metaapi.cloud.")


def _install_signal_cleanup() -> None:
    """Undeploy the terminal even when we are killed rather than failing.

    This script is run as a subprocess by the dashboard, so it dies whenever
    its parent does — a closed terminal pane, a stopped Streamlit, an
    impatient Ctrl-C. A killed process never reaches its own `finally`, and
    on 2026-11-28 that orphaned a DEPLOYED terminal twice in one afternoon,
    billing by the hour until it was shut down by hand.

    The handler uses the plain REST undeploy, not the SDK: we are mid-signal
    with an event loop in an unknown state, so the one thing that must work
    is a single HTTP call. SIGKILL still cannot be caught — that is what
    scripts/undeploy_terminal.py is for, by hand.
    """
    import signal

    def bail(signum, _frame):
        print(f"\n  Interrupted (signal {signum}) — undeploying the terminal "
              "so it does not keep billing…")
        try:
            from undeploy_terminal import undeploy
            undeploy()
        except Exception as exc:
            print(f"  Cleanup failed: {exc}. Run "
                  "scripts/undeploy_terminal.py by hand.")
        raise SystemExit(130)

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        try:
            signal.signal(sig, bail)
        except (ValueError, OSError):
            pass  # not on the main thread, or unsupported — best effort


def main() -> None:
    _install_signal_cleanup()
    parser = argparse.ArgumentParser(description="Fetch MT5 history via MetaApi")
    parser.add_argument("--undeploy", action="store_true",
                        help="undeploy the MetaApi cloud terminal after fetching")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
