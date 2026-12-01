#!/usr/bin/env python
"""Kalshi NBA / NFL player prop +EV bot.

  python main.py --sport nba --mode backtest            walk-forward test on real Kalshi prices
  python main.py --sport nba --mode scan                read-only scan of today's markets (no API key)
  python main.py --sport nba --mode trade --env demo    orders on the Kalshi DEMO exchange (PAPER_MODE=true sends none)

Real money needs all of: --env prod --confirm-live, and in .env KALSHI_ENV=prod, LIVE_TRADING_ENABLED=true, PAPER_MODE=false.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import warnings

from src import config


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sport", choices=["nba", "nfl"], required=True)
    ap.add_argument("--mode", choices=["backtest", "scan", "trade"], required=True)
    ap.add_argument("--env", choices=["demo", "prod"], default=None, help="trade: which exchange (default demo). scan: default prod market data, read-only")
    ap.add_argument("--confirm-live", action="store_true", help="required together with --env prod before any real-money order")
    ap.add_argument("--cycles", type=int, default=1, help="trade: how many scan-and-order rounds")
    ap.add_argument("--interval", type=float, default=60.0, help="trade: seconds between rounds")
    ap.add_argument("--combos", action="store_true", help="trade: also request quotes on combos")
    ap.add_argument("--days", type=int, default=2, help="scan/trade: how many days ahead to look")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--fold-days", type=int, default=30, help="backtest: length of each test window")
    ap.add_argument("--json", action="store_true", help="scan: print the full result as JSON")
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    if a.mode == "backtest":
        from src.backtest import walk_forward as W
        W.run(a.sport, config.load(), W.Config(fold_days=a.fold_days))
        return 0

    from src.execution import bot
    if a.mode == "scan":
        s = config.load(env=a.env or "prod")                       # market data only: nothing is signed and nothing is sent
        try:
            r = asyncio.run(bot.scan(a.sport, s, days_ahead=a.days, verbose=not a.json))
        except Exception as e:                                     # a read-only scan should end with a sentence, not a traceback
            print(f"scan stopped: {e}")
            return 3
        (bot.DATA).mkdir(exist_ok=True)
        (bot.DATA / f"scan_{a.sport}.json").write_text(json.dumps(r, indent=1, default=str))
        print(json.dumps(r, indent=1, default=str) if a.json else bot.render_scan(r, a.top))
        return 0

    env = a.env or "demo"
    s = config.load()                                              # .env decides; the command line can only make it safer
    if env == "demo" and s.env != "demo":
        s = config.load(env="demo")
    r = asyncio.run(bot.trade(a.sport, s, cli_env=env, confirm_live=a.confirm_live, cycles=a.cycles, interval_s=a.interval, combos=a.combos,
                              days_ahead=a.days))
    print(f"\nstatus: {r['status']}   orders: {len(r['orders'])}   " + (f"reason: {r.get('reason')}" if r.get("reason") else ""))
    return 0 if r["status"] in ("ok", "halted") else 2


if __name__ == "__main__":
    sys.exit(main())
