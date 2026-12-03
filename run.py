"""Command line entry point.

    python run.py refresh     # fetch prices, update journal and reports, write data/overview.json
    python run.py backtest    # long-horizon backtest of E1-E4 on the test universe (E4 for comparison only)
"""
from __future__ import annotations

import argparse
import sys

from tracker.data import load_config


def _print_backtest(summary: dict) -> None:
    import pandas as pd

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    study = pd.DataFrame(summary["event_study"])
    cols = ["signal", "period", "n"] + [c for c in study.columns
                                         if c.startswith(("avg_", "win_", "vs_spy_"))]
    print("\nEvent study (returns in %, from next open):")
    print(study[cols].to_string(index=False))
    port = pd.DataFrame(summary["portfolio"])
    print("\nEqual-weight portfolio across the test universe:")
    print(port[["strategy", "period", "cagr", "max_dd", "sharpe", "time_in_market", "years"]]
          .to_string(index=False))
    print("\nNotes:\n- " + "\n- ".join(summary["notes"]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Long-term stock tracker")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("refresh", help="update data, journal, reports and the app's overview.json")
    r.add_argument("--no-fetch", action="store_true", help="use cached prices only")
    b = sub.add_parser("backtest", help="run the long-horizon backtest")
    b.add_argument("--no-fetch", action="store_true", help="use cached prices only")
    args = ap.parse_args(argv)
    cfg = load_config()

    def log(msg: str) -> None:
        print(msg, flush=True)

    if args.cmd == "backtest":
        from tracker import backtest

        _print_backtest(backtest.run(cfg, fetch=not args.no_fetch, log=log))
    elif args.cmd == "refresh":
        from tracker import report

        report.refresh(cfg, fetch=not args.no_fetch, log=log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
