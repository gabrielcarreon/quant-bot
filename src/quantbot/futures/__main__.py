"""python -m quantbot.futures backtest | paper | trial-set"""
import argparse
import json
from dataclasses import replace

from .settings import DIRECTIONS, REBALANCE_HOURS, SPEEDS, TIMEFRAME_HOURS, load_settings


def main(argv=None):
    ap = argparse.ArgumentParser(prog="quantbot.futures", description="Futures bot (paper trading only)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("paper", help="run one paper cycle with configs/futures.yaml")
    sub.add_parser("trial-set", help="run the pre-registered F1 grid")
    b = sub.add_parser("backtest", help="one backtest to 2024-07-05; logged as a trial")
    b.add_argument("--aggressiveness", type=int, help="1 to 10")
    b.add_argument("--timeframe", choices=list(TIMEFRAME_HOURS))
    b.add_argument("--trend-speed", choices=list(SPEEDS))
    b.add_argument("--rebalance-hours", type=int, choices=REBALANCE_HOURS)
    b.add_argument("--direction", choices=DIRECTIONS)
    args = vars(ap.parse_args(argv))
    cmd = args.pop("cmd")
    if cmd == "paper":
        from .paper import run
        out = run()
    elif cmd == "trial-set":
        from .research import run_trial_set
        out = run_trial_set()
    else:
        from .research import run_one
        s = replace(load_settings(), **{k: v for k, v in args.items() if v is not None})
        _, st, n = run_one(s)
        out = {"settings": s.as_dict(), **st, "trials_logged": n}
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
