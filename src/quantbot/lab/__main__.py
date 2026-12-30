"""python -m quantbot.lab paper | backtest"""
import argparse
import json


def main(argv=None):
    ap = argparse.ArgumentParser(prog="quantbot.lab", description="Strategy lab (paper trading only)")
    ap.add_argument("cmd", choices=["paper", "backtest"])
    if ap.parse_args(argv).cmd == "paper":
        from .paper import run
    else:
        from .research import run
    print(json.dumps(run(), indent=2, default=str))


if __name__ == "__main__":
    main()
