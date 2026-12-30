"""python -m quantbot.lab paper | backtest | evolve"""
import argparse
import json


def main(argv=None):
    ap = argparse.ArgumentParser(prog="quantbot.lab", description="Strategy lab (paper trading only)")
    ap.add_argument("cmd", choices=["paper", "backtest", "evolve"])
    cmd = ap.parse_args(argv).cmd
    if cmd == "paper":
        from .paper import run
    elif cmd == "evolve":
        from .evolve import run
    else:
        from .research import run
    print(json.dumps(run(), indent=2, default=str))


if __name__ == "__main__":
    main()
