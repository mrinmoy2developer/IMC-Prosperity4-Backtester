"""
run_backtest.py — Entry point

Usage examples
--------------
  # Direct file paths (simplest — just point at your 2 CSVs)
  python run_backtest.py --trader my_trader.py --prices data/prices.csv --trades data/trades.csv

  # Folder + naming convention (prices_round_X_day_Y.csv)
  python run_backtest.py --trader my_trader.py --data /path/to/data --rounds 0 --days="-2,-1,0"

  # Demo mode — synthetic data, no CSVs needed
  python run_backtest.py --demo --rounds 0

  # Verbose fills + matplotlib charts
  python run_backtest.py --prices data/prices.csv --trades data/trades.csv --verbose --plot
"""
from __future__ import annotations

import argparse
import importlib.util
import csv
import math
import os
import random
import sys
from pathlib import Path


# ─── dynamic trader loader ────────────────────────────────────────────────────

def load_trader(trader_path: str | None):
    """
    Load a Trader class from an arbitrary .py file path.
    Falls back to the bundled trader.py if no path is given.
    The module is injected into sys.modules as 'trader' so that
    any relative imports inside the script resolve correctly.
    """
    if trader_path is None:
        # default: trader.py sitting next to this script
        trader_path = str(Path(__file__).parent / "trader.py")

    path = Path(trader_path).resolve()
    if not path.exists():
        print(f"[error] Trader file not found: {path}", file=sys.stderr)
        sys.exit(1)

    # make the trader's directory importable (for local datamodel imports etc.)
    trader_dir = str(path.parent)
    if trader_dir not in sys.path:
        sys.path.insert(0, trader_dir)

    spec   = importlib.util.spec_from_file_location("trader", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["trader"] = module
    spec.loader.exec_module(module)

    if not hasattr(module, "Trader"):
        print(f"[error] No class 'Trader' found in {path}", file=sys.stderr)
        sys.exit(1)

    print(f"[backtester] Loaded trader from {path}", file=sys.stderr)
    return module.Trader()


# ─── synthetic data generator ────────────────────────────────────────────────

def generate_synthetic_csv(
    out_dir: str,
    round_num: int = 0,
    days: list[int] | None = None,
    n_ticks: int = 9900,
    seed: int = 42,
) -> None:
    days = days or [-2, -1, 0]
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(seed)

    products = {
        "EMERALDS": (10_000, 0.4,  0.9),
        "TOMATOES": (2_100,  3.5,  0.12),
    }

    price_headers = (
        "day;timestamp;product;"
        "bid_price_1;bid_volume_1;bid_price_2;bid_volume_2;bid_price_3;bid_volume_3;"
        "ask_price_1;ask_volume_1;ask_price_2;ask_volume_2;ask_price_3;ask_volume_3;"
        "mid_price;profit_and_loss"
    )
    trade_headers = "day;timestamp;symbol;price;quantity;buyer;seller"

    for day in days:
        price_path = Path(out_dir) / f"prices_round_{round_num}_day_{day}.csv"
        trade_path = Path(out_dir) / f"trades_round_{round_num}_day_{day}.csv"

        prices_rows = []
        trades_rows = []

        mids   = {p: fv for p, (fv, _, _) in products.items()}
        trends = {p: 0.0 for p in products}

        for tick in range(n_ticks):
            ts = tick * 100

            for prod, (fv, vol, rev) in products.items():
                noise    = rng.gauss(0, vol)
                trend_up = trends[prod] * 0.9 + rng.gauss(0, 0.2)
                trends[prod] = trend_up
                drift    = -rev * (mids[prod] - fv) + trend_up * 0.05
                mids[prod] = max(1, mids[prod] + drift + noise)
                m = mids[prod]

                half_spread = max(1, round(vol * 0.6))
                bids, asks  = {}, {}
                for lvl in range(1, 4):
                    bids[round(m - half_spread * lvl)] = rng.randint(5, 30)
                    asks[round(m + half_spread * lvl)] = rng.randint(5, 30)

                best_b = max(bids)
                best_a = min(asks)
                b1,bv1 = sorted(bids.items(),reverse=True)[0]
                b2,bv2 = sorted(bids.items(),reverse=True)[1]
                b3,bv3 = sorted(bids.items(),reverse=True)[2]
                a1,av1 = sorted(asks.items())[0]
                a2,av2 = sorted(asks.items())[1]
                a3,av3 = sorted(asks.items())[2]

                prices_rows.append(
                    f"{day};{ts};{prod};"
                    f"{b1};{bv1};{b2};{bv2};{b3};{bv3};"
                    f"{a1};{av1};{a2};{av2};{a3};{av3};"
                    f"{(best_b+best_a)/2:.1f};0"
                )
                if rng.random() < 0.15:
                    side   = rng.choice(["buyer", "seller"])
                    px     = best_a if side == "buyer" else best_b
                    buyer  = "Rhianna" if side == "buyer" else "Raj"
                    seller = "Raj"     if side == "buyer" else "Rhianna"
                    trades_rows.append(f"{day};{ts};{prod};{px};{rng.randint(1,10)};{buyer};{seller}")

        with open(price_path, "w") as f:
            f.write(price_headers + "\n")
            f.write("\n".join(prices_rows))
        with open(trade_path, "w") as f:
            f.write(trade_headers + "\n")
            f.write("\n".join(trades_rows))

        print(f"[demo] wrote {price_path.name}  ({len(prices_rows)} rows)")
        print(f"[demo] wrote {trade_path.name}  ({len(trades_rows)} rows)")


# ─── main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prosperity 4 backtester",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  python run_backtest.py --demo --rounds 0
  python run_backtest.py --data /path/to/data --rounds 0
  python run_backtest.py --trader /path/to/my_trader.py --data /path/to/data --rounds 0
  python run_backtest.py --trader my_trader.py --data data/ --rounds 0 --days="-2,-1,0" --verbose --plot
        """,
    )
    parser.add_argument(
        "--trader",
        default=None,
        metavar="PATH",
        help="Path to a trader .py file containing a Trader class. "
             "Defaults to trader.py in the same directory as this script.",
    )
    parser.add_argument(
        "--data",
        default="data",
        metavar="DIR",
        help="Directory containing CSV files. Defaults to data/ relative to cwd.",
    )
    parser.add_argument(
        "--prices",
        default=None,
        metavar="FILE",
        help="Direct path to a prices CSV (overrides --data file discovery). "
             "E.g. --prices ~/downloads/prices.csv",
    )
    parser.add_argument(
        "--trades",
        default=None,
        metavar="FILE",
        help="Direct path to a trades CSV (overrides --data file discovery). "
             "E.g. --trades ~/downloads/trades.csv",
    )
    parser.add_argument("--demo",    action="store_true",
                        help="Generate synthetic data into --data dir and run on it")
    parser.add_argument("--rounds",  default="0",
                        help="Comma-separated round numbers (default: 0)")
    parser.add_argument("--days",    default="-2,-1,0",
                        help="Comma-separated days, use = for negatives: --days='-2,-1,0'")
    parser.add_argument("--verbose", action="store_true",
                        help="Print each fill to stdout")
    parser.add_argument("--plot",    action="store_true",
                        help="Show matplotlib PnL charts after run")
    parser.add_argument(
        "--log", default=None, metavar="FILE",
        help="Write a Prosperity 4 compatible .log file (readable by jmerle's visualizer). "
             "E.g. --log backtest.log",
    )
    parser.add_argument(
        "--sweep", default=None, metavar="JSON",
        help='JSON param grid for a sweep over the trader\'s __init__ kwargs. '
             'E.g. --sweep \'{"fast_span":[5,8,13],"slow_span":[30,50]}\' '
             'Requires the Trader class to accept those kwargs.',
    )
    args = parser.parse_args()

    rounds   = [int(r) for r in args.rounds.split(",")]
    days     = [int(d) for d in args.days.replace(" ", "").split(",")]
    data_dir = str(Path(args.data).resolve())

    # ensure backtester.py and datamodel.py are importable
    sys.path.insert(0, str(Path(__file__).parent))
    from backtester import Backtester
    from backtest_api import run_backtest as _run_bt, write_logs, param_sweep, print_sweep_table

    # ── sweep mode ────────────────────────────────────────────────────────────
    if args.sweep:
        import json as _json
        try:
            grid = _json.loads(args.sweep)
        except _json.JSONDecodeError as e:
            print(f"[error] --sweep must be valid JSON: {e}", file=sys.stderr)
            sys.exit(1)

        trader_path = Path(args.trader or (Path(__file__).parent / "trader.py")).resolve()
        spec   = importlib.util.spec_from_file_location("_sweep_trader", trader_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        TraderClass = module.Trader

        rows = param_sweep(
            trader_factory  = lambda **kw: TraderClass(**kw),
            param_grid      = grid,
            prices          = args.prices,
            trades          = args.trades,
            data_dir        = data_dir,
            rounds          = rounds,
            days            = days,
            position_limits = {"EMERALDS": 80, "TOMATOES": 80},
        )
        print_sweep_table(rows)
        return

    # ── normal single-run mode ────────────────────────────────────────────────

    if args.demo:
        print(f"[demo] Generating synthetic price data in {data_dir} …", file=sys.stderr)
        generate_synthetic_csv(data_dir, round_num=rounds[0], days=days)

    trader = load_trader(args.trader)

    bt = Backtester(
        trader          = trader,
        data_dir        = data_dir,
        position_limits = {
            "EMERALDS": 80,
            "TOMATOES": 80,
        },
        verbose = args.verbose,
    )

    # ── direct file paths take priority over name-based discovery ────────────
    if args.prices:
        prices = str(Path(args.prices).expanduser().resolve())
        trades = str(Path(args.trades).expanduser().resolve()) if args.trades else None
        results = bt.run_from_files(prices, trades, round_num=rounds[0], day=days[0])
        if len(days) > 1 or len(rounds) > 1:
            print("[warning] --prices/--trades loads a single file; "
                  "ignoring extra --rounds/--days values.", file=sys.stderr)
    else:
        results = bt.run(rounds=rounds, days=days)

    bt.print_summary(results)

    if args.log:
        bt.write_logs(results, path=args.log)

    if args.plot:
        bt.plot(results)


if __name__ == "__main__":
    main()