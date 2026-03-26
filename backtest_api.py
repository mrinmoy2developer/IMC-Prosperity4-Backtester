"""
backtest_api.py — Programmatic API for the Prosperity 4 backtester
===================================================================

Import and call directly from any Python script — no CLI required.

Quick start
-----------
    from backtest_api import run_backtest
    from trader_p4_tutorial import Trader

    results = run_backtest(
        trader          = Trader(),
        prices          = "data/prices_round_0_day_-2.csv",
        trades          = "data/trades_round_0_day_-2.csv",
        position_limits = {"EMERALDS": 80, "TOMATOES": 80},
    )

    print(results["summary"]["total_pnl"])
    print(results["products"]["EMERALDS"]["total_pnl"])

Multi-day / multi-round (folder-based)
---------------------------------------
    results = run_backtest(
        trader          = Trader(),
        data_dir        = "data/",
        rounds          = [0],
        days            = [-2, -1, 0],
        position_limits = {"EMERALDS": 80, "TOMATOES": 80},
    )

Iterating over timesteps
------------------------
    for day in results["days"]:
        print(day["round"], day["day"], day["final_pnl"])
        for step in day["steps"]:
            ts     = step["timestamp"]
            fills  = step["fills"]          # list of dicts
            pos    = step["position"]       # {product: int}
            pnl    = step["total_pnl"]      # {product: float}
            mid    = step["mid_prices"]     # {product: float}

Return schema (full)
--------------------
{
  "summary": {
    "total_pnl":         float,          # sum across all days × products
    "by_product":        {str: float},   # per-product total across all days
    "total_fills":       int,
    "days_run":          int,
  },
  "days": [
    {
      "round":           int,
      "day":             int,
      "final_pnl":       {str: float},   # per-product, end of day
      "total":           float,          # sum of final_pnl
      "n_fills":         int,
      "products_traded": [str],
      "steps": [
        {
          "timestamp":     int,
          "fills": [
            {
              "symbol":   str,
              "price":    int,
              "quantity": int,           # +buy / -sell
            }
          ],
          "position":      {str: int},
          "realized_pnl":  {str: float},
          "unrealized_pnl":{str: float},
          "total_pnl":     {str: float},
          "mid_prices":    {str: float},
          "error":         str,          # "" if no error
        },
        ...
      ],
    },
    ...
  ],
}
"""
from __future__ import annotations

import sys
import importlib.util
from pathlib import Path
from typing import Any, Dict, List, Optional

# ensure backtester / datamodel are importable from the same directory
_HERE = Path(__file__).parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from backtester import Backtester, DayResult, TimestepResult  # noqa: E402


def write_logs(results: Dict[str, Any], path: str = "backtest.log") -> None:
    """
    Write a Prosperity 4 compatible .log file from run_backtest() results.

    Uses trader's logger.flush() output when available; synthesises a valid
    log line from backtester state otherwise — so the visualizer always works.

    Parameters
    ----------
    results : dict returned by run_backtest()
    path    : output file path (default: backtest.log)

    Example
    -------
        results = run_backtest(trader=Trader(), prices="prices.csv", trades="trades.csv")
        write_logs(results, "my_run.log")
    """
    import json as _json
    import sys as _sys
    from pathlib import Path as _Path
    from datamodel import ProsperityEncoder, Listing

    out = _Path(path)
    lines_written = 0
    synthesised   = 0

    # build listings from first available step
    listings = {}
    for day in results["days"]:
        if day["steps"]:
            for sym in day["steps"][0].get("mid_prices", {}):
                listings[sym] = Listing(sym, sym, "SEASHELLS")
            break

    def _synth(step: Dict) -> str:
        listings_c = [[s, s, "SEASHELLS"] for s in listings]
        own_trades_c = [
            [f["symbol"], f["price"], abs(f["quantity"]),
             "SUBMISSION" if f["quantity"] > 0 else "",
             "" if f["quantity"] > 0 else "SUBMISSION",
             step["timestamp"]]
            for f in step.get("fills", [])
        ]
        pnl_parts = [f"{p}:{v:+.0f}" for p, v in sorted(step.get("total_pnl", {}).items())]
        lambda_log = "pnl " + " ".join(pnl_parts) if pnl_parts else ""
        state_c = [
            step["timestamp"], "",
            listings_c,
            {sym: [{}, {}] for sym in listings},
            own_trades_c, [],
            step.get("position", {}),
            [{}, {}],
        ]
        return _json.dumps([state_c, [], 0, "", lambda_log],
                           cls=ProsperityEncoder, separators=(",", ":"))

    with out.open("w", encoding="utf-8") as f:
        for day in results["days"]:
            f.write(f"# ── round={day['round']} day={day['day']} ──\n")
            for step in day["steps"]:
                log = step.get("trader_log", "")
                if log and log.strip():
                    f.write(log if log.endswith("\n") else log + "\n")
                    lines_written += 1
                else:
                    try:
                        f.write(_synth(step) + "\n")
                        synthesised += 1
                    except Exception:
                        pass

    total = lines_written + synthesised
    src = (f"{lines_written} from trader logger"
           + (f", {synthesised} synthesised" if synthesised else ""))
    print(f"[backtester] Wrote {total} log lines ({src}) → {out.resolve()}",
          file=_sys.stderr)


# ─── result serialisation ─────────────────────────────────────────────────────

def _serialise_step(step: TimestepResult) -> Dict[str, Any]:
    return {
        "timestamp":      step.timestamp,
        "fills":          [
            {"symbol": f.symbol, "price": f.price, "quantity": f.quantity}
            for f in step.fills
        ],
        "position":       dict(step.position),
        "realized_pnl":   dict(step.realized_pnl),
        "unrealized_pnl": dict(step.unrealized_pnl),
        "total_pnl":      dict(step.total_pnl),
        "mid_prices":     dict(step.mid_prices),
        "trader_log":     step.trader_log,
        "error":          step.error,
    }


def _serialise_day(dr: DayResult) -> Dict[str, Any]:
    fills_flat = [f for s in dr.steps for f in s.fills]
    products_traded = sorted({f.symbol for f in fills_flat})
    return {
        "round":           dr.round_num,
        "day":             dr.day,
        "final_pnl":       dict(dr.final_pnl()),
        "total":           dr.total(),
        "n_fills":         len(fills_flat),
        "products_traded": products_traded,
        "steps":           [_serialise_step(s) for s in dr.steps],
    }


def _build_summary(day_dicts: List[Dict]) -> Dict[str, Any]:
    by_product: Dict[str, float] = {}
    total_fills = 0
    for d in day_dicts:
        total_fills += d["n_fills"]
        for prod, val in d["final_pnl"].items():
            by_product[prod] = by_product.get(prod, 0.0) + val
    return {
        "total_pnl":   sum(by_product.values()),
        "by_product":  by_product,
        "total_fills": total_fills,
        "days_run":    len(day_dicts),
    }


def _to_dict(day_results: List[DayResult]) -> Dict[str, Any]:
    day_dicts = [_serialise_day(dr) for dr in day_results]
    return {
        "summary": _build_summary(day_dicts),
        "days":    day_dicts,
    }


# ─── trader loader ────────────────────────────────────────────────────────────

def _load_trader_from_path(path: str):
    """Load a Trader class from a .py file path and return an instance."""
    p = Path(path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Trader file not found: {p}")
    trader_dir = str(p.parent)
    if trader_dir not in sys.path:
        sys.path.insert(0, trader_dir)
    spec   = importlib.util.spec_from_file_location("_trader_module", p)
    module = importlib.util.module_from_spec(spec)
    sys.modules["_trader_module"] = module
    spec.loader.exec_module(module)
    if not hasattr(module, "Trader"):
        raise AttributeError(f"No class 'Trader' found in {p}")
    return module.Trader()


# ─── main API entry point ─────────────────────────────────────────────────────

def run_backtest(
    trader,
    *,
    # ── direct file paths (simplest) ─────────────────────────────────────────
    prices:          Optional[str]       = None,
    trades:          Optional[str]       = None,
    # ── folder-based (prices_round_X_day_Y.csv naming) ───────────────────────
    data_dir:        str                 = "data",
    rounds:          List[int]           = None,
    days:            List[int]           = None,
    # ── shared options ────────────────────────────────────────────────────────
    position_limits: Dict[str, int]      = None,
    verbose:         bool                = False,
) -> Dict[str, Any]:
    """
    Run the Prosperity 4 backtester and return results as a plain dict.

    Parameters
    ----------
    trader : Trader instance  OR  str path to a .py file containing a Trader class
    prices : path to a prices CSV directly  (use instead of data_dir)
    trades : path to a trades CSV directly  (use instead of data_dir)
    data_dir : folder containing prices_round_X_day_Y.csv files
    rounds : list of round numbers  (default [0])
    days   : list of day numbers    (default [-2, -1, 0])
    position_limits : {symbol: max_position}  (default {"EMERALDS":80,"TOMATOES":80})
    verbose : if True, print per-fill lines to stdout

    Returns
    -------
    dict — see module docstring for full schema
    """
    # allow passing a file path string instead of a Trader instance
    if isinstance(trader, str):
        trader = _load_trader_from_path(trader)

    if position_limits is None:
        position_limits = {"EMERALDS": 80, "TOMATOES": 80}

    if rounds is None:
        rounds = [0]
    if days is None:
        days = [-2, -1, 0]

    bt = Backtester(
        trader          = trader,
        data_dir        = data_dir,
        position_limits = position_limits,
        verbose         = verbose,
    )

    if prices:
        day_results = bt.run_from_files(
            prices_path = prices,
            trades_path = trades,
        )
    else:
        day_results = bt.run(rounds=rounds, days=days)

    return _to_dict(day_results)


# ─── convenience: pnl-only summary ───────────────────────────────────────────

def pnl_summary(results: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract just the PnL numbers — useful for parameter sweeps.

    Returns
    -------
    {
      "total":      float,
      "by_product": {str: float},
      "by_day":     [{"round": int, "day": int, "total": float, "by_product": {...}}],
    }
    """
    return {
        "total":      results["summary"]["total_pnl"],
        "by_product": results["summary"]["by_product"],
        "by_day": [
            {
                "round":      d["round"],
                "day":        d["day"],
                "total":      d["total"],
                "by_product": d["final_pnl"],
            }
            for d in results["days"]
        ],
    }



# ─── parameter sweep ──────────────────────────────────────────────────────────

def param_sweep(
    trader_factory,
    param_grid:      Dict[str, List[Any]],
    *,
    prices:          Optional[str]  = None,
    trades:          Optional[str]  = None,
    data_dir:        str            = "data",
    rounds:          List[int]      = None,
    days:            List[int]      = None,
    position_limits: Dict[str, int] = None,
    verbose:         bool           = False,
    print_progress:  bool           = True,
) -> List[Dict[str, Any]]:
    """
    Grid search over strategy parameters.

    Parameters
    ----------
    trader_factory : callable(**params) -> Trader instance
        Called with each combination of params from param_grid.
        Example:  lambda fast, slow: MyTrader(fast_span=fast, slow_span=slow)

    param_grid : {param_name: [value, value, ...]}
        All combinations are enumerated (full Cartesian product).
        Example:  {"fast_span": [5, 8, 13], "slow_span": [30, 50, 100]}

    All other kwargs are forwarded to run_backtest() unchanged.

    Returns
    -------
    List of result dicts, sorted descending by total PnL. Each dict has:
    {
      "params":     {param_name: value, ...},
      "total_pnl":  float,
      "by_product": {str: float},
      "by_day":     [...],
      "results":    <full run_backtest() dict>,   # only if keep_full=True
    }

    Example
    -------
        sweep = param_sweep(
            trader_factory  = lambda fast, slow: MyTrader(fast_span=fast, slow_span=slow),
            param_grid      = {"fast": [5, 8, 13], "slow": [30, 50, 100]},
            prices          = "data/prices.csv",
            trades          = "data/trades.csv",
            position_limits = {"EMERALDS": 80, "TOMATOES": 80},
        )
        for row in sweep[:5]:
            print(row["params"], row["total_pnl"])
    """
    import itertools

    if rounds is None:
        rounds = [0]
    if days is None:
        days = [-2, -1, 0]

    # build all (name, value) combinations
    keys   = list(param_grid.keys())
    values = list(param_grid.values())
    combos = list(itertools.product(*values))
    total  = len(combos)

    rows: List[Dict[str, Any]] = []

    for i, combo in enumerate(combos, 1):
        params = dict(zip(keys, combo))
        if print_progress:
            print(f"[sweep] {i}/{total}  {params}", file=sys.stderr)

        trader = trader_factory(**params)
        res    = run_backtest(
            trader          = trader,
            prices          = prices,
            trades          = trades,
            data_dir        = data_dir,
            rounds          = rounds,
            days            = days,
            position_limits = position_limits,
            verbose         = verbose,
        )
        summary = res["summary"]
        rows.append({
            "params":     params,
            "total_pnl":  summary["total_pnl"],
            "by_product": summary["by_product"],
            "by_day":     [
                {"round": d["round"], "day": d["day"],
                 "total": d["total"], "by_product": d["final_pnl"]}
                for d in res["days"]
            ],
        })

    rows.sort(key=lambda r: r["total_pnl"], reverse=True)

    if print_progress:
        print(f"\n[sweep] Done. Best: {rows[0]['params']}  PnL={rows[0]['total_pnl']:.0f}",
              file=sys.stderr)

    return rows


def print_sweep_table(rows: List[Dict[str, Any]], top_n: int = 20) -> None:
    """Pretty-print the top N results from param_sweep()."""
    if not rows:
        print("No sweep results.")
        return

    rows = rows[:top_n]
    param_keys = list(rows[0]["params"].keys())
    col_w = max(10, max(len(k) for k in param_keys) + 2)
    pnl_w = 14

    header = "  " + "".join(f"{k:>{col_w}}" for k in param_keys) + f"{'TOTAL':>{pnl_w}}"
    # add per-product columns
    prod_keys = sorted(rows[0]["by_product"].keys())
    for p in prod_keys:
        header += f"{p:>{max(pnl_w, len(p)+2)}}"

    print("\n" + "═" * len(header))
    print(f"  PARAMETER SWEEP  (top {len(rows)} of {len(rows)} shown)")
    print("═" * len(header))
    print(header)
    print("─" * len(header))

    for rank, row in enumerate(rows, 1):
        line = f"  "
        for k in param_keys:
            line += f"{str(row['params'][k]):>{col_w}}"
        color = "\033[32m" if row["total_pnl"] >= 0 else "\033[31m"
        line += f"{color}{row['total_pnl']:>{pnl_w}.0f}\033[0m"
        for p in prod_keys:
            v = row["by_product"].get(p, 0.0)
            c = "\033[32m" if v >= 0 else "\033[31m"
            w = max(pnl_w, len(p) + 2)
            line += f"{c}{v:>{w}.0f}\033[0m"
        print(line)

    print("═" * len(header) + "\n")


def pnl_timeseries(results: Dict[str, Any], product: Optional[str] = None) -> Dict[str, List]:
    """
    Return timestamp-indexed PnL time series, optionally filtered to one product.
    Products not yet traded at a given step are padded with 0.0.

    Returns
    -------
    {
      "timestamps": [int, ...],
      "total_pnl":  [float, ...],
      "<PRODUCT>":  [float, ...],   # one key per product (zero-padded)
    }
    """
    # collect all products across all steps first
    all_prods: set = set()
    for day in results["days"]:
        for step in day["steps"]:
            all_prods.update(step["total_pnl"].keys())
            all_prods.update(step["mid_prices"].keys())

    if product is not None:
        all_prods = {product} & all_prods

    timestamps: List[int]       = []
    total:      List[float]     = []
    by_prod:    Dict[str, List] = {p: [] for p in all_prods}

    for day in results["days"]:
        day_offset = day["day"] * 10_000_000
        for step in day["steps"]:
            timestamps.append(step["timestamp"] + day_offset)
            total.append(sum(step["total_pnl"].values()))
            for p in all_prods:
                by_prod[p].append(step["total_pnl"].get(p, 0.0))

    return {"timestamps": timestamps, "total_pnl": total, **by_prod}