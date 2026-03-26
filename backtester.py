"""
backtester.py — IMC Prosperity 4 backtester (from scratch)

Usage
-----
    from backtester import Backtester
    from your_trader import Trader

    bt = Backtester(
        trader=Trader(),
        data_dir="data/",          # folder with prices_round_X_day_Y.csv + trades_...csv
        position_limits={          # per-product limits (update each round)
            "RAINFOREST_RESIN": 50,
            "KELP":             50,
            "SQUID_INK":        50,
        },
    )
    results = bt.run(rounds=[1], days=[-2, -1, 0])
    bt.print_summary(results)
    bt.plot(results)          # requires matplotlib

CSV format expected (semicolon-separated, as supplied by IMC):
  prices: day;timestamp;product;bid_price_1;bid_volume_1;...;ask_price_1;ask_volume_1;...;mid_price;profit_and_loss
  trades: day;timestamp;symbol;price;quantity;buyer;seller
"""
from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import sys
import traceback
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from datamodel import (
    Listing, Observation, Order, OrderDepth,
    Position, Product, Symbol, Trade, TradingState,
    ProsperityEncoder,
)


# ─── internal result types ───────────────────────────────────────────────────

@dataclass
class Fill:
    symbol:   Symbol
    price:    int
    quantity: int      # +buy –sell (from algo's perspective)
    timestamp: int


@dataclass
class TimestepResult:
    timestamp:     int
    fills:         List[Fill]
    position:      Dict[Product, int]
    realized_pnl:  Dict[Product, float]
    unrealized_pnl: Dict[Product, float]
    total_pnl:     Dict[Product, float]
    mid_prices:    Dict[Product, float]
    trader_log:    str = ""
    error:         str = ""


@dataclass
class DayResult:
    round_num: int
    day:       int
    steps:     List[TimestepResult] = field(default_factory=list)

    def final_pnl(self) -> Dict[Product, float]:
        if not self.steps:
            return {}
        return self.steps[-1].total_pnl

    def total(self) -> float:
        return sum(self.final_pnl().values())


# ─── CSV loaders ─────────────────────────────────────────────────────────────

def _load_prices(path: str) -> Dict[int, Dict[Symbol, OrderDepth]]:
    """
    Returns {timestamp: {symbol: OrderDepth}}
    Handles both semicolon and comma separated files.
    """
    book: Dict[int, Dict[Symbol, OrderDepth]] = defaultdict(dict)
    with open(path, newline="") as f:
        sample = f.read(1024)
        f.seek(0)
        delim = ";" if ";" in sample else ","
        reader = csv.DictReader(f, delimiter=delim)
        for row in reader:
            ts  = int(float(row["timestamp"]))
            sym = row["product"].strip()
            od  = OrderDepth()
            for i in range(1, 4):
                bp_key = f"bid_price_{i}"
                bv_key = f"bid_volume_{i}"
                ap_key = f"ask_price_{i}"
                av_key = f"ask_volume_{i}"
                if bp_key in row and row[bp_key]:
                    try:
                        od.buy_orders[int(float(row[bp_key]))] = int(float(row[bv_key]))
                    except (ValueError, KeyError):
                        pass
                if ap_key in row and row[ap_key]:
                    try:
                        # Prosperity stores ask volumes as negative
                        od.sell_orders[int(float(row[ap_key]))] = -abs(int(float(row[av_key])))
                    except (ValueError, KeyError):
                        pass
            book[ts][sym] = od
    return book


def _load_trades(path: str) -> Dict[int, Dict[Symbol, List[Trade]]]:
    """
    Returns {timestamp: {symbol: [Trade]}}
    """
    trades: Dict[int, Dict[Symbol, List[Trade]]] = defaultdict(lambda: defaultdict(list))
    with open(path, newline="") as f:
        sample = f.read(1024)
        f.seek(0)
        delim = ";" if ";" in sample else ","
        reader = csv.DictReader(f, delimiter=delim)
        for row in reader:
            ts  = int(float(row["timestamp"]))
            sym = row["symbol"].strip()
            trades[ts][sym].append(Trade(
                symbol    = sym,
                price     = int(float(row["price"])),
                quantity  = int(float(row["quantity"])),
                buyer     = row.get("buyer", "").strip(),
                seller    = row.get("seller", "").strip(),
                timestamp = ts,
            ))
    return {ts: dict(syms) for ts, syms in trades.items()}


def _mid(od: OrderDepth) -> Optional[float]:
    bids = od.buy_orders
    asks = od.sell_orders
    if not bids or not asks:
        return None
    best_bid = max(bids)
    best_ask = min(asks)
    return (best_bid + best_ask) / 2.0


# ─── order matching ───────────────────────────────────────────────────────────

class OrderMatchMaker:
    """
    Two-pass fill model matching the real Prosperity exchange:

    Pass 1 — AGGRESSIVE (crosses the spread):
      Your BUY  @ P fills against historical asks ≤ P  (ascending price)
      Your SELL @ P fills against historical bids ≥ P  (descending price)
      Remainder after pass 1 = unfilled passive resting quantity.

    Pass 2 — PASSIVE (resting quotes filled by bot trades):
      For each market trade at this timestamp:
        • A bot SELL trade at price T fills your resting BUY  if T ≤ your bid price
        • A bot BUY  trade at price T fills your resting SELL if T ≥ your ask price
      Fill price = your quoted price (you are the passive maker).
      Fill qty   = min(remaining order qty, bot trade qty).

    This is why passive MM strategies (EMERALDS fair±7, TOMATOES mid±spread)
    actually generate PnL — bots cross their quotes throughout the day.
    """

    def match(
        self,
        orders:        Dict[Symbol, List[Order]],
        book:          Dict[Symbol, OrderDepth],
        market_trades: Dict[Symbol, List[Trade]],
        position:      Dict[Product, int],
        pos_limits:    Dict[Symbol, int],
        timestamp:     int,
    ) -> Tuple[List[Fill], Dict[Product, int]]:

        fills:   List[Fill]        = []
        new_pos: Dict[Product, int] = dict(position)

        for sym, sym_orders in orders.items():
            od      = deepcopy(book.get(sym, OrderDepth()))
            limit   = pos_limits.get(sym, 0)
            cur_pos = new_pos.get(sym, 0)

            # ── track unfilled passive remainder after pass 1 ──────────────
            # passive_buys:  {price: remaining_qty}   (positive qty)
            # passive_sells: {price: remaining_qty}   (positive qty to sell)
            passive_buys:  Dict[int, int] = {}
            passive_sells: Dict[int, int] = {}

            for order in sym_orders:
                qty = order.quantity   # +buy  –sell
                if qty == 0:
                    continue

                # ── Pass 1: aggressive fills against book ──────────────────
                if qty > 0:  # BUY order
                    room = limit - cur_pos
                    qty  = min(qty, room)
                    if qty <= 0:
                        continue
                    for ask_px in sorted(od.sell_orders.keys()):
                        if ask_px > order.price or qty <= 0:
                            break
                        avail  = abs(od.sell_orders[ask_px])
                        exec_q = min(qty, avail)
                        fills.append(Fill(sym, ask_px, exec_q, timestamp))
                        cur_pos += exec_q
                        qty     -= exec_q
                        od.sell_orders[ask_px] += exec_q
                        if od.sell_orders[ask_px] == 0:
                            del od.sell_orders[ask_px]
                    # whatever is left rests passively
                    if qty > 0:
                        passive_buys[order.price] = passive_buys.get(order.price, 0) + qty

                else:        # SELL order (qty < 0)
                    room = limit + cur_pos
                    qty  = max(qty, -room)
                    if qty >= 0:
                        continue
                    for bid_px in sorted(od.buy_orders.keys(), reverse=True):
                        if bid_px < order.price or qty >= 0:
                            break
                        avail  = od.buy_orders[bid_px]
                        exec_q = min(-qty, avail)
                        fills.append(Fill(sym, bid_px, -exec_q, timestamp))
                        cur_pos -= exec_q
                        qty     += exec_q
                        od.buy_orders[bid_px] -= exec_q
                        if od.buy_orders[bid_px] == 0:
                            del od.buy_orders[bid_px]
                    if qty < 0:
                        px = order.price
                        passive_sells[px] = passive_sells.get(px, 0) + (-qty)

            # ── Pass 2: passive fills from market_trades ───────────────────
            # Bot trades at this timestamp cross our resting quotes.
            sym_trades = market_trades.get(sym, [])
            for trade in sym_trades:
                tpx = trade.price
                tqty = trade.quantity   # always positive in the CSV

                # bot selling at tpx → can fill our resting BUY if tpx ≤ bid_px
                for bid_px in sorted(passive_buys.keys(), reverse=True):
                    if tpx > bid_px or tqty <= 0:
                        break
                    room    = limit - cur_pos
                    avail   = min(passive_buys[bid_px], tqty, max(0, room))
                    if avail <= 0:
                        continue
                    fills.append(Fill(sym, bid_px, avail, timestamp))
                    cur_pos              += avail
                    tqty                 -= avail
                    passive_buys[bid_px] -= avail
                    if passive_buys[bid_px] == 0:
                        del passive_buys[bid_px]

                # bot buying at tpx → can fill our resting SELL if tpx ≥ ask_px
                for ask_px in sorted(passive_sells.keys()):
                    if tpx < ask_px or tqty <= 0:
                        break
                    room    = limit + cur_pos
                    avail   = min(passive_sells[ask_px], tqty, max(0, room))
                    if avail <= 0:
                        continue
                    fills.append(Fill(sym, ask_px, -avail, timestamp))
                    cur_pos               -= avail
                    tqty                  -= avail
                    passive_sells[ask_px] -= avail
                    if passive_sells[ask_px] == 0:
                        del passive_sells[ask_px]

            new_pos[sym] = cur_pos

        return fills, new_pos


# ─── PnL tracker (FIFO realized) ─────────────────────────────────────────────

class PnLTracker:
    """
    FIFO realized PnL + mark-to-market unrealized PnL per product.
    """

    def __init__(self) -> None:
        self._realized: Dict[Product, float]      = defaultdict(float)
        self._long_q:   Dict[Product, List[Tuple[int,int]]] = defaultdict(list)  # [(price,qty)]
        self._short_q:  Dict[Product, List[Tuple[int,int]]] = defaultdict(list)  # [(price,qty)]

    def apply_fills(self, fills: List[Fill]) -> None:
        for f in fills:
            sym = f.symbol
            if f.quantity > 0:   # bought
                qty = f.quantity
                # First, close any shorts
                while qty > 0 and self._short_q[sym]:
                    s_price, s_qty = self._short_q[sym][0]
                    close = min(qty, s_qty)
                    self._realized[sym] += close * (s_price - f.price)
                    qty   -= close
                    s_qty -= close
                    if s_qty == 0:
                        self._short_q[sym].pop(0)
                    else:
                        self._short_q[sym][0] = (s_price, s_qty)
                if qty > 0:
                    self._long_q[sym].append((f.price, qty))
            else:                # sold (f.quantity < 0)
                qty = -f.quantity
                # First, close any longs
                while qty > 0 and self._long_q[sym]:
                    l_price, l_qty = self._long_q[sym][0]
                    close = min(qty, l_qty)
                    self._realized[sym] += close * (f.price - l_price)
                    qty   -= close
                    l_qty -= close
                    if l_qty == 0:
                        self._long_q[sym].pop(0)
                    else:
                        self._long_q[sym][0] = (l_price, l_qty)
                if qty > 0:
                    self._short_q[sym].append((f.price, qty))

    def unrealized(self, mid_prices: Dict[Product, float]) -> Dict[Product, float]:
        unreal: Dict[Product, float] = defaultdict(float)
        for sym, mid in mid_prices.items():
            for price, qty in self._long_q.get(sym, []):
                unreal[sym] += qty * (mid - price)
            for price, qty in self._short_q.get(sym, []):
                unreal[sym] += qty * (price - mid)
        return dict(unreal)

    def realized_copy(self) -> Dict[Product, float]:
        return dict(self._realized)

    def reset(self) -> None:
        self._realized.clear()
        self._long_q.clear()
        self._short_q.clear()


# ─── trader caller (stdout capture) ──────────────────────────────────────────

def _call_trader(
    trader,
    state: TradingState,
    verbose: bool,
) -> Tuple[Dict, int, str, str, str]:
    """
    Call trader.run(state), capturing all stdout (logger.flush() etc.).
    Suppressed by default; forwarded to sys.stdout only when verbose=True.
    Returns (orders, conversions, trader_data, err_str, captured_log).
    """
    buf = io.StringIO()
    orders: Dict = {}
    conversions = 0
    trader_data = ""
    err_str = ""

    try:
        with contextlib.redirect_stdout(buf):
            ret = trader.run(state)
        if isinstance(ret, tuple):
            if len(ret) == 3:
                orders, conversions, trader_data = ret
            elif len(ret) == 2:
                orders, trader_data = ret
            else:
                orders = ret[0]
        else:
            orders = ret or {}
    except Exception:
        err_str = traceback.format_exc()

    captured = buf.getvalue()
    if verbose and captured:
        sys.stdout.write(captured)

    return orders, conversions, trader_data, err_str, captured


# ─── main backtester ──────────────────────────────────────────────────────────

class Backtester:
    """
    Parameters
    ----------
    trader        : object with a ``run(state: TradingState) -> (orders, conversions, traderData)`` method
    data_dir      : directory containing prices_round_X_day_Y.csv and trades_round_X_day_Y.csv
    position_limits : {symbol: max_position}
    verbose       : if True, print per-timestep fills to stdout
    """

    def __init__(
        self,
        trader:          Any,
        data_dir:        str            = "data",
        position_limits: Dict[str, int] | None = None,
        verbose:         bool           = False,
    ) -> None:
        self.trader       = trader
        self.data_dir     = Path(data_dir)
        self.pos_limits   = position_limits or {}
        self.verbose      = verbose
        self._matcher     = OrderMatchMaker()

    # ── data discovery ────────────────────────────────────────────────────────

    def _find_file(self, prefix: str, round_num: int, day: int) -> Optional[Path]:
        """
        Try all common naming patterns used across Prosperity editions.
        First match wins.
        """
        candidates = [
            # standard IMC format
            self.data_dir / f"{prefix}_round_{round_num}_day_{day}.csv",
            self.data_dir / f"round{round_num}" / f"{prefix}_round_{round_num}_day_{day}.csv",
            # plain names (user drops files as prices.csv / trades.csv)
            self.data_dir / f"{prefix}.csv",
            # day-only variants
            self.data_dir / f"{prefix}_day_{day}.csv",
            self.data_dir / f"{prefix}_{day}.csv",
            # round-only variants (single round folder)
            self.data_dir / f"round_{round_num}" / f"{prefix}.csv",
        ]
        for p in candidates:
            if p.exists():
                return p
        return None

    # ── single-day simulation ─────────────────────────────────────────────────

    def _run_day(self, round_num: int, day: int) -> Optional[DayResult]:
        price_path = self._find_file("prices", round_num, day)
        trade_path = self._find_file("trades", round_num, day)

        if price_path is None:
            print(f"[backtester] prices file not found for round={round_num} day={day}", file=sys.stderr)
            return None

        print(f"[backtester] Running round={round_num} day={day} ...", file=sys.stderr)

        book_by_ts   = _load_prices(str(price_path))
        trades_by_ts = _load_trades(str(trade_path)) if trade_path else {}

        timestamps = sorted(book_by_ts.keys())
        products   = sorted({sym for ts_book in book_by_ts.values() for sym in ts_book})

        # build listings
        listings = {p: Listing(p, p, "SEASHELLS") for p in products}

        position:    Dict[Product, int]   = defaultdict(int)
        trader_data: str                  = ""
        pnl_tracker                       = PnLTracker()
        own_trades_prev: Dict[Symbol, List[Trade]] = defaultdict(list)
        result = DayResult(round_num=round_num, day=day)

        for ts in timestamps:
            book    = book_by_ts[ts]
            mkt_trd = trades_by_ts.get(ts, {})

            # build TradingState
            state = TradingState(
                traderData    = trader_data,
                timestamp     = ts,
                listings      = listings,
                order_depths  = deepcopy(book),
                own_trades    = dict(own_trades_prev),
                market_trades = mkt_trd,
                position      = dict(position),
                observations  = Observation({}, {}),
            )

            # call trader — stdout captured, suppressed unless --verbose
            orders, conversions, trader_data, err_str, trader_log = _call_trader(
                self.trader, state, self.verbose
            )
            if err_str and self.verbose:
                print(f"[ERROR @ ts={ts}]\n{err_str}", file=sys.stderr)

            # match orders
            fills, new_pos = self._matcher.match(
                orders        = orders,
                book          = book,
                market_trades = mkt_trd,
                position      = position,
                pos_limits    = self.pos_limits,
                timestamp     = ts,
            )
            position = new_pos

            # track PnL
            pnl_tracker.apply_fills(fills)
            mid_prices = {sym: m for sym in book
                          if (m := _mid(book[sym])) is not None}
            realized   = pnl_tracker.realized_copy()
            unrealized = pnl_tracker.unrealized(mid_prices)
            total_pnl  = {p: realized.get(p, 0.0) + unrealized.get(p, 0.0)
                          for p in set(realized) | set(unrealized)}

            if self.verbose and fills:
                for f in fills:
                    side = "BOT" if f.quantity > 0 else "SLD"
                    print(f"  ts={ts:>8}  {f.symbol:<20} {side} {abs(f.quantity):>5}@{f.price}")

            # own_trades for next tick = fills this tick
            own_trades_prev = defaultdict(list)
            for f in fills:
                own_trades_prev[f.symbol].append(Trade(
                    symbol    = f.symbol,
                    price     = f.price,
                    quantity  = abs(f.quantity),
                    buyer     = "SUBMISSION" if f.quantity > 0 else "",
                    seller    = "" if f.quantity > 0 else "SUBMISSION",
                    timestamp = ts,
                ))

            result.steps.append(TimestepResult(
                timestamp      = ts,
                fills          = fills,
                position       = dict(position),
                realized_pnl   = realized,
                unrealized_pnl = unrealized,
                total_pnl      = total_pnl,
                mid_prices     = mid_prices,
                trader_log     = trader_log,
                error          = err_str,
            ))

        return result

    # ── multi-day entry point ─────────────────────────────────────────────────

    def run_files(
        self,
        prices_path: str,
        trades_path: str | None = None,
        round_num:   int = 0,
        day:         int = 0,
    ) -> List[DayResult]:
        """
        Run a single backtest directly from file paths — bypasses name discovery.
        Use this when your files are named prices.csv / trades.csv or anything
        that doesn't match the standard IMC naming convention.

        Example:
            bt.run_files("~/data/prices.csv", "~/data/trades.csv")
        """
        prices_path = str(Path(prices_path).expanduser().resolve())
        trades_path = str(Path(trades_path).expanduser().resolve()) if trades_path else None

        if not Path(prices_path).exists():
            print(f"[backtester] prices file not found: {prices_path}", file=sys.stderr)
            return []

        print(f"[backtester] prices : {prices_path}", file=sys.stderr)
        print(f"[backtester] trades : {trades_path or '(none)'}", file=sys.stderr)

        book_by_ts   = _load_prices(prices_path)
        trades_by_ts = _load_trades(trades_path) if trades_path else {}

        # reuse _run_day logic inline — pass paths directly
        # (store temporarily so _run_day can find them via _find_file)
        _tmp_prices = self.data_dir / f"prices_round_{round_num}_day_{day}.csv"
        _tmp_trades = self.data_dir / f"trades_round_{round_num}_day_{day}.csv"

        # Instead of symlinking, just call _run_day_from_data directly
        return [self._run_day_from_data(book_by_ts, trades_by_ts, round_num, day)]

    def _run_day_from_data(
        self,
        book_by_ts:   Dict,
        trades_by_ts: Dict,
        round_num:    int,
        day:          int,
    ) -> DayResult:
        """Core simulation — accepts pre-loaded data dicts."""
        timestamps = sorted(book_by_ts.keys())
        products   = sorted({sym for ts_book in book_by_ts.values() for sym in ts_book})
        listings   = {p: Listing(p, p, "SEASHELLS") for p in products}

        position:        Dict[Product, int]          = defaultdict(int)
        trader_data:     str                         = ""
        pnl_tracker                                  = PnLTracker()
        own_trades_prev: Dict[Symbol, List[Trade]]   = defaultdict(list)
        result = DayResult(round_num=round_num, day=day)

        for ts in timestamps:
            book    = book_by_ts[ts]
            mkt_trd = trades_by_ts.get(ts, {})

            state = TradingState(
                traderData    = trader_data,
                timestamp     = ts,
                listings      = listings,
                order_depths  = deepcopy(book),
                own_trades    = dict(own_trades_prev),
                market_trades = mkt_trd,
                position      = dict(position),
                observations  = Observation({}, {}),
            )

            orders: Dict[Symbol, List[Order]] = {}
            err_str = ""
            orders, _, trader_data, err_str, trader_log = _call_trader(
                self.trader, state, self.verbose
            )
            if err_str and self.verbose:
                print(f"[ERROR @ ts={ts}]\n{err_str}", file=sys.stderr)

            fills, new_pos = self._matcher.match(
                orders        = orders,
                book          = book,
                market_trades = mkt_trd,
                position      = position,
                pos_limits    = self.pos_limits,
                timestamp     = ts,
            )
            position = new_pos

            pnl_tracker.apply_fills(fills)
            mid_prices = {sym: m for sym in book
                          if (m := _mid(book[sym])) is not None}
            realized   = pnl_tracker.realized_copy()
            unrealized = pnl_tracker.unrealized(mid_prices)
            total_pnl  = {p: realized.get(p, 0.0) + unrealized.get(p, 0.0)
                          for p in set(realized) | set(unrealized)}

            if self.verbose and fills:
                for f in fills:
                    side = "BOT" if f.quantity > 0 else "SLD"
                    print(f"  ts={ts:>8}  {f.symbol:<20} {side} {abs(f.quantity):>5}@{f.price}")

            own_trades_prev = defaultdict(list)
            for f in fills:
                own_trades_prev[f.symbol].append(Trade(
                    symbol    = f.symbol,
                    price     = f.price,
                    quantity  = abs(f.quantity),
                    buyer     = "SUBMISSION" if f.quantity > 0 else None,
                    seller    = None if f.quantity > 0 else "SUBMISSION",
                    timestamp = ts,
                ))

            result.steps.append(TimestepResult(
                timestamp      = ts,
                fills          = fills,
                position       = dict(position),
                realized_pnl   = realized,
                unrealized_pnl = unrealized,
                total_pnl      = total_pnl,
                mid_prices     = mid_prices,
                trader_log     = trader_log,
                error          = err_str,
            ))

        return result

    def run_from_files(
        self,
        prices_path: str,
        trades_path: str | None = None,
        round_num:   int = 0,
        day:         int = 0,
    ) -> List[DayResult]:
        """
        Run directly from explicit file paths — bypasses all naming convention
        discovery. Use this when your files are just prices.csv / trades.csv.

        Example
        -------
            results = bt.run_from_files("data/prices.csv", "data/trades.csv")
        """
        p = Path(prices_path)
        if not p.exists():
            print(f"[backtester] prices file not found: {p}", file=sys.stderr)
            return []

        print(f"[backtester] prices → {p}", file=sys.stderr)
        book_by_ts = _load_prices(str(p))

        trades_by_ts: Dict = {}
        if trades_path:
            t = Path(trades_path)
            if t.exists():
                print(f"[backtester] trades  → {t}", file=sys.stderr)
                trades_by_ts = _load_trades(str(t))
            else:
                print(f"[backtester] trades file not found: {t} — passive fills disabled", file=sys.stderr)

        dr = self._run_day_from_data(book_by_ts, trades_by_ts, round_num, day)
        return [dr]

    def run(
        self,
        rounds: List[int] | None = None,
        days:   List[int] | None = None,
    ) -> List[DayResult]:
        """Run over rounds × days using file name discovery in data_dir."""
        if rounds is None:
            rounds = [0]
        if days is None:
            days = [-2, -1, 0]
        results: List[DayResult] = []
        for r in rounds:
            for d in days:
                dr = self._run_day(r, d)
                if dr:
                    results.append(dr)
        return results

    # ── log file writing ──────────────────────────────────────────────────────

    @staticmethod
    def _synthesise_log_line(
        step:     "TimestepResult",
        listings: Dict[Symbol, Listing],
    ) -> str:
        """
        Build a minimal but valid P4-format log line from backtester state.
        Used when trader_log is empty (trader has no Logger, or Logger failed).

        Format mirrors logger.flush() output exactly:
          [ state_compressed, orders_compressed, conversions, trader_data, lambda_log ]
        where state_compressed = [timestamp, traderData, listings, order_depths,
                                   own_trades, market_trades, position, observations]
        """
        # listings: [[symbol, product, denomination], ...]
        listings_c = [[l.symbol, l.product, l.denomination]
                      for l in listings.values()]

        # order depths: {symbol: [buy_orders, sell_orders]}
        # we don't store full book per-step; reconstruct from mid_prices only
        depths_c: Dict[str, list] = {}
        for sym in listings:
            depths_c[sym] = [{}, {}]   # empty book (fills already executed)

        # own_trades (fills this tick): [[sym, price, qty, buyer, seller, ts], ...]
        own_trades_c = [
            [f.symbol, f.price, abs(f.quantity),
             "SUBMISSION" if f.quantity > 0 else "",
             "" if f.quantity > 0 else "SUBMISSION",
             step.timestamp]
            for f in step.fills
        ]

        state_c = [
            step.timestamp,
            "",                          # traderData (not stored per-step)
            listings_c,
            depths_c,
            own_trades_c,
            [],                          # market_trades (not stored per-step)
            step.position,
            [{}, {}],                    # observations
        ]

        # activity log: include realized + unrealized pnl as a terse string
        pnl_parts = [f"{p}:{v:+.0f}" for p, v in sorted(step.total_pnl.items())]
        lambda_log = "pnl " + " ".join(pnl_parts) if pnl_parts else ""

        payload = [state_c, [], 0, "", lambda_log]
        return json.dumps(payload, cls=ProsperityEncoder, separators=(",", ":"))

    @staticmethod
    def write_logs(
        results:   List["DayResult"],
        path:      str  = "backtest.log",
        day_sep:   bool = True,
        synthesise: bool = True,
    ) -> None:
        """
        Write a Prosperity 4 compatible .log file.

        Two modes:
          • If the trader used logger.flush(), those captured lines are written
            verbatim — full state, orders, and lambda log.
          • If trader_log is empty (no Logger in trader), synthesises a valid
            log line from backtester state so the visualizer always has data.

        Compatible with jmerle's P4 visualizer at:
          https://jmerle.github.io/imc-prosperity-3-visualizer/

        Parameters
        ----------
        results    : List[DayResult] from bt.run() / bt.run_from_files()
        path       : output file path (default: backtest.log)
        day_sep    : write a comment header between days
        synthesise : if True (default), generate log lines for steps where the
                     trader produced no logger.flush() output
        """
        import json as json_mod

        out = Path(path)
        lines_written = 0
        synthesised   = 0

        # build a stable listings dict from the first non-empty step
        listings: Dict[str, Listing] = {}
        for dr in results:
            if dr.steps:
                for sym in dr.steps[0].mid_prices:
                    listings[sym] = Listing(sym, sym, "SEASHELLS")
                break

        with out.open("w", encoding="utf-8") as f:
            for dr in results:
                if day_sep:
                    f.write(f"# ── round={dr.round_num} day={dr.day} ──\n")
                for step in dr.steps:
                    log = step.trader_log
                    if log and log.strip():
                        f.write(log if log.endswith("\n") else log + "\n")
                        lines_written += 1
                    elif synthesise:
                        try:
                            line = Backtester._synthesise_log_line(step, listings)
                            f.write(line + "\n")
                            synthesised += 1
                        except Exception:
                            pass   # skip malformed step silently

        total = lines_written + synthesised
        src   = (f"{lines_written} from trader logger"
                 + (f", {synthesised} synthesised" if synthesised else ""))
        print(
            f"[backtester] Wrote {total} log lines ({src}) → {out.resolve()}",
            file=sys.stderr,
        )

    # ── summary reporting ─────────────────────────────────────────────────────

    @staticmethod
    def print_summary(results: List[DayResult]) -> None:
        if not results:
            print("No results.")
            return

        # Collect all products seen in mid_prices (even if PnL=0)
        all_products: set = set()
        for dr in results:
            for s in dr.steps:
                all_products.update(s.mid_prices.keys())

        if not all_products:
            print("No products found in data.")
            return

        products = sorted(all_products)
        col_w    = max(20, max(len(p) for p in products) + 2)

        print("\n" + "═" * 90)
        print("  PROSPERITY 4 BACKTEST SUMMARY")
        print("═" * 90)

        header = f"  {'Round/Day':<12}" + "".join(f"{p:>{col_w}}" for p in products) + f"{'TOTAL':>12}"
        print(header)
        print("─" * len(header))

        grand_total = 0.0
        grand_by_product: Dict[str, float] = defaultdict(float)

        for dr in results:
            pnl   = dr.final_pnl()
            total = dr.total()
            grand_total += total
            row_label = f"R{dr.round_num}/D{dr.day}"
            row = f"  {row_label:<12}"
            for p in products:
                v = pnl.get(p, 0.0)
                grand_by_product[p] += v
                color = "\033[32m" if v >= 0 else "\033[31m"
                reset = "\033[0m"
                row += f"{color}{v:>{col_w}.0f}{reset}"
            color = "\033[32m" if total >= 0 else "\033[31m"
            row += f"{color}{total:>12.0f}\033[0m"
            print(row)

            # fill stats
            n_fills  = sum(len(s.fills) for s in dr.steps)
            products_traded = set(f.symbol for s in dr.steps for f in s.fills)
            print(f"  {'':12}  fills={n_fills}  products traded: {', '.join(sorted(products_traded)) or 'none'}")

        print("─" * len(header))
        total_row = f"  {'GRAND TOTAL':<12}"
        for p in products:
            v = grand_by_product[p]
            color = "\033[32m" if v >= 0 else "\033[31m"
            total_row += f"{color}{v:>{col_w}.0f}\033[0m"
        color = "\033[32m" if grand_total >= 0 else "\033[31m"
        total_row += f"{color}{grand_total:>12.0f}\033[0m"
        print(total_row)
        print("═" * 90 + "\n")

    # ── optional matplotlib charts ────────────────────────────────────────────

    @staticmethod
    def plot(results: List[DayResult], products: List[str] | None = None) -> None:
        try:
            import matplotlib.pyplot as plt
            import matplotlib.gridspec as gridspec
        except ImportError:
            print("[backtester] matplotlib not available; skipping plots.")
            return

        if not results:
            return

        # aggregate across days
        all_products: set = set()
        for dr in results:
            for s in dr.steps:
                all_products.update(s.total_pnl.keys())

        if products:
            all_products = set(products) & all_products
        products_sorted = sorted(all_products)
        n = len(products_sorted)
        if n == 0:
            return

        fig = plt.figure(figsize=(14, 4 + 3 * n))
        gs  = gridspec.GridSpec(n + 1, 1, hspace=0.45)

        # ── cumulative total PnL across all products ──
        ax0 = fig.add_subplot(gs[0])
        ts_list, cum_list = [], []
        running_total = 0.0
        for dr in results:
            for s in dr.steps:
                ts_list.append(s.timestamp + dr.day * 1_000_000)
                running_total += sum(f.quantity * -f.price  # crude cash flow
                                     if False else 0
                                     for f in s.fills)
                cum_list.append(sum(s.total_pnl.values()))
        ax0.plot(cum_list, lw=1.5, color="#00c8ff")
        ax0.axhline(0, color="white", lw=0.4, alpha=0.4)
        ax0.set_title("Total PnL (realised + unrealised MTM)", fontsize=9)
        ax0.set_facecolor("#0d1117"); fig.set_facecolor("#0d1117")
        ax0.tick_params(colors="grey", labelsize=7)
        ax0.spines[:].set_color("#333")

        # ── per-product total PnL ──
        for i, prod in enumerate(products_sorted):
            ax = fig.add_subplot(gs[i + 1])
            vals = []
            for dr in results:
                for s in dr.steps:
                    vals.append(s.total_pnl.get(prod, 0.0))
            color = plt.cm.tab10(i % 10)
            ax.plot(vals, lw=1.2, color=color)
            ax.axhline(0, color="white", lw=0.4, alpha=0.4)
            ax.set_title(f"{prod}  PnL", fontsize=9)
            ax.set_facecolor("#0d1117")
            ax.tick_params(colors="grey", labelsize=7)
            ax.spines[:].set_color("#333")

        plt.suptitle("Prosperity 4 — Strategy Backtest", color="white",
                     fontsize=12, y=1.01)
        plt.tight_layout()
        plt.savefig("backtest_results.png", dpi=150, bbox_inches="tight",
                    facecolor="#0d1117")
        plt.show()
        print("[backtester] Plot saved to backtest_results.png")