"""
trader.py — Prosperity 4 trader

Round 0 (tutorial) products confirmed:
  • EMERALDS   : stable peg at 10,000 (analogue of P3 RAINFOREST_RESIN / P2 AMETHYSTS)
  • TOMATOES   : mean-reverting noisy product (analogue of P3 KELP / P2 STARFRUIT)

Round 1+ products TBD — add strategies as each round is revealed.

The Trader.run() method returns the P4 standard tuple:
    (orders: Dict[str, List[Order]], conversions: int, traderData: str)

traderData is JSON-serialised and persisted across ticks (state store).
"""
from __future__ import annotations

import json
import math
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

from datamodel import Order, OrderDepth, TradingState


# ─── helpers ─────────────────────────────────────────────────────────────────

def best_bid(od: OrderDepth) -> Optional[int]:
    return max(od.buy_orders) if od.buy_orders else None

def best_ask(od: OrderDepth) -> Optional[int]:
    return min(od.sell_orders) if od.sell_orders else None

def mid(od: OrderDepth) -> Optional[float]:
    b, a = best_bid(od), best_ask(od)
    return (b + a) / 2.0 if b and a else None

def vwap_mid(od: OrderDepth) -> Optional[float]:
    """Volume-weighted mid from the top-3 levels each side."""
    buy  = od.buy_orders
    sell = od.sell_orders
    if not buy or not sell:
        return None
    bid_vwap = sum(p * q for p, q in buy.items())  / sum(buy.values())
    ask_vwap = sum(p * abs(q) for p, q in sell.items()) / sum(abs(q) for q in sell.values())
    return (bid_vwap + ask_vwap) / 2.0

def spread(od: OrderDepth) -> Optional[int]:
    b, a = best_bid(od), best_ask(od)
    return a - b if b and a else None


# ─── per-product state (stored in traderData JSON) ───────────────────────────

class EMA:
    def __init__(self, span: int, init_val: Optional[float] = None) -> None:
        self.alpha = 2.0 / (span + 1)
        self.val   = init_val

    def update(self, x: float) -> float:
        if self.val is None:
            self.val = x
        else:
            self.val = self.alpha * x + (1 - self.alpha) * self.val
        return self.val

    def to_dict(self) -> Dict:
        return {"alpha": self.alpha, "val": self.val}

    @classmethod
    def from_dict(cls, d: Dict) -> "EMA":
        span = round(2 / d["alpha"] - 1)
        e = cls(span, d["val"])
        e.alpha = d["alpha"]
        return e


# ─── strategy base ────────────────────────────────────────────────────────────

class Strategy:
    """Override generate_orders(); the Trader calls it each tick."""
    def __init__(self, symbol: str, pos_limit: int) -> None:
        self.symbol    = symbol
        self.pos_limit = pos_limit

    def generate_orders(
        self, od: OrderDepth, position: int, state: TradingState
    ) -> List[Order]:
        return []

    def save(self) -> Dict:
        return {}

    def load(self, d: Dict) -> None:
        pass


# ─── Strategy 1: known fair-value mean reversion ─────────────────────────────

class FairValueStrategy(Strategy):
    """
    If best ask < fair_value  → buy aggressively (market taking)
    If best bid > fair_value  → sell aggressively (market taking)
    Also post limit orders at fair_value ± 1 for passive income.
    """
    def __init__(self, symbol: str, pos_limit: int, fair_value: float) -> None:
        super().__init__(symbol, pos_limit)
        self.fv = fair_value

    def generate_orders(self, od, position, state):
        orders: List[Order] = []
        fv = self.fv
        ba = best_ask(od)
        bb = best_bid(od)
        remain_buy  = self.pos_limit - position
        remain_sell = self.pos_limit + position

        # --- aggressive takes ---
        if ba and ba < fv and remain_buy > 0:
            for px in sorted(od.sell_orders):
                if px >= fv:
                    break
                vol = min(abs(od.sell_orders[px]), remain_buy)
                if vol > 0:
                    orders.append(Order(self.symbol, px, vol))
                    remain_buy -= vol

        if bb and bb > fv and remain_sell > 0:
            for px in sorted(od.buy_orders, reverse=True):
                if px <= fv:
                    break
                vol = min(od.buy_orders[px], remain_sell)
                if vol > 0:
                    orders.append(Order(self.symbol, px, -vol))
                    remain_sell -= vol

        # --- passive quotes at fv ± 1 ---
        q = min(10, remain_buy)
        if q > 0:
            orders.append(Order(self.symbol, int(fv) - 1, q))
        q = min(10, remain_sell)
        if q > 0:
            orders.append(Order(self.symbol, int(fv) + 1, -q))

        return orders


# ─── Strategy 2: dual-EMA regime-aware market maker ──────────────────────────

class DualEMAMarketMaker(Strategy):
    """
    EMA-fast tracks signal; EMA-slow is regime reference.
    Regime:
      fast > slow + threshold → UPTREND  → lean bids, skew ask up
      fast < slow - threshold → DOWNTREND → lean asks, skew bid down
      else                    → NEUTRAL  → symmetric quotes

    Spread is widened proportionally to realised vol (rolling std of mid returns).
    """
    def __init__(
        self,
        symbol:       str,
        pos_limit:    int,
        fast_span:    int   = 8,
        slow_span:    int   = 50,
        base_spread:  float = 2.0,
        vol_window:   int   = 30,
        regime_thresh: float = 1.5,
    ) -> None:
        super().__init__(symbol, pos_limit)
        self.ema_fast      = EMA(fast_span)
        self.ema_slow      = EMA(slow_span)
        self.base_spread   = base_spread
        self.vol_window    = vol_window
        self.regime_thresh = regime_thresh
        self._mids: Deque[float] = deque(maxlen=vol_window)

    def _realised_vol(self) -> float:
        if len(self._mids) < 5:
            return 0.0
        returns = [self._mids[i] - self._mids[i-1]
                   for i in range(1, len(self._mids))]
        n   = len(returns)
        mu  = sum(returns) / n
        var = sum((r - mu)**2 for r in returns) / n
        return math.sqrt(var)

    def generate_orders(self, od, position, state):
        m = vwap_mid(od) or mid(od)
        if m is None:
            return []

        self._mids.append(m)
        fast = self.ema_fast.update(m)
        slow = self.ema_slow.update(m)
        vol  = self._realised_vol()

        # dynamic half-spread
        half_spread = max(1.0, self.base_spread + vol * 0.5)

        # regime skew: lean into the trend (inventory-aware)
        diff  = fast - slow
        skew  = 0.0
        if abs(diff) > self.regime_thresh:
            skew = 0.5 * math.copysign(1, diff) * min(abs(diff), 5.0)

        bid_px = math.floor(m - half_spread + skew)
        ask_px = math.ceil(m  + half_spread + skew)

        # scale size inversely with position risk
        pos_ratio = position / self.pos_limit if self.pos_limit else 0
        base_size = max(1, self.pos_limit // 5)
        bid_size  = max(1, round(base_size * (1 - pos_ratio)))
        ask_size  = max(1, round(base_size * (1 + pos_ratio)))

        remain_buy  = self.pos_limit - position
        remain_sell = self.pos_limit + position
        bid_size    = min(bid_size, remain_buy)
        ask_size    = min(ask_size, remain_sell)

        orders: List[Order] = []
        if bid_size > 0:
            orders.append(Order(self.symbol, bid_px, bid_size))
        if ask_size > 0:
            orders.append(Order(self.symbol, ask_px, -ask_size))
        return orders

    def save(self) -> Dict:
        return {
            "ema_fast": self.ema_fast.to_dict(),
            "ema_slow": self.ema_slow.to_dict(),
            "mids":     list(self._mids),
        }

    def load(self, d: Dict) -> None:
        if "ema_fast" in d:
            self.ema_fast = EMA.from_dict(d["ema_fast"])
        if "ema_slow" in d:
            self.ema_slow = EMA.from_dict(d["ema_slow"])
        if "mids" in d:
            self._mids = deque(d["mids"], maxlen=self.vol_window)


# ─── Strategy 3: momentum / trend follower ───────────────────────────────────

class EMACrossoverStrategy(Strategy):
    """
    Crossover signal:
      fast > slow + eps → long signal  → buy up to pos_limit
      fast < slow - eps → short signal → sell down to -pos_limit
    Orders are placed as aggressive takes (crosses the spread).
    """
    def __init__(
        self,
        symbol:     str,
        pos_limit:  int,
        fast_span:  int   = 10,
        slow_span:  int   = 40,
        eps:        float = 0.3,
        order_frac: float = 0.2,   # fraction of remaining capacity per tick
    ) -> None:
        super().__init__(symbol, pos_limit)
        self.ema_fast   = EMA(fast_span)
        self.ema_slow   = EMA(slow_span)
        self.eps        = eps
        self.order_frac = order_frac

    def generate_orders(self, od, position, state):
        m = mid(od)
        if m is None:
            return []

        fast = self.ema_fast.update(m)
        slow = self.ema_slow.update(m)

        orders: List[Order] = []
        if fast > slow + self.eps:
            # bullish: buy
            capacity = self.pos_limit - position
            size = max(1, round(capacity * self.order_frac))
            if size > 0 and best_ask(od):
                orders.append(Order(self.symbol, best_ask(od), size))
        elif fast < slow - self.eps:
            # bearish: sell
            capacity = self.pos_limit + position
            size = max(1, round(capacity * self.order_frac))
            if size > 0 and best_bid(od):
                orders.append(Order(self.symbol, best_bid(od), -size))
        return orders

    def save(self) -> Dict:
        return {
            "ema_fast": self.ema_fast.to_dict(),
            "ema_slow": self.ema_slow.to_dict(),
        }

    def load(self, d: Dict) -> None:
        if "ema_fast" in d:
            self.ema_fast = EMA.from_dict(d["ema_fast"])
        if "ema_slow" in d:
            self.ema_slow = EMA.from_dict(d["ema_slow"])


# ─── Strategy 4: ETF / basket arbitrage ──────────────────────────────────────

class BasketArbStrategy:
    """
    Trades the spread between a basket and its synthetic value.
    basket_value = sum(weight_i * mid(component_i))
    If basket_mid > synthetic + threshold → sell basket, buy legs
    If basket_mid < synthetic - threshold → buy  basket, sell legs
    """
    def __init__(
        self,
        basket_symbol:  str,
        components:     Dict[str, float],   # {symbol: weight}
        pos_limit:      int,
        threshold:      float = 2.0,
        order_size:     int   = 2,
    ) -> None:
        self.basket   = basket_symbol
        self.comps    = components
        self.pos_limit = pos_limit
        self.thresh   = threshold
        self.size     = order_size

    def generate_orders(
        self,
        order_depths: Dict[str, OrderDepth],
        positions:    Dict[str, int],
    ) -> Dict[str, List[Order]]:
        basket_od = order_depths.get(self.basket)
        if not basket_od:
            return {}

        basket_mid_val = mid(basket_od)
        if basket_mid_val is None:
            return {}

        synthetic = 0.0
        for sym, w in self.comps.items():
            od = order_depths.get(sym)
            if od is None:
                return {}
            m = mid(od)
            if m is None:
                return {}
            synthetic += w * m

        spread_val = basket_mid_val - synthetic
        result: Dict[str, List[Order]] = {self.basket: [], **{s: [] for s in self.comps}}

        basket_pos = positions.get(self.basket, 0)

        if spread_val > self.thresh:
            # basket overpriced → sell basket, buy legs
            if self.pos_limit + basket_pos >= self.size:
                if best_bid(basket_od):
                    result[self.basket].append(Order(self.basket, best_bid(basket_od), -self.size))
            for sym, w in self.comps.items():
                od   = order_depths[sym]
                comp_size = round(self.size * w)
                if comp_size > 0 and best_ask(od):
                    result[sym].append(Order(sym, best_ask(od), comp_size))

        elif spread_val < -self.thresh:
            # basket underpriced → buy basket, sell legs
            if self.pos_limit - basket_pos >= self.size:
                if best_ask(basket_od):
                    result[self.basket].append(Order(self.basket, best_ask(basket_od), self.size))
            for sym, w in self.comps.items():
                od   = order_depths[sym]
                comp_size = round(self.size * w)
                if comp_size > 0 and best_bid(od):
                    result[sym].append(Order(sym, best_bid(od), -comp_size))

        return result


# ─── Trader (main entry point) ────────────────────────────────────────────────

class Trader:
    """
    P4 Round 0 products: EMERALDS + TOMATOES
    Position limits: 50 each (P3 round-1 analogy — UPDATE once the P4 wiki confirms)

    Mapping to strategy:
      EMERALDS → FairValueStrategy   (peg at 10,000 like P3 RAINFOREST_RESIN)
      TOMATOES → DualEMAMarketMaker  (mean-reverting noisy process like P3 KELP)

    For later rounds: instantiate additional strategies here and register them.
    """

    POSITION_LIMITS: Dict[str, int] = {
        # ── Round 0 (tutorial) ────────────────────────────────────────────────
        "EMERALDS":  80,
        "TOMATOES":  80,
        # ── Round 1+ (TBD — fill in as each round is revealed) ───────────────
        # "PRODUCT_X": 100,
    }

    def __init__(self) -> None:
        self._strategies: Dict[str, Strategy] = {
            # EMERALDS: classic peg market-maker.
            # Aggressively takes any mispricing, passively quotes fv±1.
            # fv=10000 is the standard P4 peg value — confirm in round 0 data.
            "EMERALDS": FairValueStrategy(
                "EMERALDS", pos_limit=80, fair_value=10_000
            ),
            # TOMATOES: regime-aware market maker.
            # fast EMA(8) vs slow EMA(50) determines directional lean.
            # Spread widens when realised vol spikes.
            # Tune fast_span/slow_span/base_spread once you have P4 price data.
            "TOMATOES": DualEMAMarketMaker(
                "TOMATOES",
                pos_limit      = 80,
                fast_span      = 8,
                slow_span      = 50,
                base_spread    = 2.0,
                vol_window     = 30,
                regime_thresh  = 1.5,
            ),
        }
        # Basket arb — placeholder for when multi-leg products arrive
        self._basket_arb: Optional[BasketArbStrategy] = None

    # ── state serialisation ───────────────────────────────────────────────────

    def _save_state(self) -> str:
        state: Dict[str, Any] = {}
        for sym, strat in self._strategies.items():
            state[sym] = strat.save()
        return json.dumps(state)

    def _load_state(self, s: str) -> None:
        if not s:
            return
        try:
            data = json.loads(s)
            for sym, strat in self._strategies.items():
                if sym in data:
                    strat.load(data[sym])
        except Exception:
            pass

    # ── main run method ───────────────────────────────────────────────────────

    def run(
        self, state: TradingState
    ) -> Tuple[Dict[str, List[Order]], int, str]:

        self._load_state(state.traderData)

        orders: Dict[str, List[Order]] = {}

        # ── per-product strategies ────────────────────────────────────────────
        for sym, strat in self._strategies.items():
            od  = state.order_depths.get(sym)
            pos = state.position.get(sym, 0)
            if od:
                sym_orders = strat.generate_orders(od, pos, state)
                if sym_orders:
                    orders[sym] = sym_orders

        # ── basket arb (multi-product) ────────────────────────────────────────
        if self._basket_arb:
            basket_orders = self._basket_arb.generate_orders(
                state.order_depths, state.position
            )
            for sym, o_list in basket_orders.items():
                if o_list:
                    orders.setdefault(sym, []).extend(o_list)

        conversions = 0
        return orders, conversions, self._save_state()