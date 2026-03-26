# Prosperity 4 Backtester

Zero-dependency Python backtester for IMC Prosperity 4. Mirrors the official
datamodel exactly so you can develop locally and drop-in submit.

**Round 0 (tutorial) products confirmed:** `EMERALDS` + `TOMATOES`
Round 1+ products TBD — engine is product-agnostic, just add strategies in `trader.py`.

## Files

| File | Purpose |
|------|---------|
| `datamodel.py` | Exact Prosperity 4 datamodel — **do not modify** |
| `backtester.py` | Core engine: CSV loader, order matching, FIFO PnL, summary |
| `trader.py` | Strategy implementations + `Trader` class to submit |
| `run_backtest.py` | CLI entry point + synthetic data generator |

## Quickstart

### With synthetic data (no CSVs needed yet)
```bash
python run_backtest.py --demo --rounds 0
```

### With real IMC round 0 CSVs
Drop `prices_round_0_day_Y.csv` and `trades_round_0_day_Y.csv` in `data/`, then:
```bash
python run_backtest.py --rounds 0 --days="-2,-1,0"
```

### Verbose fills
```bash
python run_backtest.py --demo --rounds 0 --verbose
```

### Matplotlib charts
```bash
pip install matplotlib
python run_backtest.py --demo --rounds 0 --plot
```

## Strategy Architecture

```
Trader.run(state: TradingState)
  ├── FairValueStrategy      → EMERALDS (stable 10,000 peg, like P3 RAINFOREST_RESIN)
  ├── DualEMAMarketMaker     → TOMATOES (regime-aware MM, like P3 KELP)
  └── BasketArbStrategy      → (placeholder — enable when multi-leg products arrive)
```

### EMERALDS — FairValueStrategy
EMERALDS is the classic "known fair value" product. The peg appears to be 10,000.
- **Takes** aggressively any ask < 10000 or bid > 10000
- **Posts** passive limit orders at 9999 / 10001
- Near-zero risk, consistent daily income

### TOMATOES — DualEMAMarketMaker
TOMATOES appears mean-reverting around a drifting level (like P3 KELP / P2 STARFRUIT).
- EMA-fast (span=8) vs EMA-slow (span=50) determines regime
- Uptrend → lean bids, skew ask up; downtrend → lean offers, skew bid down
- Spread widens proportionally with rolling realised vol
- Inventory-aware sizing (bid_size shrinks as position goes long, and vice versa)

**Tune `fast_span`, `slow_span`, `base_spread` once you have real P4 TOMATOES data.**

## Adding New Round Products

```python
# In trader.py Trader.__init__():
self._strategies["NEW_PRODUCT"] = DualEMAMarketMaker("NEW_PRODUCT", pos_limit=100, ...)

# In run_backtest.py and backtester.py calls:
position_limits = {"EMERALDS": 50, "TOMATOES": 50, "NEW_PRODUCT": 100}
```

## Basket Arb (when multi-leg products arrive)

```python
self._basket_arb = BasketArbStrategy(
    basket_symbol = "COSMIC_BASKET",
    components    = {"STARDUST": 3, "NEBULA": 2, "VOID_CRYSTAL": 1},
    pos_limit     = 60,
    threshold     = 3.0,
)
```

## Fill Model

Orders are matched against the **historical** order book snapshot at each timestamp.

- **BUY @ P**: fills against all historical asks ≤ P (ascending price order)
- **SELL @ P**: fills against all historical bids ≥ P (descending price order)
- Position limits enforced pre-fill; excess clipped (matches Prosperity's behaviour)
- No interaction with other teams' algos

## PnL Accounting

- **Realized**: FIFO across fills (closes longs/shorts against oldest open leg)
- **Unrealized**: mark-to-market at VWAP mid each tick
- **Total** = Realized + Unrealized (matches Prosperity's own P&L display)

## Known: Update When P4 Wiki Drops

- [ ] Confirm EMERALDS fair value (assumed 10,000)
- [ ] Confirm TOMATOES position limit (assumed 50)
- [ ] Confirm TOMATOES price characteristics (mean-reverting vs trending)
- [ ] Add Round 1 products as they're revealed
