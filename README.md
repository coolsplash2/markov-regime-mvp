# Markov Regime Trading — MVP

A working MVP of Roan's (@RohOnChain) Markov regime detection strategy, adapted
for 1-minute ES futures data and built with Claude Code.

Based on Lewis Jackson's video: *"I Re-Created A Quant Trading Strategy With
Claude Code (Insanely Cool)"*

Original framework: https://github.com/jackson-video-resources/markov-hedge-fund-method

## What It Does

- Labels every bar as **Bull**, **Bear**, or **Sideways** from trailing returns
- Builds a **3×3 Markov transition matrix** (MLE counting)
- **Forecasts** n-steps ahead via matrix power (Chapman-Kolmogorov)
- Computes **stationary distribution** (long-run regime mix)
- Emits a **signal**: `bull_prob − bear_prob` in [-1, 1]
- **Walk-forward backtest** with no lookahead
- Optional **Hidden Markov Model** via hmmlearn

## Files

| File | Purpose |
|------|---------|
| `markov_regime.py` | Core regime detection + CLI |
| `aggregate_bars.py` | Aggregate 1m bars → daily/hourly for analysis |
| `plot_regimes.py` | Visualize price + regime overlays |

## Quick Start

```bash
# Aggregate 1m bars to daily
cd markov-regime-mvp
uv run aggregate_bars.py \
  --input "/path/to/ES_1m_*.csv" \
  --timeframe 1D \
  --output ES_daily.csv

# Run regime analysis (±2% threshold works better for daily futures)
uv run markov_regime.py \
  --csv ES_daily.csv \
  --window 20 \
  --threshold 0.02

# Plot last 500 bars
uv run plot_regimes.py \
  --csv ES_daily.csv \
  --window 20 \
  --threshold 0.02 \
  --limit 500 \
  --output regime_plot.png
```

## Key Parameters

- `--window N` — trailing N-bar return for regime labeling
- `--threshold X` — ±X cutoff for Bull/Bear (default 0.05 = ±5%)
- `--min-train N` — bars required before walk-forward starts

For **daily futures**, try `--threshold 0.02` (±2%). For **1-minute intraday**, try
`--window 60 --threshold 0.005` (±0.5% over 1 hour).

## Using As a Signal Filter

```python
import subprocess, json

r = json.loads(subprocess.check_output([
    "uv", "run", "markov_regime.py",
    "--csv", "ES_daily.csv", "--json"
]))

# Only take longs when regime agrees
if my_strategy_says_long and r["signal"] > 0:
    enter_long()
elif my_strategy_says_long and r["signal"] <= 0:
    skip()  # regime disagrees → stand down
```

## Data

Uses your local 1-minute ES futures bars (e.g.
`/Users/maurice/Desktop/ESML/ES_continuous_1m/`).

Expected CSV format:
```
timestamp,open,high,low,close,volume
2025-01-01T23:00:00+00:00,6169.75,6170.25,6163.75,6166.0,1369
```

## Disclaimers

- Backtests are historical, not forward-looking
- HMM Baum-Welch finds local maxima — fit multiple random seeds for production
- This is educational, not trading advice
