# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "numpy", "matplotlib"]
# ///
"""Plot price with regime overlays from Markov analysis results."""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    ts_col = None
    for c in df.columns:
        if c.lower() in ("timestamp", "date", "time", "datetime"):
            ts_col = c
            break
    if ts_col is None:
        ts_col = df.columns[0]
    df[ts_col] = pd.to_datetime(df[ts_col], utc=True, errors="coerce")
    df = df.dropna(subset=[ts_col]).sort_values(ts_col)
    return df


def label_regimes(close: pd.Series, window: int, threshold: float) -> pd.Series:
    rolling_return = close.pct_change(window)
    labels = pd.Series(1, index=close.index, dtype=int)  # Sideways
    labels[rolling_return > threshold] = 2  # Bull
    labels[rolling_return < -threshold] = 0  # Bear
    return labels.loc[rolling_return.notna()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="Price CSV")
    parser.add_argument("--window", type=int, default=20)
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument("--output", default="regime_plot.png")
    parser.add_argument("--limit", type=int, default=None, help="Only plot last N bars")
    args = parser.parse_args()

    df = load_csv(args.csv)
    cols = {c.lower().strip(): c for c in df.columns}
    close_col = cols.get("close", cols.get("adj close", cols.get("price", None)))
    if close_col is None:
        numeric = df.select_dtypes("number").columns
        close_col = numeric[0] if len(numeric) else df.columns[1]

    ts_col = df.columns[0]
    df = df.set_index(ts_col).sort_index()
    close = df[close_col].dropna()

    labels = label_regimes(close, window=args.window, threshold=args.threshold)

    if args.limit:
        close = close.iloc[-args.limit:]
        labels = labels.iloc[-args.limit:]

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True,
                              gridspec_kw={"height_ratios": [3, 1, 1]})

    # Price with regime background
    ax = axes[0]
    bull_mask = labels == 2
    bear_mask = labels == 0
    side_mask = labels == 1

    ax.fill_between(close.index, close.min() * 0.99, close.max() * 1.01,
                    where=bull_mask.reindex(close.index, method="ffill").fillna(False),
                    color="green", alpha=0.08, label="Bull regime")
    ax.fill_between(close.index, close.min() * 0.99, close.max() * 1.01,
                    where=bear_mask.reindex(close.index, method="ffill").fillna(False),
                    color="red", alpha=0.08, label="Bear regime")
    ax.plot(close.index, close.values, color="black", linewidth=0.8, label="Close")
    ax.set_title(f"Markov Regime Analysis — {Path(args.csv).stem}\n"
                 f"window={args.window}, threshold={args.threshold}")
    ax.set_ylabel("Price")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)

    # Regime labels
    ax2 = axes[1]
    regime_map = labels.reindex(close.index, method="ffill").fillna(1).values
    colors = np.where(regime_map == 2, "green", np.where(regime_map == 0, "red", "gray"))
    ax2.scatter(close.index, regime_map, c=colors, s=1, alpha=0.6)
    ax2.set_ylim(-0.5, 2.5)
    ax2.set_yticks([0, 1, 2])
    ax2.set_yticklabels(["Bear", "Sideways", "Bull"])
    ax2.set_ylabel("Regime")
    ax2.grid(True, alpha=0.3)

    # Rolling return
    ax3 = axes[2]
    rolling = close.pct_change(args.window).loc[close.index]
    ax3.plot(close.index, rolling * 100, color="blue", linewidth=0.5)
    ax3.axhline(y=args.threshold * 100, color="green", linestyle="--", alpha=0.5)
    ax3.axhline(y=-args.threshold * 100, color="red", linestyle="--", alpha=0.5)
    ax3.set_ylabel(f"{args.window}-bar Return %")
    ax3.set_xlabel("Time")
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(args.output, dpi=150)
    print(f"Plot saved: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
