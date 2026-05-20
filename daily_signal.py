# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "numpy"]
# ///
"""Generate a daily Markov regime signal for ES futures.

Usage:
    python daily_signal.py --csv /path/to/hourly_or_daily_data.csv

Returns a single line JSON with current regime and signal for easy parsing
by other scripts or dashboards.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import numpy as np


STATES = ["Bear", "Sideways", "Bull"]


def load_csv(path: str) -> pd.Series:
    df = pd.read_csv(path)
    cols = {c.lower().strip(): c for c in df.columns}
    ts_col = None
    for key in ("timestamp", "date", "time", "datetime"):
        if key in cols:
            ts_col = cols[key]
            break
    if ts_col is None:
        ts_col = df.columns[0]

    close_col = None
    for key in ("close", "adj close", "adj_close", "price", "last"):
        if key in cols:
            close_col = cols[key]
            break
    if close_col is None:
        numeric = df.select_dtypes("number").columns.tolist()
        numeric = [c for c in numeric if c != ts_col]
        close_col = numeric[0] if len(numeric) == 1 else df.columns[1]

    df[ts_col] = pd.to_datetime(df[ts_col], utc=True, errors="coerce")
    df = df.dropna(subset=[ts_col]).sort_values(ts_col)
    close = pd.Series(
        pd.to_numeric(df[close_col], errors="coerce").to_numpy(),
        index=pd.DatetimeIndex(df[ts_col]),
        name=Path(path).stem,
    ).dropna()
    return close


def analyze(close: pd.Series, window: int = 20, threshold: float = 0.02) -> dict:
    rolling_return = close.pct_change(window)
    labels = pd.Series(1, index=close.index, dtype=int)
    labels[rolling_return > threshold] = 2
    labels[rolling_return < -threshold] = 0
    labels = labels.loc[rolling_return.notna()]

    # Transition matrix
    counts = np.zeros((3, 3), dtype=float)
    arr = np.asarray(labels, dtype=int)
    for i in range(len(arr) - 1):
        counts[arr[i], arr[i + 1]] += 1.0
    row_sums = counts.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    P = counts / row_sums

    # Stationary
    eigvals, eigvecs = np.linalg.eig(P.T)
    idx = np.argmin(np.abs(eigvals - 1.0))
    vec = np.abs(np.real(eigvecs[:, idx]))
    pi = vec / vec.sum()

    current_state = int(arr[-1])
    signal = float(P[current_state, 2] - P[current_state, 0])

    return {
        "timestamp": str(close.index[-1]),
        "price": float(close.iloc[-1]),
        "regime": STATES[current_state],
        "signal": round(signal, 4),
        "p_bull": round(float(P[current_state, 2]), 4),
        "p_bear": round(float(P[current_state, 0]), 4),
        "p_sideways": round(float(P[current_state, 1]), 4),
        "persistence_bull": round(float(P[2, 2]), 4),
        "persistence_bear": round(float(P[0, 0]), 4),
        "stationary_bull": round(float(pi[2]), 4),
        "stationary_bear": round(float(pi[0]), 4),
        "window": window,
        "threshold": threshold,
        "bars": int(len(close)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--window", type=int, default=20)
    parser.add_argument("--threshold", type=float, default=0.02)
    parser.add_argument("--alert", action="store_true", help="Only output when regime changes")
    args = parser.parse_args()

    close = load_csv(args.csv)
    result = analyze(close, window=args.window, threshold=args.threshold)

    if args.alert:
        # Simple state file to track regime changes
        state_file = Path(".regime_state")
        prev = None
        if state_file.exists():
            prev = state_file.read_text().strip()
        current = result["regime"]
        if prev != current:
            state_file.write_text(current)
            print(json.dumps({**result, "regime_changed": True}))
        else:
            print(json.dumps({**result, "regime_changed": False}))
    else:
        print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
