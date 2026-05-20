# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "numpy"]
# ///
"""Aggregate 1-minute futures bars into higher timeframes for Markov regime analysis.

Usage:
    python aggregate_bars.py --input /path/to/ES_1m_*.csv --timeframe 1D --output ES_daily.csv
    python aggregate_bars.py --input /path/to/ES_1m_*.csv --timeframe 60min --output ES_hourly.csv
"""

import argparse
import glob
import sys
from pathlib import Path

import pandas as pd
import numpy as np


def load_and_combine(patterns: list[str]) -> pd.DataFrame:
    """Load multiple CSV files matching glob patterns and combine."""
    files = []
    for pat in patterns:
        files.extend(glob.glob(pat))
    files = sorted(set(files))
    if not files:
        raise RuntimeError(f"No files matched patterns: {patterns}")

    dfs = []
    for f in files:
        print(f"  Loading {f}...", file=sys.stderr)
        df = pd.read_csv(f)
        # Parse timestamp
        ts_col = None
        for c in df.columns:
            if c.lower() in ("timestamp", "date", "time", "datetime"):
                ts_col = c
                break
        if ts_col is None:
            ts_col = df.columns[0]
        df[ts_col] = pd.to_datetime(df[ts_col], utc=True, errors="coerce")
        df = df.dropna(subset=[ts_col]).sort_values(ts_col)
        dfs.append(df)

    combined = pd.concat(dfs, ignore_index=True)
    combined = combined.sort_values(ts_col).reset_index(drop=True)
    return combined


def aggregate(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Aggregate OHLCV to target timeframe."""
    ts_col = df.columns[0]  # timestamp
    df = df.copy()
    df = df.set_index(ts_col)

    # Identify OHLCV columns
    cols_lower = {c.lower(): c for c in df.columns}
    o = cols_lower.get("open", None)
    h = cols_lower.get("high", None)
    l = cols_lower.get("low", None)
    c = cols_lower.get("close", None)
    v = cols_lower.get("volume", None)

    agg = {}
    if o:
        agg[o] = "first"
    if h:
        agg[h] = "max"
    if l:
        agg[l] = "min"
    if c:
        agg[c] = "last"
    if v:
        agg[v] = "sum"

    if not agg:
        raise RuntimeError(f"No recognizable OHLCV columns. Found: {list(df.columns)}")

    resampled = df.resample(timeframe).agg(agg)
    resampled = resampled.dropna()
    resampled = resampled.reset_index()
    return resampled


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", nargs="+", required=True, help="Glob patterns for input CSVs")
    parser.add_argument("--timeframe", default="1D", help="Pandas resample rule (1D, 60min, 4H, etc.)")
    parser.add_argument("--output", required=True, help="Output CSV path")
    args = parser.parse_args()

    df = load_and_combine(args.input)
    print(f"  Combined {len(df)} rows", file=sys.stderr)
    out = aggregate(df, args.timeframe)
    print(f"  Aggregated to {len(out)} {args.timeframe} bars", file=sys.stderr)
    out.to_csv(args.output, index=False)
    print(f"  Written: {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
