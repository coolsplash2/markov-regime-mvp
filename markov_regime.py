# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pandas", "scipy", "matplotlib", "hmmlearn"]
# ///
"""Markov regime detection for intraday/futures data — 1-minute bars adapted.

This is an MVP of Roan's (@RohOnChain) Markov regime framework, adapted for
1-minute ES futures bars and composable as a signal or risk filter.

Features:
- Label regimes (Bull / Bear / Sideways) from rolling returns on any bar size
- Build 3x3 transition matrix (MLE counting)
- n-step forecast via matrix power (Chapman-Kolmogorov)
- Stationary distribution (long-run regime mix)
- Walk-forward backtest with no lookahead
- Optional Hidden Markov Model (hmmlearn)
- Signal: bull_prob - bear_prob in [-1, 1]

Adapted from: https://github.com/jackson-video-resources/markov-hedge-fund-method
Framework: Roan. Plugin by Lewis Jackson. This MVP by Jeffrey for Maurice.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# State indices: 0 = Bear, 1 = Sideways, 2 = Bull
STATES = ["Bear", "Sideways", "Bull"]

# Configurable defaults
DEFAULT_WINDOW = 20      # bars (20 min on 1m data — tune for timeframe)
DEFAULT_THRESHOLD = 0.05  # ±5% rolling return
DEFAULT_MIN_TRAIN = 252  # min bars before backtest starts


def load_csv(path: str) -> pd.Series:
    """Load price data from CSV. Expects timestamp + close at minimum.

    Auto-detects common column names for date/time and close/price.
    """
    df = pd.read_csv(path)
    if df.empty:
        raise RuntimeError(f"{path} is empty.")

    # Find date column
    cols_lower = {c.lower().strip(): c for c in df.columns}
    date_col = None
    for key in ("timestamp", "date", "time", "datetime"):
        if key in cols_lower:
            date_col = cols_lower[key]
            break
    if date_col is None:
        date_col = df.columns[0]  # fallback to first column

    # Find close column
    close_col = None
    for key in ("close", "adj close", "adj_close", "price", "last"):
        if key in cols_lower:
            close_col = cols_lower[key]
            break
    if close_col is None:
        numeric = df.select_dtypes("number").columns.tolist()
        numeric = [c for c in numeric if c != date_col]
        if len(numeric) == 1:
            close_col = numeric[0]
        else:
            raise RuntimeError(
                f"Could not find close column in {path}. "
                f"Need one of: close, adj close, price, last. "
                f"Saw: {list(df.columns)}"
            )

    df = df[[date_col, close_col]].copy()
    df[date_col] = pd.to_datetime(df[date_col], utc=True, errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(date_col)

    close = pd.Series(
        pd.to_numeric(df[close_col], errors="coerce").to_numpy(),
        index=pd.DatetimeIndex(df[date_col]),
        name=Path(path).stem,
    ).dropna()
    if close.empty:
        raise RuntimeError(f"No usable rows after parsing {path}.")
    return close


def label_regimes(
    close: pd.Series,
    window: int = DEFAULT_WINDOW,
    threshold: float = DEFAULT_THRESHOLD,
) -> pd.Series:
    """Label each bar from trailing `window`-bar return.

    Bull (2): rolling return > +threshold
    Bear (0): rolling return < -threshold
    Sideways (1): otherwise
    """
    rolling_return = close.pct_change(window)
    labels = pd.Series(1, index=close.index, dtype=int)  # default Sideways
    labels[rolling_return > threshold] = 2  # Bull
    labels[rolling_return < -threshold] = 0  # Bear
    return labels.loc[rolling_return.notna()]


def build_transition_matrix(labels: pd.Series) -> np.ndarray:
    """MLE estimate of 3x3 transition matrix by counting transitions."""
    counts = np.zeros((3, 3), dtype=float)
    arr = np.asarray(labels, dtype=int)
    for i in range(len(arr) - 1):
        counts[arr[i], arr[i + 1]] += 1.0
    row_sums = counts.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0  # avoid div by zero
    return counts / row_sums


def nstep_forecast(matrix: np.ndarray, n: int) -> np.ndarray:
    """Chapman-Kolmogorov: P^n gives n-step transition probabilities."""
    return np.linalg.matrix_power(matrix, n)


def stationary_distribution(matrix: np.ndarray) -> np.ndarray:
    """Left eigenvector for eigenvalue 1, normalized."""
    eigvals, eigvecs = np.linalg.eig(matrix.T)
    idx = np.argmin(np.abs(eigvals - 1.0))
    vec = np.abs(np.real(eigvecs[:, idx]))
    return vec / vec.sum()


def signal_from_state(matrix: np.ndarray, current_state: int) -> float:
    """Signal = P(next=Bull | current) - P(next=Bear | current)."""
    return float(matrix[current_state, 2] - matrix[current_state, 0])


def walk_forward_backtest(
    close: pd.Series,
    labels: pd.Series,
    min_train: int = DEFAULT_MIN_TRAIN,
) -> dict:
    """No-lookahead walk-forward backtest. Re-estimates matrix every step."""
    daily_returns = close.pct_change().dropna()
    common = labels.index.intersection(daily_returns.index)
    labels = labels.loc[common]
    daily_returns = daily_returns.loc[common]

    if len(labels) < min_train + 30:
        return {"sharpe": float("nan"), "max_drawdown": float("nan"), "n_trades": 0}

    lab = np.asarray(labels, dtype=int)
    rets = daily_returns.to_numpy(dtype=float)

    # Seed counts with transitions inside [0, min_train)
    counts = np.zeros((3, 3), dtype=float)
    for i in range(min_train - 1):
        counts[lab[i], lab[i + 1]] += 1.0

    strategy_rets = np.empty(len(lab) - 1 - min_train, dtype=float)
    for k, t in enumerate(range(min_train, len(lab) - 1)):
        row_sums = counts.sum(axis=1, keepdims=True)
        safe = np.where(row_sums == 0, 1.0, row_sums)
        P_t = counts / safe

        current_state = lab[t]
        signal = float(P_t[current_state, 2] - P_t[current_state, 0])
        position = float(np.sign(signal))
        strategy_rets[k] = position * rets[t + 1]

        # Slide window: add transition t-1 -> t
        counts[lab[t - 1], lab[t]] += 1.0

    sr = strategy_rets
    std = sr.std(ddof=1) if len(sr) > 1 else 0.0
    if std == 0 or not np.isfinite(std):
        sharpe = float("nan")
    else:
        # Annualize — for 1m bars this is bars_per_year / sqrt(bars_per_year)
        # 390 trading mins/day * 252 days ≈ 98,280 bars/year
        bars_per_year = 390 * 252
        sharpe = float(sr.mean() / std * np.sqrt(bars_per_year))

    equity = (1.0 + sr).cumprod()
    running_max = np.maximum.accumulate(equity)
    drawdown = (equity - running_max) / running_max
    max_dd = float(drawdown.min()) if len(drawdown) else float("nan")

    return {"sharpe": sharpe, "max_drawdown": max_dd, "n_trades": int(len(sr))}


def fit_hmm(returns: pd.Series, n_components: int = 3, random_state: int = 42):
    """Fit Gaussian HMM on returns. Returns (model, hidden_states)."""
    try:
        from hmmlearn import hmm
    except Exception:
        return None, None

    X = returns.dropna().to_numpy(dtype=float).reshape(-1, 1)
    model = hmm.GaussianHMM(
        n_components=n_components,
        covariance_type="diag",
        n_iter=200,
        random_state=random_state,
    )
    model.fit(X)
    hidden = model.predict(X)
    return model, hidden


def hmm_summary(close: pd.Series, enabled: bool = True) -> dict:
    """HMM section with graceful degradation."""
    if not enabled:
        return {"available": False, "reason": "disabled"}
    try:
        model, _ = fit_hmm(close.pct_change().dropna(), n_components=3)
    except Exception as exc:
        return {"available": False, "reason": f"hmm error: {exc}"}
    if model is None:
        return {"available": False, "reason": "hmmlearn not installed"}

    means = np.array([model.means_[k][0] for k in range(model.n_components)])
    order = np.argsort(means)
    names = ["Bear", "Sideways", "Bull"]
    regimes = []
    for rank, k in enumerate(order):
        regimes.append({
            "label": names[rank],
            "latent_state": int(k),
            "mean_return": float(means[k]),
        })
    return {
        "available": True,
        "regimes": regimes,
        "caveat": "States labeled by ascending mean return. Baum-Welch finds local maxima.",
    }


def analyze(
    close: pd.Series,
    *,
    source: str,
    window: int = DEFAULT_WINDOW,
    threshold: float = DEFAULT_THRESHOLD,
    min_train: int = DEFAULT_MIN_TRAIN,
    hmm: bool = True,
) -> dict:
    """Run full framework and return structured dict."""
    close = close.dropna()
    labels = label_regimes(close, window=window, threshold=threshold)
    if len(labels) < 2:
        raise RuntimeError(
            f"Need more than {window} bars. Got {len(close)} price rows."
        )

    P = build_transition_matrix(labels)
    pi = stationary_distribution(P)
    current_state = int(labels.iloc[-1])
    next_probs = P[current_state]

    bt = walk_forward_backtest(close, labels, min_train=min_train)

    return {
        "source": source,
        "rows": int(len(close)),
        "date_start": str(close.index.min()),
        "date_end": str(close.index.max()),
        "params": {
            "window": window,
            "threshold": threshold,
            "min_train": min_train,
        },
        "states": STATES,
        "current_regime": STATES[current_state],
        "next_state_probabilities": {
            "bear": float(next_probs[0]),
            "sideways": float(next_probs[1]),
            "bull": float(next_probs[2]),
        },
        "signal": float(next_probs[2] - next_probs[0]),
        "transition_matrix": [[float(x) for x in row] for row in P],
        "persistence_diagonal": {
            "bear": float(P[0, 0]),
            "sideways": float(P[1, 1]),
            "bull": float(P[2, 2]),
        },
        "stationary_distribution": {
            "bear": float(pi[0]),
            "sideways": float(pi[1]),
            "bull": float(pi[2]),
        },
        "walk_forward": {
            "sharpe": bt["sharpe"],
            "max_drawdown": bt["max_drawdown"],
            "n_trades": bt["n_trades"],
        },
        "hmm": hmm_summary(close, hmm),
        "disclaimer": "Backtests are historical, not forward-looking.",
    }


def print_pretty(a: dict) -> None:
    """Terminal output matching the on-camera demo style."""
    P = np.array(a["transition_matrix"])
    print(
        f"\nmarkov-regime — source={a['source']} "
        f"window={a['params']['window']} threshold={a['params']['threshold']}"
    )
    print(f"  {a['rows']} rows | {a['date_start']} -> {a['date_end']}")

    print("\nTransition matrix (rows = from, cols = to):")
    print(f"            {'Bear':>9s} {'Sideways':>9s} {'Bull':>9s}")
    for i, st in enumerate(STATES):
        row = "  ".join(f"{P[i, j] * 100:7.2f}%" for j in range(3))
        print(f"  {st:>9s}  {row}")

    pd_diag = a["persistence_diagonal"]
    print("\nPersistence diagonal (regime stickiness):")
    print(f"  Bear -> Bear:         {pd_diag['bear'] * 100:.2f}%")
    print(f"  Sideways -> Sideways: {pd_diag['sideways'] * 100:.2f}%")
    print(f"  Bull -> Bull:         {pd_diag['bull'] * 100:.2f}%")

    sd = a["stationary_distribution"]
    print("\nStationary distribution (long-run mix):")
    print(f"       Bear: {sd['bear'] * 100:.2f}%")
    print(f"   Sideways: {sd['sideways'] * 100:.2f}%")
    print(f"       Bull: {sd['bull'] * 100:.2f}%")

    np_ = a["next_state_probabilities"]
    print(f"\nCurrent regime: {a['current_regime']}")
    print("Next-bar probabilities:")
    print(
        f"   Bull: {np_['bull'] * 100:.2f}%   "
        f"Bear: {np_['bear'] * 100:.2f}%   "
        f"Sideways: {np_['sideways'] * 100:.2f}%"
    )
    print(f"Signal (bull_prob - bear_prob): {a['signal']:+.4f}")

    wf = a["walk_forward"]
    print("\nWalk-forward backtest:")
    if np.isfinite(wf["sharpe"]):
        print(f"  Sharpe (annualized): {wf['sharpe']:.3f}")
    else:
        print("  Sharpe: NaN (insufficient data)")
    if np.isfinite(wf["max_drawdown"]):
        print(f"  Max drawdown:        {wf['max_drawdown'] * 100:.2f}%")
    else:
        print("  Max drawdown: NaN")
    print(f"  Trades evaluated:    {wf['n_trades']}")

    hmm = a["hmm"]
    if hmm.get("available"):
        print("\nHidden Markov Model:")
        for r in hmm["regimes"]:
            print(
                f"  {r['label']:<9s} (state {r['latent_state']}): "
                f"{r['mean_return'] * 100:+.3f}% mean return"
            )
        print(f"  Note: {hmm['caveat']}")
    else:
        print(f"\nHMM skipped: {hmm.get('reason', 'unavailable')}")

    print("\n" + "-" * 64)
    print(" Framework: Roan (@RohOnChain) / Lewis Jackson")
    print(" MVP: Jeffrey for Maurice — 1m ES futures adapted")
    print("-" * 64 + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="markov_regime",
        description="Markov regime detection for any asset (1m bars adapted).",
    )
    parser.add_argument("--csv", required=True, help="Path to CSV price data")
    parser.add_argument(
        "--window", type=int, default=DEFAULT_WINDOW,
        help=f"Rolling return window in bars (default {DEFAULT_WINDOW})"
    )
    parser.add_argument(
        "--threshold", type=float, default=DEFAULT_THRESHOLD,
        help=f"Regime threshold on rolling return (default {DEFAULT_THRESHOLD} = ±5%%)"
    )
    parser.add_argument(
        "--min-train", type=int, default=DEFAULT_MIN_TRAIN,
        help=f"Min training bars before walk-forward (default {DEFAULT_MIN_TRAIN})"
    )
    parser.add_argument("--no-hmm", action="store_true", help="Skip HMM")
    parser.add_argument("--json", action="store_true", help="JSON output only")
    args = parser.parse_args(argv)

    try:
        close = load_csv(args.csv)
        result = analyze(
            close,
            source=args.csv,
            window=args.window,
            threshold=args.threshold,
            min_train=args.min_train,
            hmm=not args.no_hmm,
        )
    except Exception as exc:
        if args.json:
            print(json.dumps({"error": str(exc)}))
        else:
            print(f"\nERROR: {exc}\n", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result))
    else:
        print_pretty(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
