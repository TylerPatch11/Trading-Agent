"""
prepare.py — Fixed constants, data download, backtesting engine, and evaluation.
This file is NOT modified by the agent. It provides the infrastructure.
"""

import os
import time
import json
import hashlib
import datetime
import numpy as np
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ─────────────────────────── Constants ───────────────────────────

PAIRS = ["BTCUSDT", "ETHUSDT"]
INTERVAL = "1m"
DATA_DIR = Path("data")
EXPERIMENTS_DIR = Path("experiments")
INITIAL_CAPITAL = 50.0
EXPERIMENT_TIME_BUDGET = 5 * 60  # 5 minutes in seconds
TRADING_FEE = 0.001  # 0.1% per trade (Binance spot)

# How many candles to download (1m candles)
# ~7 days of 1m data = 10080 candles per pair
TRAIN_DAYS = 7
VAL_DAYS = 2
TOTAL_DAYS = TRAIN_DAYS + VAL_DAYS
CANDLES_PER_DAY = 1440  # 60 * 24

TRAIN_CANDLES = TRAIN_DAYS * CANDLES_PER_DAY
VAL_CANDLES = VAL_DAYS * CANDLES_PER_DAY
TOTAL_CANDLES = TOTAL_DAYS * CANDLES_PER_DAY

# ─────────────────────────── Data Download ───────────────────────────


def download_binance_data(pair: str, interval: str, days: int) -> pd.DataFrame:
    """Download historical kline data from Binance public API (no auth needed)."""
    import urllib.request

    candles = []
    end_time = int(time.time() * 1000)
    start_time = end_time - (days * 24 * 60 * 60 * 1000)
    current = start_time

    print(f"  Downloading {pair} {interval} data ({days} days)...")

    while current < end_time:
        url = (
            f"https://api.binance.us/api/v3/klines"
            f"?symbol={pair}&interval={interval}"
            f"&startTime={current}&limit=1000"
        )
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req) as resp:
            batch = json.loads(resp.read().decode())

        if not batch:
            break

        candles.extend(batch)
        current = batch[-1][6] + 1  # next close_time + 1
        time.sleep(0.1)  # rate limit

    df = pd.DataFrame(candles, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "trades", "taker_buy_base",
        "taker_buy_quote", "ignore"
    ])

    for col in ["open", "high", "low", "close", "volume", "quote_volume"]:
        df[col] = df[col].astype(float)

    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
    df = df[["open_time", "open", "high", "low", "close", "volume", "quote_volume", "trades"]]
    df = df.drop_duplicates(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)

    return df


def prepare_data():
    """One-time data download. Saves CSVs to data/."""
    DATA_DIR.mkdir(exist_ok=True)

    for pair in PAIRS:
        out_path = DATA_DIR / f"{pair}_{INTERVAL}.csv"
        if out_path.exists():
            existing = pd.read_csv(out_path)
            print(f"  {pair}: already have {len(existing)} candles, skipping.")
            continue

        df = download_binance_data(pair, INTERVAL, TOTAL_DAYS)
        df.to_csv(out_path, index=False)
        print(f"  {pair}: saved {len(df)} candles to {out_path}")

    print("Data preparation complete.")


# ─────────────────────────── Data Loading ───────────────────────────


def load_pair_data(pair: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and split data into train/val for a given pair."""
    path = DATA_DIR / f"{pair}_{INTERVAL}.csv"
    df = pd.read_csv(path, parse_dates=["open_time"])

    n = len(df)
    split = n - VAL_CANDLES
    train_df = df.iloc[:split].reset_index(drop=True)
    val_df = df.iloc[split:].reset_index(drop=True)

    return train_df, val_df


# ─────────────────────────── Backtesting Engine ───────────────────────────


class BacktestEngine:
    """
    Simple vectorized backtester. Takes a series of positions and price data,
    returns performance metrics. Positions are in [-1, 0, 1]:
      -1 = short, 0 = flat, 1 = long.
    """

    def __init__(self, prices: np.ndarray, initial_capital: float = INITIAL_CAPITAL,
                 fee: float = TRADING_FEE):
        self.prices = prices
        self.initial_capital = initial_capital
        self.fee = fee

    def run(self, positions: np.ndarray) -> dict:
        """Run backtest given position array. Returns metrics dict."""
        assert len(positions) == len(self.prices), \
            f"positions length {len(positions)} != prices length {len(self.prices)}"

        n = len(self.prices)
        returns = np.diff(self.prices) / self.prices[:-1]  # length n-1
        pos = positions[:-1]  # length n-1: position held during each return

        # Trade costs: deducted at the step where position changes
        trades = np.diff(positions)  # length n-1
        n_trades = int(np.sum(np.abs(trades) > 0))
        trade_costs = np.abs(trades) * self.fee  # length n-1

        # Strategy returns = position PnL minus trade costs (both length n-1)
        strategy_returns = pos * returns - trade_costs

        # Equity curve
        equity = self.initial_capital * np.cumprod(1 + strategy_returns)
        equity = np.insert(equity, 0, self.initial_capital)

        # Metrics
        total_return_pct = (equity[-1] / self.initial_capital - 1) * 100
        peak = np.maximum.accumulate(equity)
        drawdown = (equity - peak) / peak
        max_drawdown_pct = float(np.min(drawdown)) * 100

        n_minutes = len(strategy_returns)
        if n_minutes > 0 and np.std(strategy_returns) > 0:
            annualization = np.sqrt(525600)  # minutes in a year
            sharpe = float(np.mean(strategy_returns) / np.std(strategy_returns) * annualization)
        else:
            sharpe = 0.0

        return {
            "total_return_pct": round(total_return_pct, 4),
            "max_drawdown_pct": round(max_drawdown_pct, 4),
            "sharpe_ratio": round(sharpe, 4),
            "n_trades": n_trades,
            "final_equity": round(float(equity[-1]), 4),
            "initial_capital": self.initial_capital,
        }


# ─────────────────────────── Evaluation ───────────────────────────


def evaluate_strategy(positions: np.ndarray, prices: np.ndarray,
                      label: str = "val") -> dict:
    """Evaluate a strategy's positions against price data. Returns metrics."""
    engine = BacktestEngine(prices, INITIAL_CAPITAL, TRADING_FEE)
    metrics = engine.run(positions)
    metrics["label"] = label
    return metrics


def print_metrics(metrics: dict):
    """Pretty-print evaluation metrics."""
    label = metrics.get("label", "unknown")
    print(f"\n{'='*50}")
    print(f"  {label.upper()} RESULTS")
    print(f"{'='*50}")
    print(f"  Total Return:   {metrics['total_return_pct']:>10.4f}%")
    print(f"  Max Drawdown:   {metrics['max_drawdown_pct']:>10.4f}%")
    print(f"  Sharpe Ratio:   {metrics['sharpe_ratio']:>10.4f}")
    print(f"  Num Trades:     {metrics['n_trades']:>10d}")
    print(f"  Final Equity:   ${metrics['final_equity']:>10.4f}")
    print(f"  Initial Capital: ${metrics['initial_capital']:>9.2f}")
    print(f"{'='*50}\n")


# ─────────────────────────── Experiment Logging ───────────────────────────


def log_experiment(experiment_id: str, description: str, metrics: dict,
                   strategy_hash: str):
    """Append experiment result to the log."""
    EXPERIMENTS_DIR.mkdir(exist_ok=True)
    log_path = EXPERIMENTS_DIR / "experiment_log.jsonl"

    entry = {
        "id": experiment_id,
        "timestamp": datetime.datetime.now().isoformat(),
        "description": description,
        "strategy_hash": strategy_hash,
        "metrics": metrics,
    }

    with open(log_path, "a") as f:
        f.write(json.dumps(entry) + "\n")

    print(f"Experiment {experiment_id} logged. Total Return: {metrics['total_return_pct']}%")


def get_best_experiment() -> dict | None:
    """Return the best experiment so far by total_return_pct."""
    log_path = EXPERIMENTS_DIR / "experiment_log.jsonl"
    if not log_path.exists():
        return None

    best = None
    with open(log_path) as f:
        for line in f:
            entry = json.loads(line.strip())
            if best is None or entry["metrics"]["total_return_pct"] > best["metrics"]["total_return_pct"]:
                best = entry

    return best


def hash_file(path: str) -> str:
    """SHA256 hash of a file's contents, used to track strategy versions."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:12]


# ─────────────────────────── Main (data prep) ───────────────────────────

if __name__ == "__main__":
    print("="*50)
    print("  TRADING AUTORESEARCH — Data Preparation")
    print("="*50)
    print()
    prepare_data()
    print()

    # Verify data loads correctly
    for pair in PAIRS:
        train_df, val_df = load_pair_data(pair)
        print(f"  {pair}: train={len(train_df)} candles, val={len(val_df)} candles")

    print()
    print("Setup complete. Run 'uv run strategy.py' to start an experiment.")
