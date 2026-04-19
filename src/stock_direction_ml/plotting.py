from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_predictions(results: pd.DataFrame, output_path: str | Path | None = None) -> None:
    """Plot actual and predicted next-day directions over time."""
    plt.figure(figsize=(12, 5))
    plt.plot(results["Date"], results["actual_direction"], label="Actual", alpha=0.8)
    plt.plot(results["Date"], results["predicted_direction"], label="Predicted", alpha=0.8)
    plt.title("Next-Day Direction: Actual vs Predicted")
    plt.xlabel("Date")
    plt.ylabel("Direction (1=Up, 0=Down)")
    plt.legend()
    plt.tight_layout()
    if output_path is not None:
        plt.savefig(output_path, dpi=150)
    plt.show()
    plt.close()


def plot_backtest(backtest_df: pd.DataFrame, output_path: str | Path | None = None) -> None:
    """Plot cumulative returns for the simple strategy and benchmark."""
    plt.figure(figsize=(12, 5))
    plt.plot(backtest_df["Date"], backtest_df["strategy_equity"], label="Strategy")
    plt.plot(backtest_df["Date"], backtest_df["buy_and_hold_equity"], label="Buy and Hold")
    plt.title("Simple Directional Strategy Backtest")
    plt.xlabel("Date")
    plt.ylabel("Growth of $1")
    plt.legend()
    plt.tight_layout()
    if output_path is not None:
        plt.savefig(output_path, dpi=150)
    plt.show()
    plt.close()
