from __future__ import annotations

import pandas as pd


def run_directional_backtest(results: pd.DataFrame) -> pd.DataFrame:
    """
    Simple long/cash backtest:
    - hold the stock next day when prediction is up
    - stay in cash otherwise
    """
    df = results.copy()
    df["next_day_return"] = df["Close"].pct_change().shift(-1)
    df["strategy_return"] = df["predicted_direction"] * df["next_day_return"]
    df["buy_and_hold_return"] = df["next_day_return"]

    df = df.dropna().reset_index(drop=True)
    df["strategy_equity"] = (1 + df["strategy_return"]).cumprod()
    df["buy_and_hold_equity"] = (1 + df["buy_and_hold_return"]).cumprod()
    return df


def summarize_backtest(backtest_df: pd.DataFrame) -> dict:
    """Return lightweight strategy performance summary."""
    strategy_total_return = backtest_df["strategy_equity"].iloc[-1] - 1
    benchmark_total_return = backtest_df["buy_and_hold_equity"].iloc[-1] - 1

    return {
        "strategy_total_return": strategy_total_return,
        "buy_and_hold_total_return": benchmark_total_return,
        "days_in_market": int(backtest_df["predicted_direction"].sum()),
        "test_observations": len(backtest_df),
    }
