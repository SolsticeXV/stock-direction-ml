from __future__ import annotations

import argparse

from stock_direction_ml.model import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict next-day stock direction with logistic regression.")
    parser.add_argument("--ticker", default="AAPL", help="Ticker symbol to download from Yahoo Finance.")
    parser.add_argument("--period", default="5y", help="Lookback period supported by yfinance, for example 5y.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Fraction of data reserved for the test set.")
    parser.add_argument("--plot", action="store_true", help="Display prediction and backtest plots.")
    parser.add_argument(
        "--output-dir",
        default="reports",
        help="Directory where metrics and prediction artifacts will be saved.",
    )
    return parser


def parse_args() -> argparse.Namespace:
    return build_parser().parse_args()


def main() -> None:
    run_pipeline(parse_args())
