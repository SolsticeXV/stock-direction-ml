from __future__ import annotations

import pandas as pd


FEATURE_COLUMNS = [
    "daily_return",
    "ma_10",
    "ma_50",
    "volatility_20",
    "momentum_ma",
    "price_vs_ma_10",
    "price_vs_ma_50",
    "avg_return_5",
]


def create_features(data: pd.DataFrame) -> pd.DataFrame:
    """Create technical features and the next-day direction target."""
    df = data.copy()

    df["daily_return"] = df["Close"].pct_change()
    df["ma_10"] = df["Close"].rolling(window=10).mean()
    df["ma_50"] = df["Close"].rolling(window=50).mean()
    df["volatility_20"] = df["daily_return"].rolling(window=20).std()
    df["momentum_ma"] = df["ma_10"] - df["ma_50"]
    df["price_vs_ma_10"] = (df["Close"] / df["ma_10"]) - 1.0
    df["price_vs_ma_50"] = (df["Close"] / df["ma_50"]) - 1.0
    df["avg_return_5"] = df["daily_return"].rolling(window=5).mean()

    next_day_return = df["Close"].pct_change().shift(-1)
    df["target"] = (next_day_return > 0).astype(int)

    df = df.dropna().reset_index(drop=True)
    return df


def prepare_model_data(feature_data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return features, target, and dates used in modeling."""
    X = feature_data[FEATURE_COLUMNS].copy()
    y = feature_data["target"].copy()
    dates = feature_data["Date"].copy()
    return X, y, dates
