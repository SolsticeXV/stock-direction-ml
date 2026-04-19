from __future__ import annotations

import pandas as pd
import yfinance as yf


def download_price_history(ticker: str, period: str) -> pd.DataFrame:
    """Download daily historical data for a single equity ticker."""
    data = yf.download(ticker, period=period, interval="1d", auto_adjust=True, progress=False)

    if data.empty:
        raise ValueError(f"No data returned for ticker '{ticker}'.")

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = data.rename_axis("Date").reset_index()
    data["Date"] = pd.to_datetime(data["Date"]).dt.tz_localize(None)
    return data
