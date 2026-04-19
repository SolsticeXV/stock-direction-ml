from __future__ import annotations

import numpy as np
import pandas as pd

from stock_direction_ml.features import FEATURE_COLUMNS, create_features, prepare_model_data


def make_price_frame(rows: int = 80) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=rows, freq="B")
    close = np.linspace(100.0, 140.0, rows)
    return pd.DataFrame({"Date": dates, "Close": close})


def test_create_features_produces_expected_columns() -> None:
    feature_frame = create_features(make_price_frame())

    for column in FEATURE_COLUMNS + ["target", "Date", "Close"]:
        assert column in feature_frame.columns

    assert not feature_frame.empty
    assert set(feature_frame["target"].unique()).issubset({0, 1})


def test_prepare_model_data_shapes_match() -> None:
    feature_frame = create_features(make_price_frame())
    X, y, dates = prepare_model_data(feature_frame)

    assert list(X.columns) == FEATURE_COLUMNS
    assert len(X) == len(y) == len(dates)
