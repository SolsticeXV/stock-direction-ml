from __future__ import annotations

import numpy as np
import pandas as pd

from stock_direction_ml.features import FEATURE_COLUMNS
from stock_direction_ml.model import build_pipeline, chronological_train_test_split


def make_model_inputs(rows: int = 30) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    dates = pd.date_range("2024-01-01", periods=rows, freq="B")
    X = pd.DataFrame(np.random.default_rng(42).normal(size=(rows, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    y = pd.Series(([0, 1] * (rows // 2)) + ([1] if rows % 2 else []))
    close = pd.Series(np.linspace(100.0, 120.0, rows))
    return X, y, pd.Series(dates), close


def test_chronological_split_preserves_order() -> None:
    X, y, dates, close = make_model_inputs()
    X_train, X_test, y_train, y_test, train_dates, test_dates, train_close, test_close = chronological_train_test_split(
        X, y, dates, close, test_size=0.2
    )

    assert len(X_train) == 24
    assert len(X_test) == 6
    assert train_dates.iloc[-1] < test_dates.iloc[0]
    assert train_close.iloc[-1] < test_close.iloc[0]
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)


def test_build_pipeline_can_fit_and_predict() -> None:
    X, y, _, _ = make_model_inputs(rows=60)
    pipeline = build_pipeline()
    pipeline.fit(X, y)

    predictions = pipeline.predict(X.head(5))
    assert len(predictions) == 5
