from __future__ import annotations

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def evaluate_predictions(y_true: pd.Series, y_pred: pd.Series) -> dict:
    """Compute basic classification metrics."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
        "classification_report": classification_report(y_true, y_pred, digits=3),
    }


def build_results_frame(
    dates: pd.Series,
    close_prices: pd.Series,
    y_true: pd.Series,
    y_pred: pd.Series,
    positive_class_probability: pd.Series,
) -> pd.DataFrame:
    """Collect predictions in one table for reporting and backtesting."""
    return pd.DataFrame(
        {
            "Date": dates.values,
            "Close": close_prices.values,
            "actual_direction": y_true.values,
            "predicted_direction": y_pred.values,
            "prob_up": positive_class_probability.values,
        }
    )


def interpret_accuracy(accuracy: float) -> str:
    """Return a short plain-language reading of the accuracy score."""
    if accuracy >= 0.60:
        return "The model shows some directional signal above a naive coin-flip baseline, though it is still far from production-ready."
    if accuracy >= 0.52:
        return "The model has a modest edge over random guessing, which can happen with simple technical features but should be validated carefully."
    return "The model does not show a strong directional edge on this sample, which is common in financial prediction tasks."
