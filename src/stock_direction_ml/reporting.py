from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def ensure_output_dir(output_dir: str | Path) -> Path:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_predictions(results: pd.DataFrame, output_dir: str | Path) -> Path:
    output_path = ensure_output_dir(output_dir) / "predictions.csv"
    results.to_csv(output_path, index=False)
    return output_path


def save_metrics(metrics: dict, backtest_summary: dict, metadata: dict, output_dir: str | Path) -> Path:
    output_path = ensure_output_dir(output_dir) / "metrics.json"
    payload = {
        "metadata": metadata,
        "metrics": {
            "accuracy": metrics["accuracy"],
            "confusion_matrix": metrics["confusion_matrix"].tolist(),
            "classification_report": metrics["classification_report"],
        },
        "backtest": backtest_summary,
    }

    with output_path.open("w", encoding="utf-8") as file_handle:
        json.dump(payload, file_handle, indent=2)

    return output_path
