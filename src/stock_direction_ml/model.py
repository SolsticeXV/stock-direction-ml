from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from stock_direction_ml.backtest import run_directional_backtest, summarize_backtest
from stock_direction_ml.data import download_price_history
from stock_direction_ml.evaluation import build_results_frame, evaluate_predictions, interpret_accuracy
from stock_direction_ml.features import FEATURE_COLUMNS, create_features, prepare_model_data
from stock_direction_ml.plotting import plot_backtest, plot_predictions
from stock_direction_ml.reporting import ensure_output_dir, save_metrics, save_predictions


def chronological_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    dates: pd.Series,
    close_prices: pd.Series,
    test_size: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Split time-series data without shuffling to avoid leakage."""
    split_index = int(len(X) * (1 - test_size))

    if split_index <= 0 or split_index >= len(X):
        raise ValueError("Choose a test-size that leaves data in both train and test sets.")

    return (
        X.iloc[:split_index].copy(),
        X.iloc[split_index:].copy(),
        y.iloc[:split_index].copy(),
        y.iloc[split_index:].copy(),
        dates.iloc[:split_index].copy(),
        dates.iloc[split_index:].copy(),
        close_prices.iloc[:split_index].copy(),
        close_prices.iloc[split_index:].copy(),
    )


def build_pipeline() -> Pipeline:
    """Scale features before logistic regression."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )


def print_header(title: str) -> None:
    print(f"\n{'=' * 80}")
    print(title)
    print(f"{'=' * 80}")


def print_feature_importance(model: Pipeline) -> None:
    classifier = model.named_steps["classifier"]
    coefficients = pd.Series(classifier.coef_[0], index=FEATURE_COLUMNS).sort_values(key=lambda s: s.abs(), ascending=False)

    print_header("Feature Coefficients")
    print("Positive coefficients increase the probability of an up day.")
    print(coefficients.to_string(float_format=lambda value: f"{value: .4f}"))


def print_dataset_summary(
    ticker: str,
    period: str,
    train_dates: pd.Series,
    test_dates: pd.Series,
    total_rows: int,
) -> None:
    print_header("Dataset Summary")
    print(f"Ticker: {ticker}")
    print(f"History downloaded: {period}")
    print(f"Observations after feature engineering: {total_rows}")
    print(f"Train window: {train_dates.iloc[0].date()} to {train_dates.iloc[-1].date()}")
    print(f"Test window:  {test_dates.iloc[0].date()} to {test_dates.iloc[-1].date()}")


def print_evaluation(metrics: dict) -> None:
    print_header("Model Evaluation")
    print(f"Accuracy: {metrics['accuracy']:.3f}")
    print("Confusion matrix:")
    print(metrics["confusion_matrix"])
    print("\nClassification report:")
    print(metrics["classification_report"])
    print("Interpretation:")
    print(interpret_accuracy(metrics["accuracy"]))


def print_model_explanation() -> None:
    print_header("What The Model Is Doing")
    print(
        "The model uses recent trend, volatility, and price-position features from day t to estimate "
        "the probability that the return from day t to day t+1 will be positive."
    )
    print(
        "Logistic regression produces an interpretable linear score, then converts it into a probability "
        "between 0 and 1 for the next day being up."
    )


def print_backtest_summary(summary: dict) -> None:
    print_header("Simple Backtest")
    print(f"Test observations: {summary['test_observations']}")
    print(f"Days invested: {summary['days_in_market']}")
    print(f"Strategy total return:    {summary['strategy_total_return']:.2%}")
    print(f"Buy-and-hold total return:{summary['buy_and_hold_total_return']:.2%}")


def print_saved_artifacts(metrics_path: str, predictions_path: str, plot_enabled: bool) -> None:
    print_header("Saved Artifacts")
    print(f"Metrics JSON: {metrics_path}")
    print(f"Predictions CSV: {predictions_path}")
    if plot_enabled:
        print("Plots saved: predictions.png, backtest.png")


def run_pipeline(args) -> None:
    raw_data = download_price_history(args.ticker, args.period)
    feature_data = create_features(raw_data)
    X, y, dates = prepare_model_data(feature_data)

    close_prices = feature_data["Close"].copy()
    (
        X_train,
        X_test,
        y_train,
        y_test,
        train_dates,
        test_dates,
        _train_close,
        test_close,
    ) = chronological_train_test_split(X, y, dates, close_prices, args.test_size)

    model = build_pipeline()
    model.fit(X_train, y_train)

    predictions = pd.Series(model.predict(X_test), index=y_test.index)
    probabilities = pd.Series(model.predict_proba(X_test)[:, 1], index=y_test.index)

    metrics = evaluate_predictions(y_test, predictions)
    results = build_results_frame(test_dates, test_close, y_test, predictions, probabilities)
    backtest_df = run_directional_backtest(results)
    backtest_summary = summarize_backtest(backtest_df)
    output_dir = ensure_output_dir(args.output_dir)
    metadata = {
        "ticker": args.ticker,
        "period": args.period,
        "test_size": args.test_size,
        "train_start": str(train_dates.iloc[0].date()),
        "train_end": str(train_dates.iloc[-1].date()),
        "test_start": str(test_dates.iloc[0].date()),
        "test_end": str(test_dates.iloc[-1].date()),
        "observations": len(feature_data),
    }
    metrics_path = save_metrics(metrics, backtest_summary, metadata, output_dir)
    predictions_path = save_predictions(results, output_dir)

    print_dataset_summary(args.ticker, args.period, train_dates, test_dates, len(feature_data))
    print_model_explanation()
    print_evaluation(metrics)
    print_feature_importance(model)
    print_backtest_summary(backtest_summary)
    print_saved_artifacts(str(metrics_path), str(predictions_path), args.plot)

    if args.plot:
        plot_predictions(results, output_dir / "predictions.png")
        plot_backtest(backtest_df, output_dir / "backtest.png")
