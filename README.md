# Stock Direction ML

A Python project that predicts the next-day direction of a stock using daily historical price data, technical features, and logistic regression.

## Overview

The pipeline:

- downloads daily price history with `yfinance`
- creates a small set of technical features from past price movements
- predicts whether the next trading day's return will be positive
- evaluates the classifier on a chronological holdout set
- runs a simple long-or-cash backtest

Default ticker: `AAPL`

Default history window: `5y`

## Target

The model is a binary classifier:

- `1` if the next-day return is greater than `0`
- `0` otherwise

## Features

The project uses the following features:

- daily return
- 10-day moving average
- 50-day moving average
- 20-day rolling volatility
- moving-average momentum (`ma_10 - ma_50`)
- distance from price to the 10-day moving average
- distance from price to the 50-day moving average
- 5-day average return

## Model

- `StandardScaler`
- `LogisticRegression`

The train/test split is chronological rather than random to avoid leakage from future observations.

## Project structure

```text
stock-direction-ml/
|-- .github/
|   `-- workflows/
|       `-- ci.yml
|-- examples/
|   `-- sample_metrics.json
|-- src/
|   `-- stock_direction_ml/
|       |-- __init__.py
|       |-- __main__.py
|       |-- backtest.py
|       |-- cli.py
|       |-- data.py
|       |-- evaluation.py
|       |-- features.py
|       |-- model.py
|       |-- plotting.py
|       `-- reporting.py
|-- tests/
|   |-- test_features.py
|   `-- test_model.py
|-- .gitignore
|-- LICENSE
|-- main.py
|-- pyproject.toml
`-- requirements.txt
```

## Setup

Create and activate a virtual environment, then install dependencies.

```bash
pip install -r requirements.txt
```

## Usage

Run with default settings:

```bash
python main.py
```

Run with custom arguments:

```bash
python main.py --ticker MSFT --period 6y --test-size 0.2 --output-dir reports
```

You can also run the package directly:

```bash
python -m stock_direction_ml --ticker AAPL --period 5y --test-size 0.2
```

Optional plotting:

```bash
python main.py --plot
```

## Output

The script prints:

- dataset summary
- accuracy
- confusion matrix
- classification report
- feature coefficients
- simple backtest summary

It also saves:

- `metrics.json`
- `predictions.csv`

If plotting is enabled, it also saves:

- `predictions.png`
- `backtest.png`

## Example artifact

A sample output file is included at [examples/sample_metrics.json](./examples/sample_metrics.json).

## Testing

Run the test suite with:

```bash
pytest
```

## Notes

- this is a baseline classification project, not a production trading system
- the backtest is intentionally simple and does not include transaction costs or slippage
- the project is intended for learning and experimentation, not investment advice
