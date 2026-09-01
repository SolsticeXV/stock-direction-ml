# Stock Direction ML

Predicts the next-day direction of a stock from daily price history, using technical features and logistic regression.

## Problem statement

Given daily price history for a stock, predict whether the next trading day's return will be positive.

- Target `1`: next-day return > 0
- Target `0`: next-day return <= 0

Default ticker: `AAPL`

Default lookback: `5y`

## Features

The model uses a compact set of technical features:

- Daily return
- 10-day moving average
- 50-day moving average
- 20-day rolling volatility
- Moving-average momentum (`ma_10 - ma_50`)
- Distance from price to the 10-day moving average
- Distance from price to the 50-day moving average
- 5-day average return

The feature set stays small so that every coefficient remains readable against a known economic meaning.

## Model

- Model: Logistic Regression
- Preprocessing: StandardScaler
- Train/test split: chronological
- Evaluation:
  - Accuracy
  - Confusion matrix
  - Classification report
  - Ranked feature coefficients
  - Simple long-or-cash backtest

## Repository structure

```text
stock-direction-ml/
|-- .github/
|   `-- workflows/
|       `-- ci.yml
|-- examples/
|   `-- sample_metrics.json
|-- reports/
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

## Quickstart

### 1. Create and activate an environment

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the project

```bash
python main.py
```

Or use the package entrypoint after installation:

```bash
python -m stock_direction_ml --ticker MSFT --period 6y --test-size 0.2 --plot
```

## Example command

```bash
python main.py --ticker AAPL --period 5y --test-size 0.2 --output-dir reports
```

This generates:

- console metrics
- `reports/metrics.json`
- `reports/predictions.csv`
- optional plots if `--plot` is enabled

## Example results

One run on `AAPL` with `5y` of history and a `20%` chronological test split produced:

- Accuracy: `0.504`
- Strategy total return: `19.34%`
- Buy-and-hold total return: `27.23%`

Accuracy of 0.504 is a coin flip, and the strategy finished nearly eight percentage points behind simply holding the stock. The pipeline works end to end; the signal does not. Predicting daily direction from a handful of price-derived features is a well-known hard problem, and this run lands where that literature would expect.

See [examples/sample_metrics.json](./examples/sample_metrics.json) for a saved sample artifact.

## What the model is doing

For each day `t`, the model uses recent return, trend, and volatility information to estimate the probability that the return from day `t` to day `t+1` will be positive.

Logistic regression computes a weighted linear score from the input features and converts that score into a probability between 0 and 1.

Positive coefficients push the model toward predicting an up day. Negative coefficients push it toward predicting a down day.

## Design decisions

### Why logistic regression?

- fast baseline
- interpretable coefficients
- straightforward to extend later with stronger models

### Why not a random train/test split?

A random split leaks future information into training and overstates performance on a time-series task.

### Why include a backtest?

Accuracy alone says little in finance. A directional call that is right on small moves and wrong on large ones loses money at any accuracy. The backtest connects predictions to portfolio outcomes, even at this lightweight level.

## Limitations

This is a baseline project, not a production trading system.

- no transaction costs or slippage
- no walk-forward retraining
- no hyperparameter search
- no probability threshold optimization
- no cross-sectional universe
- no macro or fundamental features
- no regime detection

Each of those is a natural next step.

## Testing

Run the test suite with:

```bash
pytest
```

## CI

A GitHub Actions workflow in `.github/workflows/ci.yml` runs install-and-test validation on push and pull request.

## Future improvements

- add walk-forward retraining
- compare against random forest or gradient boosting
- include transaction costs in the backtest
- add calibration analysis for predicted probabilities
- support multiple tickers and cross-sectional ranking
- add notebook-based exploratory analysis

## Disclaimer

This project is for education only. It is not investment advice.
