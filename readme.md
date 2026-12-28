# Cross-Sectional Stock Return Predictor (Quant + ML)

A walk-forward cross-sectional equity ranking pipeline in Python using **LightGBM**, **per-date feature normalization (rank & z-score)**, **embargoed rolling splits**, and **transaction-cost-aware backtesting**.

## Why Cross-Sectional Ranking Instead of Price Prediction?
Predicting exact future prices on noisy OHLCV data typically overfits. This project models **relative 5-day forward returns** across a stock universe—mirroring systematic alpha research workflows—and evaluates signals using **Spearman Rank IC**, **quintile spreads (Q5 - Q1)**, **turnover**, **net Sharpe ratio**, and **maximum drawdown**.

## Project Structure
- `data.py` — Downloads, normalizes, and caches OHLCV data to `data/raw/ohlcv.parquet`.
- `features.py` — Computes backward-looking technical features, per-date cross-sectional ranks/z-scores, and 5-day forward targets (`data/processed/features_5d.parquet`).
- `dataset.py` — Builds rolling walk-forward folds with a 5-day embargo gap and zero train/test date overlap.
- `model.py` — Trains regularized `LGBMRegressor` models per fold and saves out-of-sample predictions (`data/processed/oos_predictions.parquet`).
- `backtest.py` — Simulates non-overlapping rebalances (`long_top` and `long_short`), turnover, transaction costs (0, 5, 10 bps), and summary metrics (`data/processed/backtest_summary.csv`).
- `plot_results.py` — Generates a 4-panel tearsheet (`plots/quant_tearsheet.png`): cumulative returns, drawdown, rolling Rank IC, and quintile spread.

## How to Run
```bash
python data.py
python features.py
python dataset.py
python model.py
python backtest.py
python plot_results.py
