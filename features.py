from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def _compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # If average loss is 0 and average gain > 0, RSI is 100; if both 0, 50
    rsi = rsi.where(avg_loss.notna(), np.nan)
    rsi = np.where((avg_loss == 0.0) & (avg_gain > 0.0), 100.0, rsi)
    rsi = np.where((avg_loss == 0.0) & (avg_gain == 0.0), 50.0, rsi)
    return pd.Series(rsi, index=close.index)


def _cs_zscore(s: pd.Series) -> pd.Series:
    std = s.std(ddof=0)
    if pd.isna(std) or std == 0.0:
        return pd.Series(np.nan, index=s.index)
    return ((s - s.mean()) / std).clip(-3.0, 3.0)


def build_features(
    df: pd.DataFrame,
    fwd_horizon: int = 5,
    cs_normalize: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Builds per-ticker technical features, optional cross-sectional ranks/z-scores,
    and the forward return target from a long OHLCV DataFrame.
    """
    panel = df.copy()
    panel["date"] = pd.to_datetime(panel["date"]).dt.tz_localize(None).dt.normalize()
    panel = panel.sort_values(["ticker", "date"]).drop_duplicates(subset=["date", "ticker"])
    panel = panel.set_index(["date", "ticker"]).sort_index()

    g_close = panel["close"].groupby(level="ticker")
    g_vol = panel["volume"].groupby(level="ticker")

    # 1. Time-series features (strictly backward-looking)
    panel["ret_1d"] = g_close.pct_change(1, fill_method=None)
    panel["ret_5d"] = g_close.pct_change(5, fill_method=None)
    panel["ret_21d"] = g_close.pct_change(21, fill_method=None)
    panel["ret_63d"] = g_close.pct_change(63, fill_method=None)

    panel["vol_21d"] = panel["ret_1d"].groupby(level="ticker").transform(
        lambda s: s.rolling(21, min_periods=15).std(ddof=0)
    )

    panel["rsi_14"] = g_close.transform(lambda s: _compute_rsi(s, window=14))

    vol_ma_21 = g_vol.transform(lambda s: s.rolling(21, min_periods=15).mean())
    panel["vol_ratio_21d"] = panel["volume"] / vol_ma_21.replace(0.0, np.nan)

    sma_20 = g_close.transform(lambda s: s.rolling(20, min_periods=15).mean())
    sma_50 = g_close.transform(lambda s: s.rolling(50, min_periods=35).mean())
    panel["sma_20_50_ratio"] = (sma_20 / sma_50.replace(0.0, np.nan)) - 1.0

    # 2. Forward target (unshifted label; execution lag is handled in backtesting/splits)
    panel[f"fwd_ret_{fwd_horizon}d"] = g_close.shift(-fwd_horizon) / panel["close"] - 1.0

    raw_features = [
        "ret_5d",
        "ret_21d",
        "ret_63d",
        "vol_21d",
        "rsi_14",
        "vol_ratio_21d",
        "sma_20_50_ratio",
    ]

    panel.replace([np.inf, -np.inf], np.nan, inplace=True)

    # 3. Cross-sectional normalization per date (prevents regime blow-ups)
    if cs_normalize:
        feature_cols: list[str] = []
        date_grp = panel.groupby(level="date")
        for col in raw_features:
            rank_col = f"{col}_cs_rank"
            z_col = f"{col}_cs_z"
            panel[rank_col] = date_grp[col].rank(pct=True, method="average")
            panel[z_col] = date_grp[col].transform(_cs_zscore)
            feature_cols.extend([rank_col, z_col])
    else:
        feature_cols = raw_features

    # Demeaned cross-sectional target (helpful for ranking/relative return experiments)
    target_col = f"fwd_ret_{fwd_horizon}d"
    panel[f"{target_col}_cs_demean"] = panel[target_col] - panel.groupby(level="date")[target_col].transform("mean")

    panel = panel.sort_index()
    return panel, feature_cols


if __name__ == "__main__":
    raw_path = Path("data/raw/ohlcv.parquet")
    out_path = Path("data/processed/features_5d.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_parquet(raw_path)
    feat_panel, feature_cols = build_features(raw_df, fwd_horizon=5, cs_normalize=True)
    feat_panel.to_parquet(out_path)

    print(f"Saved {len(feat_panel)} rows to {out_path}")
    print(f"Feature count: {len(feature_cols)} -> {feature_cols}")
    print(feat_panel[feature_cols + ["fwd_ret_5d"]].dropna().tail(5))
