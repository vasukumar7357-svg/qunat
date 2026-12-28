from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WalkForwardFold:
    fold_id: int
    train_dates: np.ndarray
    test_dates: np.ndarray
    embargo_dropped_dates: np.ndarray


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    cs_cols = [c for c in df.columns if c.endswith("_cs_rank") or c.endswith("_cs_z")]
    if cs_cols:
        return sorted(cs_cols)
    fallback = [
        "ret_5d", "ret_21d", "ret_63d", "vol_21d", "rsi_14", "vol_ratio_21d", "sma_20_50_ratio"
    ]
    return [c for c in fallback if c in df.columns]


def generate_walk_forward_folds(
    dates: pd.DatetimeIndex | np.ndarray | pd.Series,
    train_len: int = 756,
    test_len: int = 126,
    step_len: int = 126,
    embargo_days: int = 5,
    expanding: bool = False,
) -> list[WalkForwardFold]:
    unique_dates = np.sort(pd.to_datetime(pd.Index(dates).unique()).values)
    n_dates = len(unique_dates)

    if n_dates < train_len + embargo_days + test_len:
        raise ValueError(
            f"Not enough trading dates ({n_dates}) for train_len={train_len}, "
            f"embargo_days={embargo_days}, test_len={test_len}."
        )

    folds: list[WalkForwardFold] = []
    fold_id = 0
    window_start = 0

    while True:
        train_end_idx = window_start + train_len
        embargo_end_idx = train_end_idx + embargo_days
        test_end_idx = embargo_end_idx + test_len

        if test_end_idx > n_dates:
            break

        start_idx = 0 if expanding else window_start
        folds.append(
            WalkForwardFold(
                fold_id=fold_id,
                train_dates=unique_dates[start_idx:train_end_idx],
                test_dates=unique_dates[embargo_end_idx:test_end_idx],
                embargo_dropped_dates=unique_dates[train_end_idx:embargo_end_idx],
            )
        )
        fold_id += 1
        window_start += step_len

    return folds


def slice_fold_data(
    panel: pd.DataFrame,
    fold: WalkForwardFold,
    feature_cols: list[str],
    target_col: str = "fwd_ret_5d",
    min_train_stocks_per_day: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not isinstance(panel.index, pd.MultiIndex) or panel.index.names != ["date", "ticker"]:
        raise ValueError("Expected panel indexed by ['date', 'ticker'].")

    date_values = panel.index.get_level_values("date").values
    train_df = panel.loc[np.isin(date_values, fold.train_dates)].dropna(subset=feature_cols + [target_col]).copy()
    test_df = panel.loc[np.isin(date_values, fold.test_dates)].dropna(subset=feature_cols).copy()

    counts = train_df.groupby(level="date")[target_col].transform("count")
    train_df = train_df[counts >= min_train_stocks_per_day]

    overlap = set(train_df.index.get_level_values("date").unique()).intersection(
        set(test_df.index.get_level_values("date").unique())
    )
    if overlap:
        raise AssertionError(f"Date leakage detected in fold {fold.fold_id}: {sorted(overlap)[:5]}")

    return train_df, test_df


if __name__ == "__main__":
    panel = pd.read_parquet(Path("data/processed/features_5d.parquet"))
    feature_cols = get_feature_columns(panel)
    dates = panel.index.get_level_values("date").unique()
    total_days = len(dates)

    if total_days >= 756 + 5 + 126:
        train_len, test_len, step_len = 756, 126, 126
    else:
        train_len = max(120, int(total_days * 0.5))
        test_len = max(40, int(total_days * 0.15))
        step_len = test_len

    folds = generate_walk_forward_folds(
        dates=dates,
        train_len=train_len,
        test_len=test_len,
        step_len=step_len,
        embargo_days=5,
        expanding=False,
    )

    print(f"Total dates: {total_days} | Folds generated: {len(folds)}")
    for f in folds:
        tr_df, te_df = slice_fold_data(panel, f, feature_cols, target_col="fwd_ret_5d")
        print(
            f"Fold {f.fold_id}: "
            f"train {pd.Timestamp(f.train_dates[0]).date()} -> {pd.Timestamp(f.train_dates[-1]).date()} ({len(tr_df)} rows) | "
            f"embargo {len(f.embargo_dropped_dates)}d | "
            f"test {pd.Timestamp(f.test_dates[0]).date()} -> {pd.Timestamp(f.test_dates[-1]).date()} ({len(te_df)} rows)"
        )
