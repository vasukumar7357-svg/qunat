from __future__ import annotations

from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd

from dataset import generate_walk_forward_folds, get_feature_columns, slice_fold_data


def train_and_predict_walk_forward(
    panel: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "fwd_ret_5d",
    train_len: int = 756,
    test_len: int = 126,
    step_len: int = 126,
    embargo_days: int = 5,
    expanding: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = panel.index.get_level_values("date").unique()
    total_days = len(dates)

    if total_days < train_len + embargo_days + test_len:
        train_len = max(120, int(total_days * 0.5))
        test_len = max(40, int(total_days * 0.15))
        step_len = test_len

    folds = generate_walk_forward_folds(
        dates=dates,
        train_len=train_len,
        test_len=test_len,
        step_len=step_len,
        embargo_days=embargo_days,
        expanding=expanding,
    )

    pred_frames: list[pd.DataFrame] = []
    imp_records: list[pd.DataFrame] = []

    for fold in folds:
        train_df, test_df = slice_fold_data(
            panel=panel,
            fold=fold,
            feature_cols=feature_cols,
            target_col=target_col,
        )
        if train_df.empty or test_df.empty:
            continue

        model = lgb.LGBMRegressor(
            n_estimators=300,
            learning_rate=0.03,
            num_leaves=15,
            max_depth=4,
            min_child_samples=100,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=42 + fold.fold_id,
            n_jobs=-1,
            verbose=-1,
        )

        model.fit(train_df[feature_cols], train_df[target_col])

        test_preds = test_df[[]].copy()
        test_preds["fold_id"] = fold.fold_id
        test_preds["pred"] = model.predict(test_df[feature_cols])
        if target_col in test_df.columns:
            test_preds[target_col] = test_df[target_col]
        if "close" in test_df.columns:
            test_preds["close"] = test_df["close"]
        pred_frames.append(test_preds)

        imp_df = pd.DataFrame(
            {
                "fold_id": fold.fold_id,
                "feature": feature_cols,
                "importance_gain": model.booster_.feature_importance(importance_type="gain"),
            }
        )
        imp_records.append(imp_df)

    if not pred_frames:
        raise RuntimeError("No out-of-sample predictions were generated.")

    oos_preds = pd.concat(pred_frames).sort_index()
    # Keep the latest fold prediction if overlapping test windows ever occur
    oos_preds = oos_preds[~oos_preds.index.duplicated(keep="last")]

    importances = pd.concat(imp_records, ignore_index=True)
    mean_imp = (
        importances.groupby("feature", as_index=False)["importance_gain"]
        .mean()
        .sort_values("importance_gain", ascending=False)
    )
    return oos_preds, mean_imp


if __name__ == "__main__":
    panel_path = Path("data/processed/features_5d.parquet")
    out_path = Path("data/processed/oos_predictions.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    panel = pd.read_parquet(panel_path)
    feature_cols = get_feature_columns(panel)
    target_col = "fwd_ret_5d"

    oos_preds, mean_imp = train_and_predict_walk_forward(
        panel=panel,
        feature_cols=feature_cols,
        target_col=target_col,
    )

    oos_preds.to_parquet(out_path)
    print(f"Saved {len(oos_preds)} OOS rows to {out_path}")
    print("\nTop features by average gain:")
    print(mean_imp.head(10).to_string(index=False))
