from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def compute_daily_rank_ic(
    oos_df: pd.DataFrame,
    pred_col: str = "pred",
    target_col: str = "fwd_ret_5d",
) -> pd.Series:
    """Computes Spearman Rank IC per date across stocks."""
    valid = oos_df[[pred_col, target_col]].dropna()
    ics: dict[pd.Timestamp, float] = {}

    for dt, grp in valid.groupby(level="date"):
        if grp[pred_col].nunique() < 2 or grp[target_col].nunique() < 2:
            continue
        rho = spearmanr(grp[pred_col].to_numpy(), grp[target_col].to_numpy()).statistic
        if pd.notna(rho):
            ics[pd.Timestamp(dt)] = float(rho)

    return pd.Series(ics, name="rank_ic").sort_index()


def _select_weights_for_date(
    grp: pd.DataFrame,
    mode: str = "long_top",
    top_frac: float = 0.2,
) -> pd.Series:
    """Builds equal weights for one rebalance date."""
    n = len(grp)
    k = max(1, int(np.floor(n * top_frac)))
    ordered = grp.sort_values("pred", ascending=False)

    weights = pd.Series(0.0, index=grp.index, dtype=float)
    top_idx = ordered.index[:k]
    bot_idx = ordered.index[-k:]

    if mode == "long_top":
        weights.loc[top_idx] = 1.0 / len(top_idx)
    elif mode == "long_short":
        weights.loc[top_idx] = 0.5 / len(top_idx)
        weights.loc[bot_idx] = -0.5 / len(bot_idx)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    return weights


def run_backtest(
    oos_df: pd.DataFrame,
    rebalance_every: int = 5,
    mode: str = "long_top",
    top_frac: float = 0.2,
    cost_bps: float = 10.0,
    periods_per_year: float = 52.0,
    pred_col: str = "pred",
    target_col: str = "fwd_ret_5d",
) -> tuple[pd.DataFrame, dict[str, float], pd.DataFrame]:
    """Runs a non-overlapping rebalance backtest with turnover and transaction costs."""
    if not isinstance(oos_df.index, pd.MultiIndex) or oos_df.index.names != ["date", "ticker"]:
        raise ValueError("Expected OOS DataFrame indexed by ['date', 'ticker'].")

    df = oos_df[[pred_col, target_col]].dropna().sort_index()
    all_dates = np.sort(df.index.get_level_values("date").unique())
    rebal_dates = all_dates[::rebalance_every]

    # Track quintile average returns on rebalance dates for monotonicity check
    q_records: list[dict[str, object]] = []
    bt_rows: list[dict[str, float | pd.Timestamp]] = []

    prev_weights = pd.Series(dtype=float)
    all_tickers = df.index.get_level_values("ticker").unique()

    for dt in rebal_dates:
        grp = df.xs(dt, level="date")
        if len(grp) < 3:
            continue

        # Quintile spread (Q5 = highest pred, Q1 = lowest pred)
        try:
            buckets = pd.qcut(grp[pred_col].rank(method="first"), q=5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])
            q_means = grp.groupby(buckets, observed=False)[target_col].mean().to_dict()
            q_means["date"] = pd.Timestamp(dt)
            q_records.append(q_means)
        except ValueError:
            pass

        w = _select_weights_for_date(grp, mode=mode, top_frac=top_frac)
        w_full = w.reindex(all_tickers).fillna(0.0)

        if prev_weights.empty:
            # Initial entry turnover (one-way gross exposure)
            turnover = float(0.5 * np.abs(w_full.to_numpy()).sum())
        else:
            turnover = float(0.5 * np.abs((w_full - prev_weights).to_numpy()).sum())

        gross_ret = float((w * grp[target_col]).sum())
        # Charge round-trip approximation via 2 * turnover * cost_bps (or one-way * cost_bps)
        cost_ret = float(turnover * (cost_bps / 10_000.0))
        net_ret = gross_ret - cost_ret

        bt_rows.append(
            {
                "date": pd.Timestamp(dt),
                "n_assets": int(len(grp)),
                "turnover": turnover,
                "gross_ret": gross_ret,
                "cost_ret": cost_ret,
                "net_ret": net_ret,
            }
        )
        prev_weights = w_full

    bt_df = pd.DataFrame(bt_rows).set_index("date").sort_index()
    bt_df["cum_gross"] = (1.0 + bt_df["gross_ret"]).cumprod()
    bt_df["cum_net"] = (1.0 + bt_df["net_ret"]).cumprod()

    # Risk & return metrics on net returns
    mean_ret = float(bt_df["net_ret"].mean())
    std_ret = float(bt_df["net_ret"].std(ddof=1))
    ann_ret = (1.0 + mean_ret) ** periods_per_year - 1.0 if (1.0 + mean_ret) > 0 else -1.0
    ann_vol = std_ret * np.sqrt(periods_per_year) if std_ret > 0 else np.nan
    sharpe = (mean_ret / std_ret) * np.sqrt(periods_per_year) if std_ret > 0 else np.nan

    peak = bt_df["cum_net"].cummax()
    drawdown = bt_df["cum_net"] / peak - 1.0
    max_dd = float(drawdown.min())
    calmar = (ann_ret / abs(max_dd)) if max_dd < 0 else np.nan

    # Rank IC stats
    ic_series = compute_daily_rank_ic(df, pred_col=pred_col, target_col=target_col)
    ic_mean = float(ic_series.mean()) if not ic_series.empty else np.nan
    ic_std = float(ic_series.std(ddof=1)) if len(ic_series) > 1 else np.nan
    ic_ir = (ic_mean / ic_std) if (pd.notna(ic_std) and ic_std > 0) else np.nan
    ic_tstat = (ic_mean / (ic_std / np.sqrt(len(ic_series)))) if (len(ic_series) > 1 and ic_std > 0) else np.nan

    quintile_df = pd.DataFrame(q_records).set_index("date").sort_index() if q_records else pd.DataFrame()
    q_spread = float((quintile_df["Q5"] - quintile_df["Q1"]).mean()) if {"Q1", "Q5"}.issubset(quintile_df.columns) else np.nan

    summary = {
        "rebalances": float(len(bt_df)),
        "mode": mode,
        "cost_bps": float(cost_bps),
        "avg_turnover": float(bt_df["turnover"].mean()),
        "total_gross_return": float(bt_df["cum_gross"].iloc[-1] - 1.0),
        "total_net_return": float(bt_df["cum_net"].iloc[-1] - 1.0),
        "ann_net_return": float(ann_ret),
        "ann_net_vol": float(ann_vol),
        "net_sharpe": float(sharpe),
        "max_drawdown": float(max_dd),
        "calmar": float(calmar),
        "rank_ic_mean": float(ic_mean),
        "rank_ic_ir": float(ic_ir),
        "rank_ic_tstat": float(ic_tstat),
        "q5_minus_q1_mean": float(q_spread),
    }
    return bt_df, summary, quintile_df


if __name__ == "__main__":
    oos_path = Path("data/processed/oos_predictions.parquet")
    oos_df = pd.read_parquet(oos_path)

    rows = []
    for mode in ["long_top", "long_short"]:
        for cost_bps in [0.0, 5.0, 10.0]:
            bt_df, summary, q_df = run_backtest(
                oos_df=oos_df,
                rebalance_every=5,
                mode=mode,
                top_frac=0.2,
                cost_bps=cost_bps,
                periods_per_year=52.0,
            )
            rows.append(summary)

    summary_df = pd.DataFrame(rows)
    out_csv = Path("data/processed/backtest_summary.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_csv, index=False)

    print(f"Saved summary to {out_csv}\n")
    print(summary_df.to_string(index=False))
