from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backtest import compute_daily_rank_ic, run_backtest


def generate_tearsheet(
    oos_path: str | Path = "data/processed/oos_predictions.parquet",
    out_path: str | Path = "plots/quant_tearsheet.png",
    mode: str = "long_top",
    rebalance_every: int = 5,
    top_frac: float = 0.2,
    cost_bps: float = 10.0,
) -> None:
    oos_df = pd.read_parquet(oos_path)

    bt_df, summary, q_df = run_backtest(
        oos_df=oos_df,
        rebalance_every=rebalance_every,
        mode=mode,
        top_frac=top_frac,
        cost_bps=cost_bps,
        periods_per_year=52.0,
    )
    ic_series = compute_daily_rank_ic(oos_df)
    ic_roll = ic_series.rolling(21, min_periods=5).mean()

    peak = bt_df["cum_net"].cummax()
    drawdown = (bt_df["cum_net"] / peak - 1.0) * 100.0

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(
        f"Cross-Sectional Alpha Tearsheet | Mode: {mode} | Cost: {cost_bps:.0f} bps | "
        f"Net Sharpe: {summary['net_sharpe']:.2f} | Mean IC: {summary['rank_ic_mean']:.4f}",
        fontsize=13,
        fontweight="bold",
    )

    # 1. Cumulative Return Curve
    ax = axes[0, 0]
    ax.plot(bt_df.index, bt_df["cum_gross"], label="Gross", linewidth=2)
    ax.plot(bt_df.index, bt_df["cum_net"], label=f"Net ({cost_bps:.0f} bps)", linewidth=2)
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_title("Cumulative Growth of 1 Unit Capital")
    ax.set_ylabel("Portfolio Value")
    ax.legend()
    ax.grid(alpha=0.3)

    # 2. Drawdown Chart
    ax = axes[0, 1]
    ax.fill_between(drawdown.index, drawdown.values, 0.0, color="crimson", alpha=0.35)
    ax.plot(drawdown.index, drawdown.values, color="crimson", linewidth=1.2)
    ax.set_title(f"Net Drawdown (Max: {summary['max_drawdown']*100:.2f}%)")
    ax.set_ylabel("Drawdown (%)")
    ax.grid(alpha=0.3)

    # 3. Rolling Rank IC
    ax = axes[1, 0]
    ax.plot(ic_roll.index, ic_roll.values, label="21d Rolling Mean IC", color="tab:blue", linewidth=1.5)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=0.8)
    ax.axhline(summary["rank_ic_mean"], color="tab:green", linestyle=":", linewidth=1.2, label=f"Overall Mean ({summary['rank_ic_mean']:.4f})")
    ax.set_title("Rolling Spearman Rank IC (21-Day)")
    ax.set_ylabel("Rank IC")
    ax.legend()
    ax.grid(alpha=0.3)

    # 4. Quintile Average Forward Returns
    ax = axes[1, 1]
    if not q_df.empty:
        q_cols = [c for c in ["Q1", "Q2", "Q3", "Q4", "Q5"] if c in q_df.columns]
        q_means = q_df[q_cols].mean() * 100.0
        colors = ["#d9534f" if v < 0 else "#2ca02c" for v in q_means.values]
        ax.bar(q_cols, q_means.values, color=colors, alpha=0.85)
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_title("Mean 5-Day Forward Return by Predicted Quintile")
        ax.set_ylabel("Avg 5d Return (%)")
        ax.grid(axis="y", alpha=0.3)
    else:
        ax.text(0.5, 0.5, "Not enough assets for quintiles", ha="center", va="center")
        ax.set_title("Quintile Returns")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)

    print(f"Saved tearsheet to {out}")


if __name__ == "__main__":
    generate_tearsheet(mode="long_top", cost_bps=10.0)

