from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(page_title="FIRST_QUANT Tearsheet", layout="wide")
st.title("Cross-Sectional Equity Alpha — Showcase")
st.caption("Walk-forward LightGBM ranking pipeline (NIFTY sample / research prototype).")

root = Path(__file__).resolve().parent
summary_path = root / "data" / "processed" / "backtest_summary.csv"
plot_candidates = [
    root / "plots" / "quant_tearsheet.png",
    root / "plots" / "tearsheet.png",
]

if summary_path.exists():
    st.subheader("Backtest Summary")
    st.dataframe(pd.read_csv(summary_path), use_container_width=True)
else:
    st.info("`data/processed/backtest_summary.csv` repo mein nahi mila; summary table skip kiya gaya hai.")

plot_path = next((p for p in plot_candidates if p.exists()), None)
if plot_path is not None:
    st.subheader("Tearsheet")
    st.image(str(plot_path), use_container_width=True)
else:
    st.info("`plots/quant_tearsheet.png` repo mein nahi mila; plot push karne ke baad yahan dikhega.")
