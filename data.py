from pathlib import Path
import time
import pandas as pd
import yfinance as yf

TICKERS = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS",
    "HINDUNILVR.NS", "ITC.NS", "SBIN.NS", "BHARTIARTL.NS", "LT.NS",
]

def fetch_to_parquet(
    tickers: list[str],
    start: str = "2019-01-01",
    out_path: str = "data/raw/ohlcv.parquet",
    batch_size: int = 10,
) -> pd.DataFrame:
    frames = []
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i : i + batch_size]
        raw = yf.download(
            tickers=batch,
            start=start,
            auto_adjust=True,
            group_by="ticker",
            threads=True,
            progress=False,
        )
        if raw.empty:
            continue

        for t in batch:
            sub = raw[t] if isinstance(raw.columns, pd.MultiIndex) and t in raw.columns.get_level_values(0) else raw
            sub = sub.dropna(how="all").copy()
            if sub.empty:
                continue
            sub.columns = [str(c).strip().lower().replace(" ", "_") for c in sub.columns]
            sub["date"] = pd.to_datetime(sub.index).tz_localize(None).normalize()
            sub["ticker"] = t
            frames.append(sub.reset_index(drop=True))
        time.sleep(1.0)

    df = pd.concat(frames, ignore_index=True)
    cols = [c for c in ["date", "ticker", "open", "high", "low", "close", "volume"] if c in df.columns]
    df = df[cols].drop_duplicates(subset=["date", "ticker"]).sort_values(["date", "ticker"])

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return df

if __name__ == "__main__":
    df = fetch_to_parquet(TICKERS)
    print(f"Saved {len(df)} rows | Tickers: {df['ticker'].nunique()} | Date range: {df['date'].min().date()} -> {df['date'].max().date()}")
