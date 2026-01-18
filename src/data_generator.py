import os
import pandas as pd
import numpy as np
from datetime import timedelta
import calendar


# CONFIGURATION
RISK_FREE_RATE = 0.065      
VOLATILITY_WINDOW = 20      
BASE_OI = 1_000_000         # Base open interest level
OI_VOL = 5_000              # Step size for OI random walk


def get_monthly_expiry(dt: pd.Timestamp) -> pd.Timestamp:
    """
    Returns the last Thursday of the month for the given date.
    """
    year, month = dt.year, dt.month
    last_day = calendar.monthrange(year, month)[1]
    expiry = pd.Timestamp(year, month, last_day)
    # Walk backwards to last Thursday
    while expiry.day_name() != "Thursday":
        expiry -= timedelta(days=1)
    return expiry


def generate_synthetic_data(kaggle_csv_path: str):
    """
    Generate:
      - data/nifty_spot_5min.csv   (from Kaggle 1-min data)
      - data/nifty_futures_5min.csv (synthetic futures via cost-of-carry + OI)

    Assumes Kaggle timestamps are in exchange local time or UTC but converted
    to a timezone-naive index for safe arithmetic.
    """
    
    # Ensure output directory exists
    os.makedirs("data", exist_ok=True)

    
    # 1. LOAD & PREPARE SPOT DATA (Task 1.1 – NIFTY 50 Spot)
    print("Loading Kaggle data from:", kaggle_csv_path)
    df = pd.read_csv(kaggle_csv_path)

    # Convert to datetime
    df["date"] = pd.to_datetime(df["date"])

    # Remove timezone if present (make it naive so it matches naive expiry)
    if df["date"].dt.tz is not None:
        df["date"] = df["date"].dt.tz_localize(None)

    df = df.set_index("date").sort_index()

    # Filter last 1 year based on max timestamp
    end_date = df.index.max()
    start_date = end_date - timedelta(days=365)
    df_1y = df[df.index >= start_date]

    # Resample to 5-minute OHLCV
    spot_5min = (
        df_1y
        .resample("5min")
        .agg({
            "open":  "first",
            "high":  "max",
            "low":   "min",
            "close": "last",
            "volume": "sum"
        })
        .dropna()
    )

    spot_path = "data/nifty_spot_5min.csv"
    spot_5min.to_csv(spot_path)
    print(f"✅ Created {spot_path} with shape {spot_5min.shape}")

    # 2. GENERATE SYNTHETIC FUTURES (Task 1.1 – NIFTY Futures)
    futures_rows = []

    # Initialize a random-walk OI
    oi = BASE_OI

    # Precompute monthly expiry for speed: cache by (year, month)
    expiry_cache = {}

    for ts, row in spot_5min.iterrows():
        ym = (ts.year, ts.month)
        if ym not in expiry_cache:
            expiry_cache[ym] = get_monthly_expiry(ts)
        expiry = expiry_cache[ym]

        # If after expiry, use next month’s expiry
        if ts > expiry:
            next_month = ts + pd.offsets.MonthBegin(1)
            expiry = get_monthly_expiry(next_month)
            expiry_cache[(expiry.year, expiry.month)] = expiry

        # Time to expiry in years
        T_seconds = (expiry - ts).total_seconds()
        T = max(T_seconds, 0) / (365 * 24 * 3600)  # safe for pricing

        carry_factor = np.exp(RISK_FREE_RATE * T)

        fut_open  = row["open"]  * carry_factor
        fut_high  = row["high"]  * carry_factor
        fut_low   = row["low"]   * carry_factor
        fut_close = row["close"] * carry_factor

        # Bounded random-walk OI
        oi_step = np.random.normal(0, OI_VOL)
        oi = max(100_000, oi + oi_step)  # keep positive and not too small

        futures_rows.append({
            "datetime": ts,
            "open":  float(fut_open),
            "high":  float(fut_high),
            "low":   float(fut_low),
            "close": float(fut_close),
            "volume": int(row["volume"]),   # reuse spot volume profile
            "open_interest": int(oi),
        })

    futures_df = pd.DataFrame(futures_rows).set_index("datetime").sort_index()

    futures_path = "data/nifty_futures_5min.csv"
    futures_df.to_csv(futures_path)
    print(f"✅ Created {futures_path} with shape {futures_df.shape}")

    print("⚠️ Options chain generation (nifty_options_5min.csv) will be implemented separately using py_vollib.")
    return spot_5min, futures_df


# usage:
# generate_synthetic_data("NIFTY 50_minute.csv")  # or INDIA VIX_minute.csv if you test on VIX
