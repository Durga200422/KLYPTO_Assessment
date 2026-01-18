import os
import pandas as pd
import numpy as np

REPORT_PATH = "data/data_cleaning_report.txt"
os.makedirs("data", exist_ok=True)

def clean_spot(path="data/nifty_spot_5min.csv"):
    print("🧹 Cleaning Spot Data...")
    df = pd.read_csv(path, parse_dates=["datetime"], index_col="datetime")
    
    report = []
    
    # 1. Handle Missing Values
    na_before = df.isna().sum().sum()
    df = df.dropna(how="all")       # Drop empty rows
    df = df.ffill().bfill()         # Forward fill, then backward fill
    na_after = df.isna().sum().sum()
    report.append(f"Spot: NaNs fixed: {na_before} -> {na_after}")

    # 2. Outlier Removal (Winsorization)
    ret = df["close"].pct_change()
    thresh = 0.05  # 5% move in 5 mins is a freak event for an Index
    outlier_mask = ret.abs() > thresh
    outliers_count = outlier_mask.sum()
    
    if outliers_count > 0:
        # Cap values to threshold
        df.loc[outlier_mask, "close"] = df["close"].shift()[outlier_mask] * (1 + np.sign(ret[outlier_mask]) * thresh)
    
    report.append(f"Spot: Capped {outliers_count} outliers (> {thresh*100:.1f}% move).")

    
    # Round to nearest 50
    df["atm_strike"] = (df["close"] / 50).round().astype(int) * 50
    report.append("Spot: calculated dynamic 'atm_strike' column.")

    df.to_csv("data/nifty_spot_5min_clean.csv")
    return df, report

def clean_futures(path="data/nifty_futures_5min.csv"):
    print("🧹 Cleaning Futures Data...")
    df = pd.read_csv(path, parse_dates=["datetime"], index_col="datetime")
    
    report = []
    
    # 1. Missing Values
    na_before = df.isna().sum().sum()
    df = df.dropna(how="all")
    df = df.ffill().bfill()
    na_after = df.isna().sum().sum()
    report.append(f"Futures: NaNs fixed: {na_before} -> {na_after}")

    # 2. Outliers
    ret = df["close"].pct_change()
    thresh = 0.05 # 5% threshold
    mask = ret.abs() > thresh
    count = mask.sum()
    
    if count > 0:
        df.loc[mask, "close"] = df["close"].shift()[mask] * (1 + np.sign(ret[mask]) * thresh)
        
    report.append(f"Futures: Capped {count} outliers (> {thresh*100:.1f}% move).")

    df.to_csv("data/nifty_futures_5min_clean.csv")
    return df, report

def clean_options(path="data/nifty_options_5min.csv"):
    print("🧹 Cleaning Options Data...")
    df = pd.read_csv(path, parse_dates=["datetime"])
    
    report = []
    
    # 1. Missing Values
    na_before = df.isna().sum().sum()
    df = df.dropna(how="all")
    
    # Critical: Handle specific columns differently
    df["iv"] = df["iv"].ffill().bfill() # Volatility persists
    df["ltp"] = df["ltp"].ffill().bfill()
    df["open_interest"] = df["open_interest"].fillna(0) # No data = No OI
    df["volume"] = df["volume"].fillna(0)
    
    na_after = df.isna().sum().sum()
    report.append(f"Options: NaNs fixed: {na_before} -> {na_after}")

    # 2. Outlier Removal in LTP
    
    thresh = 5.0 # 500%
    df['prev_ltp'] = df.groupby(['strike', 'type'])['ltp'].shift(1)
    df['ret'] = (df['ltp'] - df['prev_ltp']) / df['prev_ltp']
    
    mask = df['ret'].abs() > thresh
    outlier_count = mask.sum()
    
    # Only if we find massive errors, we cap. Otherwise leave options alone.
    if outlier_count > 0:
        df.loc[mask, 'ltp'] = df.loc[mask, 'prev_ltp'] * (1 + np.sign(df.loc[mask, 'ret']) * thresh)
    
    report.append(f"Options: Capped {outlier_count} extreme anomalies (> {thresh*100:.0f}%).")
    
    # Cleanup helper columns
    df = df.drop(columns=['prev_ltp', 'ret'])

    df.to_csv("data/nifty_options_5min_clean.csv", index=False)
    return df, report

def align_and_merge(spot, fut, opt):
    print("🔗 Aligning and Merging Data...")
    
    # 1. Align Timestamps (Intersection)
    common_idx = spot.index.intersection(fut.index)
    # Options usually have the same timestamps, but let's ensure
    opt_unique_times = opt["datetime"].unique()
    common_idx = common_idx.intersection(opt_unique_times)
    
    report_line = f"Alignment: Intersecting {len(spot)} spot rows with {len(fut)} futures rows -> {len(common_idx)} aligned timestamps."

    # Filter all dfs
    spot_aligned = spot.loc[common_idx].sort_index()
    fut_aligned  = fut.loc[common_idx].sort_index()
    opt_aligned  = opt[opt["datetime"].isin(common_idx)].copy().sort_values(["datetime", "strike", "type"])

    # Save Intermediate Aligned Files (Task 1.2 deliverables)
    spot_aligned.to_csv("data/nifty_spot_5min_clean.csv")
    fut_aligned.to_csv("data/nifty_futures_5min_clean.csv")
    opt_aligned.to_csv("data/nifty_options_5min_clean.csv", index=False)


    # TASK 1.3: DATA MERGING (Deliverable: nifty_merged_5min.csv)
    # Strategy: Merge Spot and Futures columns INTO the Options dataframe.
    # This creates a "Long Format" dataset where every option row also knows the underlying Spot/Fut price.
    
    # Rename columns to avoid collisions
    spot_renamed = spot_aligned[['close', 'atm_strike']].rename(columns={'close': 'spot_close'})
    fut_renamed = fut_aligned[['close']].rename(columns={'close': 'fut_close'})
    
    # Merge
    merged_df = pd.merge(opt_aligned, spot_renamed, left_on='datetime', right_index=True, how='left')
    merged_df = pd.merge(merged_df, fut_renamed, left_on='datetime', right_index=True, how='left')
    
    merged_path = "data/nifty_merged_5min.csv"
    merged_df.to_csv(merged_path, index=False)
    
    return [report_line, f"Merging: Created {merged_path} with shape {merged_df.shape}"]

def main():
    spot, r1 = clean_spot()
    fut,  r2 = clean_futures()
    opt,  r3 = clean_options()

    merge_report = align_and_merge(spot, fut, opt)

    # Write Full Report
    full_report = r1 + r2 + r3 + ["\n--- Alignment & Merging ---"] + merge_report
    with open(REPORT_PATH, "w") as f:
        f.write("Task 1.2 & 1.3 – Data Cleaning & Merging Report\n")
        f.write("===============================================\n\n")
        for line in full_report:
            f.write(line + "\n")
            
    print(f"✅ Data Cleaning & Merging Complete. Report: {REPORT_PATH}")

if __name__ == "__main__":
    main()