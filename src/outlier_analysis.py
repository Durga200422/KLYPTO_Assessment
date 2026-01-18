import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from scipy.stats import zscore


# CONFIGURATION
TRADES_PATH = "results/trades_train.csv"
FEATURES_PATH = "data/nifty_features_5min_with_regimes.csv"
SPOT_PATH = "data/nifty_spot_5min_clean.csv" # Needed for ATR calculation
PLOTS_DIR = "plots/outlier_analysis"
RESULTS_DIR = "results"

os.makedirs(PLOTS_DIR, exist_ok=True)

def calculate_atr(df, period=14):
    """Calculates ATR using High, Low, Close"""
    high = df['high']
    low = df['low']
    close = df['close'].shift(1)
    
    tr1 = high - low
    tr2 = (high - close).abs()
    tr3 = (low - close).abs()
    
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=period).mean()
    return atr

def load_and_enrich_data():
    print("🔍 Loading & Enriching Data for Task 6...")
    
    # 1. Load Data
    trades = pd.read_csv(TRADES_PATH, parse_dates=['entry_time'])
    features = pd.read_csv(FEATURES_PATH, parse_dates=['datetime'], index_col='datetime')
    spot = pd.read_csv(SPOT_PATH, parse_dates=['datetime'], index_col='datetime')

    
    # 2. Calculate Missing Features (ATR & EMA Gap)
    # ATR requires OHLC from spot data
    spot['atr'] = calculate_atr(spot)
    
    # EMA Gap (Absolute difference captures trend strength)
    # We map these back to the features df
    features['ema_gap'] = (features['ema_5'] - features['ema_15']).abs()
    
    # Merge ATR into features
    features = features.merge(spot[['atr']], left_index=True, right_index=True, how='left')
    
    # 3. Merge Features into Trades
    # Sort for safety
    trades = trades.sort_values('entry_time')
    features = features.sort_index()
    
    merged_data = []
    
    for i, trade in trades.iterrows():
        entry = trade['entry_time']
        if entry in features.index:
            feat_row = features.loc[entry]
            row = trade.to_dict()
            
            # extract ALL required analysis features per Task 6.1
            row.update({
                'avg_iv': feat_row.get('avg_iv', 0),
                'pcr': feat_row.get('pcr_oi', 0),        # PCR (OI-based)
                'atr': feat_row.get('atr', 0),
                'ema_gap': feat_row.get('ema_gap', 0),
                'delta_neutral': feat_row.get('delta_neutral_ratio', 0),
                'gamma_exposure': feat_row.get('gamma_exposure', 0),
                'regime': feat_row.get('regime', 0),
                'hour': entry.hour
            })
            merged_data.append(row)
            
    df = pd.DataFrame(merged_data)
    
    # Handle NaNs (e.g., first few rows for ATR)
    df = df.fillna(0)
    
    print(f"Loaded {len(df)} trades with enriched features (ATR, EMA Gap, PCR included).")
    return df

def identify_outliers(df):
    """Task 6.1: Identify profitable trades beyond 3-sigma."""
    
    # Calculate Z-score of PnL
    df['pnl_zscore'] = zscore(df['pnl'])
    
    # Define Segments
    outliers = df[(df['pnl'] > 0) & (df['pnl_zscore'] > 3)].copy()
    normal_wins = df[(df['pnl'] > 0) & (df['pnl_zscore'] <= 3)].copy()
    
    print(f"\n📊 Segmentation Results:")
    print(f"  • Total Profitable Trades: {len(outliers) + len(normal_wins)}")
    print(f"  • 💎 3-Sigma Outliers: {len(outliers)}")
    print(f"  • ✅ Normal Wins: {len(normal_wins)}")
    
    return outliers, normal_wins

def generate_visualizations(df, outliers, normal_wins):
    """Task 6.2: Create Visualizations"""
    print("\n🎨 Generating Visualizations...")
    
    # 1. Scatter Plot: PnL vs Duration
    plt.figure(figsize=(10, 6))
    plt.scatter(normal_wins['duration'], normal_wins['pnl'], alpha=0.6, label='Normal Wins', color='#3498db')
    plt.scatter(outliers['duration'], outliers['pnl'], s=120, label='Outliers (>3σ)', color='#e74c3c', edgecolors='k')
    plt.title("Trade Performance: PnL vs Duration")
    plt.xlabel("Duration (5-min Bars)")
    plt.ylabel("Profit (PnL)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{PLOTS_DIR}/6_2_scatter_pnl_duration.png")
    plt.close()
    
    # 2. Box Plots: Feature Distributions (Regime, ATR, EMA Gap)
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    plot_df = pd.concat([
        outliers.assign(Type='Outlier'),
        normal_wins.assign(Type='Normal')
    ])
    
    sns.boxplot(data=plot_df, x='Type', y='atr', ax=axes[0], palette='Set2')
    axes[0].set_title("ATR (Volatility) Distribution")
    
    sns.boxplot(data=plot_df, x='Type', y='ema_gap', ax=axes[1], palette='Set2')
    axes[1].set_title("EMA Gap (Trend Strength)")
    
    sns.boxplot(data=plot_df, x='Type', y='pcr', ax=axes[2], palette='Set2')
    axes[2].set_title("PCR (Sentiment)")
    
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/6_2_boxplot_features.png")
    plt.close()
    
    # 3. Correlation Heatmap (REQUIRED for Task 6.2)
    # Focus only on numerical analysis features + PnL
    corr_cols = ['pnl', 'duration', 'atr', 'avg_iv', 'ema_gap', 'pcr', 'gamma_exposure']
    corr_matrix = df[corr_cols].corr()
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Feature Correlation Heatmap (Profitable Trades)")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/6_2_correlation_heatmap.png")
    plt.close()
    
    # 4. Time Distribution
    plt.figure(figsize=(10, 5))
    sns.histplot(outliers['hour'], bins=np.arange(9, 16.5, 1), color='gold', edgecolor='black')
    plt.title("Hourly Distribution of Outlier Trades")
    plt.xlabel("Hour of Day")
    plt.xticks(range(9, 16))
    plt.grid(axis='y', alpha=0.3)
    plt.savefig(f"{PLOTS_DIR}/6_2_time_distribution.png")
    plt.close()

def generate_insights(outliers, normal_wins):
    """Task 6.3: Statistical Summary"""
    
    with open(f"{RESULTS_DIR}/outlier_insights_task6.txt", "w") as f:
        f.write("=== TASK 6.3: OUTLIER INSIGHTS SUMMARY ===\n\n")
        
        # 1. PnL Stats
        avg_out = outliers['pnl'].mean()
        avg_norm = normal_wins['pnl'].mean()
        f.write(f"1. Performance Multiplier: Outliers earn {avg_out/avg_norm:.1f}x more than normal wins.\n")
        
        # 2. Volatility (ATR)
        atr_out = outliers['atr'].mean()
        atr_norm = normal_wins['atr'].mean()
        f.write(f"2. Volatility Context: Outliers avg ATR = {atr_out:.2f} vs Normal = {atr_norm:.2f}\n")
        
        # 3. Trend Strength (EMA Gap)
        gap_out = outliers['ema_gap'].mean()
        gap_norm = normal_wins['ema_gap'].mean()
        f.write(f"3. Trend Strength: Outliers occur when EMA Gap is {gap_out/gap_norm:.1f}x wider.\n")
        
        # 4. Regime
        mode_regime = outliers['regime'].mode()[0]
        regime_label = "Uptrend (+1)" if mode_regime == 1 else "Downtrend (-1)"
        f.write(f"4. Dominant Regime: Most outliers happen in {regime_label}.\n")

    print(f"✅ Insights generated: {RESULTS_DIR}/outlier_insights_task6.txt")

def main():
    # 1. Load & Enrich
    df_trades = load_and_enrich_data()
    
    # 2. Identify
    # Filter for profitable trades only first
    df_wins = df_trades[df_trades['pnl'] > 0].copy()
    
    if df_wins.empty:
        print("⚠️ No profitable trades found in Training data to analyze.")
        return

    outliers, normal_wins = identify_outliers(df_wins)
    
    # 3. Visualize & Report
    if len(outliers) > 0:
        generate_visualizations(df_wins, outliers, normal_wins)
        generate_insights(outliers, normal_wins)
    else:
        print("⚠️ No 3-Sigma Outliers found. Distribution is too tight.")
        
    print(f"✅ Task 6 Complete. Plots saved to {PLOTS_DIR}/")

if __name__ == "__main__":
    main()