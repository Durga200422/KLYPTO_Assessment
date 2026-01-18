import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os


# We need features (Regime, EMAs) AND price data (Open/Close)
FEATURES_PATH = "data/nifty_features_5min_with_regimes.csv"
SPOT_PATH = "data/nifty_spot_5min_clean.csv" # To get 'Open' prices for strict execution
RESULTS_DIR = "results"
PLOTS_DIR = "plots"
TRAIN_RATIO = 0.7  # Split for backtest 

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

def calculate_professional_metrics(trades_df, equity_curve):
    """
    Calculates metrics requested in Task 4.2: Total Return, Sharpe, Sortino, 
    Calmar, MaxDD, Win Rate, Profit Factor. 
    """
    if trades_df.empty:
        return {"Total Return": 0}

    # 1. Time-Series Metrics
    returns = equity_curve.pct_change().fillna(0)
    
    # CAGR (Annualized Return) - Assuming ~18900 candles/year (75/day * 252)
    total_candles = len(equity_curve)
    years = total_candles / (75 * 252)
    total_return = (equity_curve.iloc[-1] / equity_curve.iloc[0]) - 1
    cagr = (1 + total_return) ** (1 / max(years, 0.1)) - 1

    # Annualized Volatility
    volatility = returns.std() * np.sqrt(75 * 252)
    
    # Risk-Free Rate (6.5% as per PDF)
    rf = 0.065
    
    # Sharpe Ratio
    sharpe = (cagr - rf) / volatility if volatility != 0 else 0
    
    # Sortino Ratio (Downside Volatility only)
    downside_returns = returns[returns < 0]
    downside_vol = downside_returns.std() * np.sqrt(75 * 252)
    sortino = (cagr - rf) / downside_vol if downside_vol != 0 else 0
    
    # Max Drawdown
    running_max = equity_curve.cummax()
    drawdown = (equity_curve - running_max) / running_max
    max_dd = drawdown.min()
    
    # Calmar Ratio
    calmar = cagr / abs(max_dd) if max_dd != 0 else 0
    
    # 2. Trade-Level Metrics
    wins = trades_df[trades_df['pnl'] > 0]
    losses = trades_df[trades_df['pnl'] <= 0]
    
    win_rate = len(wins) / len(trades_df)
    profit_factor = abs(wins['pnl'].sum() / losses['pnl'].sum()) if not losses.empty else np.inf
    avg_duration = trades_df['duration'].mean()
    
    metrics = {
        "Total Return": total_return,
        "Sharpe Ratio": sharpe,
        "Sortino Ratio": sortino,
        "Calmar Ratio": calmar,
        "Max Drawdown": max_dd,
        "Win Rate": win_rate,
        "Profit Factor": profit_factor,
        "Avg Trade Duration": avg_duration,
        "Total Trades": len(trades_df)
    }
    return metrics

def run_backtest(df, dataset_name="Full"):
    print(f"\n--- Running Backtest: {dataset_name} ---")
    
    # Signal Generation [cite: 89, 96]
    df['ema_cross_up'] = (df['ema_5'] > df['ema_15']) & (df['ema_5'].shift(1) <= df['ema_15'].shift(1))
    df['ema_cross_down'] = (df['ema_5'] < df['ema_15']) & (df['ema_5'].shift(1) >= df['ema_15'].shift(1))
    
    trades = []
    position = 0 # 0: Flat, 1: Long, -1: Short
    entry_price = 0.0
    entry_idx = 0
    
    equity = [100000] # Start Capital
    
    # Iterate candle-by-candle to simulate "Next Open" execution
    # We use 'spot_open' for execution and 'spot_close' for signals
    
    for i in range(1, len(df)):
        # Data at moment of execution (Open of current bar i)
        curr_open = df['spot_open'].iloc[i] 
        curr_time = df.index[i]
        
        # Data at moment of signal generation (Close of previous bar i-1)
        prev_close_row = df.iloc[i-1]
        
        # Check Exits first (Standard EMA Cross Exit)
        if position == 1 and prev_close_row['ema_cross_down']:
            gross_pnl = curr_open - entry_price
            # Cost = 0.05% of turnover (Entry + Exit)
            cost = (entry_price + curr_open) * 0.0005 
            pnl = gross_pnl - cost
            
            trades.append({
                'entry_time': df.index[entry_idx],
                'exit_time': curr_time,
                'type': 'Long',
                'entry_price': entry_price,
                'exit_price': curr_open,
                'pnl': pnl,
                'duration': i - entry_idx
            })
            position = 0
            
        elif position == -1 and prev_close_row['ema_cross_up']:
            gross_pnl = entry_price - curr_open
            cost = (entry_price + curr_open) * 0.0005 
            pnl = gross_pnl - cost
            
            trades.append({
                'entry_time': df.index[entry_idx],
                'exit_time': curr_time,
                'type': 'Short',
                'entry_price': entry_price,
                'exit_price': curr_open,
                'pnl': pnl,
                'duration': i - entry_idx
            })
            position = 0

        # Check Entries (Regime Filter + Signal) [cite: 89, 90, 96, 97]
        if position == 0:
            # LONG: Cross Up + Regime +1
            if prev_close_row['ema_cross_up'] and prev_close_row['regime'] == 1:
                position = 1
                entry_price = curr_open # Enter at Open [cite: 91]
                entry_idx = i
            
            # SHORT: Cross Down + Regime -1
            elif prev_close_row['ema_cross_down'] and prev_close_row['regime'] == -1:
                position = -1
                entry_price = curr_open # Enter at Open [cite: 98]
                entry_idx = i
                
        # Mark to Market (Equity Curve) - Simplification using Close
        curr_close = df['spot_close'].iloc[i]
        prev_close = df['spot_close'].iloc[i-1]
        
        if position == 1:
            equity.append(equity[-1] * (curr_close / prev_close))
        elif position == -1:
            equity.append(equity[-1] * (2 - (curr_close / prev_close))) # Inverse return approximation
        else:
            equity.append(equity[-1])

    # Compile Results
    trades_df = pd.DataFrame(trades)
    equity_series = pd.Series(equity, index=df.index)
    metrics = calculate_professional_metrics(trades_df, equity_series)
    
    return trades_df, equity_series, metrics

def plot_results(train_eq, test_eq):
    plt.figure(figsize=(12, 6))
    plt.plot(train_eq.index, train_eq, label='Training (70%)', color='blue')
    plt.plot(test_eq.index, test_eq, label='Testing (30%)', color='orange')
    plt.title("Strategy Equity Curve: EMA 5/15 + Regime Filter")
    plt.ylabel("Equity")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{PLOTS_DIR}/equity_curve_combined.png")
    plt.close()

def main():
    print("Loading Data...")
    # Load Features (Regimes, EMAs)
    feat_df = pd.read_csv(FEATURES_PATH, parse_dates=['datetime'], index_col='datetime')
    
    # Load Spot Prices (to get 'Open' price for strict execution)
    spot_df = pd.read_csv(SPOT_PATH, parse_dates=['datetime'], index_col='datetime')
    spot_df = spot_df.rename(columns={'open': 'spot_open'}) # Avoid conflict
    
    # Merge 'spot_open' into features
    df = feat_df.merge(spot_df[['spot_open']], left_index=True, right_index=True, how='left')
    df = df.sort_index().dropna()
    
    # Split Train (70%) / Test (30%) [cite: 105, 106]
    split_idx = int(len(df) * TRAIN_RATIO)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    
    # Run Strategies
    tr_trades, tr_equity, tr_metrics = run_backtest(train_df, "Train")
    te_trades, te_equity, te_metrics = run_backtest(test_df, "Test")
    
    # Align Test Equity for plotting (Start where Train ended)
    scaling_factor = tr_equity.iloc[-1] / te_equity.iloc[0]
    te_equity_scaled = te_equity * scaling_factor
    
    # Reporting
    results = pd.DataFrame([tr_metrics, te_metrics], index=['Train', 'Test']).T
    print("\n=== FINAL BACKTEST RESULTS (Task 4.2) ===")
    print(results)
    
    results.to_csv(f"{RESULTS_DIR}/backtest_metrics.csv")
    tr_trades.to_csv(f"{RESULTS_DIR}/trades_train.csv")
    te_trades.to_csv(f"{RESULTS_DIR}/trades_test.csv")
    
    plot_results(tr_equity, te_equity_scaled)
    print(f"✅ Results saved to {RESULTS_DIR}/")

if __name__ == "__main__":
    main()