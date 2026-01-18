import pandas as pd
import numpy as np
from scipy.stats import norm
import calendar
from datetime import timedelta


# CONFIGURATION
INPUT_PATH = "data/nifty_merged_5min.csv"
OUTPUT_PATH = "data/nifty_features_5min.csv"
RISK_FREE_RATE = 0.065

def get_expiry_date(date):
    """Calculates last Thursday of the month (Expiry)."""
    # Vectorized approach or caching is better, but for safety we use apply
    year, month = date.year, date.month
    last_day = calendar.monthrange(year, month)[1]
    expiry = pd.Timestamp(year, month, last_day)
    while expiry.day_name() != 'Thursday':
        expiry -= timedelta(days=1)
    # If date is past this month's expiry, move to next month
    if date > expiry:
        next_month = date + pd.tseries.offsets.MonthBegin(1)
        return get_expiry_date(next_month)
    return expiry

def bs_greeks_vectorized(S, K, T, r, sigma, option_type):
    """
    Vectorized Black-Scholes Greeks Calculation.
    """
    # Safety clips to prevent math errors
    T = np.maximum(T, 1e-5)
    S = np.maximum(S, 1e-3)
    K = np.maximum(K, 1e-3)
    sigma = np.maximum(sigma, 1e-4)
    
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    
    # Initialize Greeks
    delta = np.zeros_like(S)
    theta = np.zeros_like(S)
    rho = np.zeros_like(S)
    
    # PDF and CDF calls
    n_d1 = norm.pdf(d1)
    cdf_d1 = norm.cdf(d1)
    cdf_d2 = norm.cdf(d2)
    cdf_neg_d1 = norm.cdf(-d1)
    cdf_neg_d2 = norm.cdf(-d2)
    
    # Common Gamma/Vega
    gamma = n_d1 / (S * sigma * np.sqrt(T))
    vega = S * np.sqrt(T) * n_d1 / 100  # Scaled by 100
    
    # Call Specifics
    call_mask = (option_type == 'CE')
    if np.any(call_mask):
        delta[call_mask] = cdf_d1[call_mask]
        theta[call_mask] = (- (S[call_mask] * sigma[call_mask] * n_d1[call_mask]) / (2 * np.sqrt(T[call_mask])) 
                            - r * K[call_mask] * np.exp(-r * T[call_mask]) * cdf_d2[call_mask]) / 365
        rho[call_mask] = K[call_mask] * T[call_mask] * np.exp(-r * T[call_mask]) * cdf_d2[call_mask] / 100

    # Put Specifics
    put_mask = (option_type == 'PE')
    if np.any(put_mask):
        delta[put_mask] = cdf_d1[put_mask] - 1
        theta[put_mask] = (- (S[put_mask] * sigma[put_mask] * n_d1[put_mask]) / (2 * np.sqrt(T[put_mask])) 
                           + r * K[put_mask] * np.exp(-r * T[put_mask]) * cdf_neg_d2[put_mask]) / 365
        rho[put_mask] = -K[put_mask] * T[put_mask] * np.exp(-r * T[put_mask]) * cdf_neg_d2[put_mask] / 100
        
    return delta, gamma, theta, vega, rho

def feature_engineering():
    print("🚀 Starting Feature Engineering...")
    
    # 1. Load Data
    df = pd.read_csv(INPUT_PATH, parse_dates=['datetime'])
    
    # 2. Task 2.1: EMA Indicators (Calculate on Spot Close)
    # Extract unique Spot Data (one row per timestamp)
    spot_df = df[['datetime', 'spot_close']].drop_duplicates().sort_values('datetime').set_index('datetime')
    spot_df['ema_5'] = spot_df['spot_close'].ewm(span=5, adjust=False).mean()
    spot_df['ema_15'] = spot_df['spot_close'].ewm(span=15, adjust=False).mean()
    print("✅ EMAs Calculated")

    # 3. Task 2.2: Greeks for ATM (Requires T calculation)
    # Identify ATM rows
    # Note: Task 1.2 added 'atm_strike'. We assume 'strike' col exists in merged df.
    atm_df = df[df['strike'] == df['atm_strike']].copy()
    
    # Recalculate T (Time to Expiry) for precision
    # This is slow if looped, so we optimize by calculating unique T per day
    unique_dates = pd.to_datetime(atm_df['datetime'].dt.date.unique())
    expiry_map = {d: get_expiry_date(d) for d in unique_dates}
    
    # Map expiry to dataframe
    atm_df['expiry'] = atm_df['datetime'].dt.date.map(expiry_map)
    atm_df['expiry'] = pd.to_datetime(atm_df['expiry']) + pd.Timedelta(hours=15, minutes=30) # 3:30 PM Expiry
    
    # Calculate T in Years
    atm_df['T'] = (atm_df['expiry'] - atm_df['datetime']).dt.total_seconds() / (365 * 24 * 3600)
    
    # Calculate Greeks
    delta, gamma, theta, vega, rho = bs_greeks_vectorized(
        S=atm_df['spot_close'].values,
        K=atm_df['strike'].values,
        T=atm_df['T'].values,
        r=RISK_FREE_RATE,
        sigma=atm_df['iv'].values,
        option_type=atm_df['type'].values
    )
    
    atm_df['delta'] = delta
    atm_df['gamma'] = gamma
    atm_df['theta'] = theta
    atm_df['vega'] = vega
    atm_df['rho'] = rho
    print("✅ ATM Greeks Calculated")

    # 4. Task 2.3: Derived Features
    # Create the final feature dataset indexed by datetime
    features = spot_df.copy()
    
    # Pivot ATM data to get Calls and Puts side-by-side
    # Pivot ATM data to get Calls and Puts side-by-side (now includes vega)
    atm_pivoted = atm_df.pivot_table(
        index='datetime',
        columns='type',
        values=['iv', 'delta', 'gamma', 'vega', 'open_interest']
    )
    
    # Flatten columns (e.g., ('iv', 'CE') -> 'iv_CE')
    atm_pivoted.columns = [f"{c[0]}_{c[1]}" for c in atm_pivoted.columns]
    
    features = features.merge(atm_pivoted, left_index=True, right_index=True, how='left')
    
    # --- Feature Formulas ---
    
    # Average IV & Spread
    features['avg_iv'] = (features['iv_CE'] + features['iv_PE']) / 2
    features['iv_spread'] = features['iv_CE'] - features['iv_PE']
    
    # PCR (Using Full Data, not just ATM)
    # Group full df by datetime to sum Volume/OI across ALL strikes
    full_agg = df.groupby(['datetime', 'type'])[['open_interest', 'volume']].sum().unstack()
    features['pcr_oi'] = full_agg['open_interest']['PE'] / full_agg['open_interest']['CE']
    features['pcr_volume'] = full_agg['volume']['PE'] / full_agg['volume']['CE']
    
    # Futures Basis
    # We need futures close. It's in the merged df.
    fut_df = df[['datetime', 'fut_close']].drop_duplicates().set_index('datetime')
    features = features.merge(fut_df, left_index=True, right_index=True, how='left')
    features['futures_basis'] = (features['fut_close'] - features['spot_close']) / features['spot_close']
    
    # Returns
    features['spot_ret'] = features['spot_close'].pct_change()
    features['fut_ret'] = features['fut_close'].pct_change()
    
    # Delta Neutral Ratio
    features['delta_neutral_ratio'] = features['delta_CE'].abs() / features['delta_PE'].abs()
    
    # Gamma Exposure (ATM) = Spot * Gamma * OI
    # Note: We sum CE and PE contribution
    gamma_exposure_ce = features['gamma_CE'] * features['open_interest_CE']
    gamma_exposure_pe = features['gamma_PE'] * features['open_interest_PE']
    features['gamma_exposure'] = features['spot_close'] * (gamma_exposure_ce + gamma_exposure_pe)

    # 5. Cleanup
    # Handle Infinite ratios (div by zero)
    features.replace([np.inf, -np.inf], np.nan, inplace=True)
    # Fill NaNs (e.g., first row returns, or missing option data)
    features.fillna(method='ffill', inplace=True)
    features.fillna(0, inplace=True) # First row
    
    # Select Final Columns as per Task 2.4
    final_cols = [
        'spot_close', 'ema_5', 'ema_15', # Technicals
        'delta_CE', 'delta_PE', 'gamma_CE', 'vega_CE', 'theta_CE', # Greeks (Just adding CE/PE separate is good context)
        'avg_iv', 'iv_spread', # Volatility
        'pcr_oi', 'pcr_volume', # Sentiment
        'futures_basis', 'spot_ret', 'fut_ret', # Market State
        'delta_neutral_ratio', 'gamma_exposure' # Risk
    ]
    
    # Filter only existing columns
    final_dataset = features[[c for c in final_cols if c in features.columns]]
    
    final_dataset.to_csv(OUTPUT_PATH)
    print(f"✅ Feature Engineering Complete. Saved to {OUTPUT_PATH}")
    print(f"Final Shape: {final_dataset.shape}")

if __name__ == "__main__":
    feature_engineering()