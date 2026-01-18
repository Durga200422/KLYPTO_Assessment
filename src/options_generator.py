import pandas as pd
import numpy as np
from scipy.stats import norm


# CONFIGURATION
RISK_FREE_RATE = 0.065
STRIKE_STEP = 50     # Nifty strikes are usually 50 apart
STRIKES_OFFSET = [-100, -50, 0, 50, 100]  # ATM-2 to ATM+2

def black_scholes_vectorized(S, K, T, r, sigma, option_type='call'):
    """
    Vectorized Black-Scholes pricing & Greeks.
    S: Spot Price (array)
    K: Strike Price (array)
    T: Time to Expiry (years) (array)
    r: Risk-free rate (scalar)
    sigma: Implied Volatility (array)
    """
    # Avoid division by zero for T=0
    T = np.maximum(T, 1e-5)
    
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    
    if option_type == 'call':
        price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        delta = norm.cdf(d1)
        theta = (- (S * sigma * norm.pdf(d1)) / (2 * np.sqrt(T)) 
                 - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365 # Per day
    else: # put
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
        delta = norm.cdf(d1) - 1
        theta = (- (S * sigma * norm.pdf(d1)) / (2 * np.sqrt(T)) 
                 + r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365 # Per day

    # Gamma, Vega, Rho are same for Call/Put (approx) or symmetric
    gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
    vega = S * np.sqrt(T) * norm.pdf(d1) / 100  # Divide by 100 for % change
    rho = K * T * np.exp(-r * T) * norm.cdf(d2 if option_type == 'call' else -d2) / 100

    return price, delta, gamma, theta, vega, rho

def generate_options_data(spot_df, futures_df):
    """
    Generates synthetic options chain: ATM-2 to ATM+2 for Calls & Puts.
    """
    print("🚀 Starting Vectorized Options Generation...")
    
    # 1. Align Data
    # Ensure spot and futures indices match
    common_idx = spot_df.index.intersection(futures_df.index)
    spot = spot_df.loc[common_idx].copy()
    
    # 2. Calculate ATM Strike
    # Round spot to nearest 50
    spot['atm_strike'] = (spot['close'] / STRIKE_STEP).round().astype(int) * STRIKE_STEP

    
    # 3. Time to Expiry (T) extraction from Futures data
    # We reverse-engineer T from the Cost of Carry formula: F = S * e^(rT) -> T = ln(F/S) / r
    # This ensures perfect synchronization with our Futures data.
    F = futures_df.loc[common_idx, 'close']
    S = spot['close']
    
    # Handle tiny errors where F < S slightly due to noise or expiry
    T_series = np.log(F / S) / RISK_FREE_RATE
    T_series = T_series.clip(lower=1/365/24) # Minimum 1 hour to avoid zeros
    T_series = T_series.replace([np.inf, -np.inf], 1/365/24).fillna(1/365/24)

    # 4. Volatility Modeling (Synthetic IV)
    # Simple model: Realized Volatility of last 20 candles + Premium
    returns = spot['close'].pct_change()
    realized_vol = returns.rolling(window=20).std() * np.sqrt(252 * 75) # Annualized (75 candles/day approx)
    realized_vol = realized_vol.fillna(0.15) # Default to 15% IV
    
    # Create a list to store all option rows
    all_options = []

    for offset in STRIKES_OFFSET:
        # Calculate dynamic strike for whole column
        strike_series = spot['atm_strike'] + offset
        
        # Add "Smile": OTM options get higher IV
        # Simple heuristic: Increase IV by 1% for every 50 pts away from ATM
        smile_adjustment = (abs(offset) / 50) * 0.01 
        iv_series = realized_vol + 0.02 + smile_adjustment # Base premium + smile
        
        for opt_type in ['call', 'put']:
            price, delta, gamma, theta, vega, rho = black_scholes_vectorized(
                S=S.values,
                K=strike_series.values,
                T=T_series.values,
                r=RISK_FREE_RATE,
                sigma=iv_series.values,
                option_type=opt_type
            )
            
            # Create DataFrame for this specific Strike+Type
            temp_df = pd.DataFrame({
                'datetime': common_idx,
                'strike': strike_series,
                'type': 'CE' if opt_type == 'call' else 'PE',
                'ltp': price,
                'iv': iv_series,
                'delta': delta,
                'gamma': gamma,
                'theta': theta,
                'vega': vega,
                'rho': rho,
                'open_interest': np.random.randint(1000, 50000, size=len(common_idx)), # Mock OI
                'volume': np.random.randint(100, 5000, size=len(common_idx)) # Mock Volume
            })
            
            all_options.append(temp_df)

    # Combine and Sort
    final_options = pd.concat(all_options)
    final_options = final_options.sort_values(['datetime', 'strike'])
    
    output_path = "data/nifty_options_5min.csv"
    final_options.to_csv(output_path, index=False)
    print(f"✅ Created {output_path} with {len(final_options)} rows")
    return final_options

