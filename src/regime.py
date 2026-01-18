import pandas as pd
import numpy as np
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import os


# CONFIGURATION
FEATURE_PATH = "data/nifty_features_5min.csv"
OUTPUT_PATH = "data/nifty_features_5min_with_regimes.csv"
STATS_PATH = "data/regime_statistics.csv"
PLOTS_DIR = "plots"
HMM_STATES = 3
TRAIN_RATIO = 0.7

def load_and_scale_features():
    print("Loading data...")
    df = pd.read_csv(FEATURE_PATH, parse_dates=["datetime"], index_col="datetime")
    df = df.sort_index()

  
   
    expected_cols = [
        "avg_iv", "iv_spread", "pcr_oi", 
        "delta_CE", "delta_PE", "gamma_CE", "vega_CE", 
        "futures_basis", "spot_ret"
    ]
    
    # 1. Validation: Ensure all columns exist
    missing_cols = [c for c in expected_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"❌ CRITICAL ERROR: Missing features in input file: {missing_cols}")

    # 2. Log actual features used (Refinement applied)
    print(f"✅ HMM Input Features ({len(expected_cols)}): {expected_cols}")
    
    X_raw = df[expected_cols].copy()
    
    # 3. Clean Inf/NaN
    X_raw = X_raw.replace([np.inf, -np.inf], np.nan).ffill().bfill()
    
    # 4. Scale Features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)
    
    return df, X_scaled

def fit_hmm(X):
    print(f"Training HMM on first {TRAIN_RATIO*100:.0f}% of data...")
    n = len(X)
    split = int(TRAIN_RATIO * n)
    X_train = X[:split]
    
    # Task 3.1: Train on first 70% 
    model = GaussianHMM(
        n_components=HMM_STATES, 
        covariance_type="full", 
        n_iter=200, 
        random_state=42,
        verbose=True
    )
    model.fit(X_train)
    
    if model.monitor_.converged:
        print(f"✅ HMM Converged after {model.monitor_.iter} iterations")
    else:
        print("⚠️ HMM did not fully converge. Consider increasing n_iter.")

    # Predict on FULL dataset
    hidden_states = model.predict(X)
    return model, hidden_states

def map_states_to_regimes(df, states):
    """
    Maps states to [-1, 0, 1] based on Mean Returns.
    """
    # Refinement: Handle NaNs in returns safely
    clean_ret = df["spot_ret"].fillna(0)
    
    temp = pd.DataFrame({"state": states, "ret": clean_ret})
    stats = temp.groupby("state")["ret"].mean().sort_values()
    
    print("\n--- State Interpretation (Mean Spot Return) ---")
    print(stats)
    
    sorted_states = stats.index.tolist()
    # Lowest Return -> Downtrend (-1) [cite: 68]
    # Highest Return -> Uptrend (+1) 
    mapping = {
        sorted_states[0]: -1, 
        sorted_states[1]: 0, 
        sorted_states[2]: 1
    }
    print(f"✅ Regime Mapping: {mapping}")
    
    regimes = np.array([mapping[s] for s in states])
    return regimes, mapping


# VISUALIZATIONS & STATISTICS 
def generate_outputs(df, model, mapping):
    os.makedirs(PLOTS_DIR, exist_ok=True)
    
    # 1. Price with Regime Overlay 
    plt.figure(figsize=(14, 7))
    plt.plot(df.index, df["spot_close"], color='gray', alpha=0.3, label='Price')
    colors = {-1: 'red', 0: 'orange', 1: 'green'}
    labels = {-1: 'Downtrend', 0: 'Sideways', 1: 'Uptrend'}
    
    # Plot using scatter for distinct points
    for r in [-1, 0, 1]:
        mask = df["regime"] == r
        if mask.any():
            plt.scatter(df.index[mask], df.loc[mask, "spot_close"], 
                       s=3, color=colors[r], label=labels[r])
            
    plt.title("NIFTY 50 Spot Price with HMM Regimes")
    plt.legend()
    plt.tight_layout() # Refinement applied
    plt.savefig(f"{PLOTS_DIR}/hmm_price_regimes.png", dpi=150)
    plt.close()
    
    # 2. Transition Matrix Heatmap
    plt.figure(figsize=(6, 5))
    sns.heatmap(model.transmat_, annot=True, cmap='Blues', fmt='.2f')
    plt.title("HMM State Transition Matrix")
    plt.tight_layout() # Refinement applied
    plt.savefig(f"{PLOTS_DIR}/hmm_transition_matrix.png", dpi=150)
    plt.close()
    
    # 3. Duration Histogram
    durations = []
    current_reg = df["regime"].iloc[0]
    count = 0
    for r in df["regime"]:
        if r == current_reg:
            count += 1
        else:
            if count > 0: durations.append(count)
            current_reg = r
            count = 1
    if count > 0: durations.append(count) # Add last run
    
    plt.figure(figsize=(8, 5))
    plt.hist(durations, bins=30, color='teal', edgecolor='black', alpha=0.7)
    plt.title("Regime Duration Histogram (5-min Bars)")
    plt.xlabel("Duration (Bars)")
    plt.ylabel("Frequency")
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout() # Refinement applied
    plt.savefig(f"{PLOTS_DIR}/hmm_duration_histogram.png", dpi=150)
    plt.close()

    # 4. Regime Statistics 
    # Group by regime and calculate mean/std for key features
    stats_cols = ["avg_iv", "delta_CE", "gamma_CE", "vega_CE", "spot_ret", "pcr_oi"]
    # Ensure cols exist before selecting
    valid_stats_cols = [c for c in stats_cols if c in df.columns]
    
    regime_stats = df.groupby("regime")[valid_stats_cols].describe().T
    regime_stats.to_csv(STATS_PATH)
    print(f"✅ Regime Statistics saved to {STATS_PATH}")

def main():
    # 1. Load
    df, X_scaled = load_and_scale_features()
    
    # 2. Train
    model, states = fit_hmm(X_scaled)
    
    # 3. Map
    regimes, mapping = map_states_to_regimes(df, states)
    
    # 4. Save Data
    df["hmm_state"] = states
    df["regime"] = regimes
    df.to_csv(OUTPUT_PATH)
    print(f"✅ Saved Classified Data to {OUTPUT_PATH}")
    
    # 5. Visuals & Stats
    generate_outputs(df, model, mapping)
    print(f"✅ All plots generated in /{PLOTS_DIR}")

if __name__ == "__main__":
    main()