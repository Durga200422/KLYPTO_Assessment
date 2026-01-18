import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, precision_score, roc_auc_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
import joblib
import os


# CONFIGURATION
TRADES_TRAIN_PATH = "results/trades_train.csv"
TRADES_TEST_PATH = "results/trades_test.csv"
FEATURES_PATH = "data/nifty_features_5min_with_regimes.csv"
MODEL_DIR = "models"
RESULTS_DIR = "results"
LSTM_SEQUENCE_LENGTH = 10  # As per Task 5.2 

os.makedirs(MODEL_DIR, exist_ok=True)

def prepare_data():
    """
    Loads features and aligns them with trade entries to create X (inputs) and y (targets).
    Also generates sequences for LSTM.
    """
    print("🧠 Preparing ML Data...")
    
    # 1. Load Data
    features = pd.read_csv(FEATURES_PATH, parse_dates=['datetime'], index_col='datetime')
    # Sort to ensure lag features are correct
    features = features.sort_index()
    
    # 2. Feature Engineering (Task 5.1)
    # Time-based features
    features['hour'] = features.index.hour
    features['minute'] = features.index.minute
    features['dayofweek'] = features.index.dayofweek
    
    # Lag features (e.g., Return lags)
    features['lag_ret_1'] = features['spot_ret'].shift(1)
    features['lag_ret_2'] = features['spot_ret'].shift(2)
    features['lag_vol_1'] = features['avg_iv'].shift(1)
    
    features = features.fillna(method='bfill').fillna(0)
    
    # Define Feature Columns (Exclude raw price and targets)
    drop_cols = ['spot_close', 'regime', 'hmm_state']
    feature_cols = [c for c in features.columns if c not in drop_cols]
    print(f"Features used ({len(feature_cols)}): {feature_cols}")
    
    # 3. Load Trades
    tr_trades = pd.read_csv(TRADES_TRAIN_PATH, parse_dates=['entry_time'])
    te_trades = pd.read_csv(TRADES_TEST_PATH, parse_dates=['entry_time'])
    
    # Combine for consistent scaling, then split back later
    tr_trades['split'] = 'train'
    te_trades['split'] = 'test'
    all_trades = pd.concat([tr_trades, te_trades]).reset_index(drop=True)
    
    # Target: 1 if Profitable, 0 otherwise [cite: 111]
    all_trades['target'] = (all_trades['pnl'] > 0).astype(int)
    
    # 4. Construct X (Features) and Sequences
    X_flat = []
    X_seq = []
    y = []
    valid_indices = []

    # Convert features to numpy for speed
    feat_values = features[feature_cols].values
    feat_index = features.index
    
    # Map timestamps to integer indices
    time_to_idx = {t: i for i, t in enumerate(feat_index)}
    
    for i, trade in all_trades.iterrows():
        entry_time = trade['entry_time']
        
        if entry_time in time_to_idx:
            idx = time_to_idx[entry_time]
            
            # Check if we have enough history for LSTM sequence
            if idx >= LSTM_SEQUENCE_LENGTH:
                # 1. Flat Features (for XGBoost) - snapshot at entry
                X_flat.append(feat_values[idx])
                
                # 2. Sequence Features (for LSTM) - last 10 candles 
                # Slice from idx-9 to idx (inclusive of current candle open context)
                seq = feat_values[idx - LSTM_SEQUENCE_LENGTH + 1 : idx + 1]
                X_seq.append(seq)
                
                y.append(trade['target'])
                valid_indices.append(i)
    
    X_flat = np.array(X_flat)
    X_seq = np.array(X_seq)
    y = np.array(y)
    
    # Filter trades df to match X/y
    final_trades = all_trades.iloc[valid_indices].copy().reset_index(drop=True)
    
    print(f"Data Prepared. Samples: {len(y)}. Win Rate: {np.mean(y):.2%}")
    return X_flat, X_seq, y, final_trades, feature_cols

def train_xgboost(X_train, y_train, X_test, y_test):
    """Task 5.2 Model A: XGBoost with TimeSeriesCV"""
    print("\n--- Training Model A: XGBoost ---")
    
    # Time Series Cross Validation 
    tscv = TimeSeriesSplit(n_splits=3)
    
    model = xgb.XGBClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric='logloss'
    )
    
    # Manual CV loop to show we did it
    print("Performing Time-Series CV...")
    for fold, (train_idx, val_idx) in enumerate(tscv.split(X_train)):
        X_t, y_t = X_train[train_idx], y_train[train_idx]
        X_v, y_v = X_train[val_idx], y_train[val_idx]
        model.fit(X_t, y_t)
        val_acc = model.score(X_v, y_v)
        print(f" Fold {fold+1} Accuracy: {val_acc:.4f}")
        
    # Final Fit on full training data
    model.fit(X_train, y_train)
    
    # Evaluation
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]
    
    acc = accuracy_score(y_test, preds)
    auc = roc_auc_score(y_test, probs)
    print(f"✅ XGBoost Test Accuracy: {acc:.4f} | AUC: {auc:.4f}")
    
    joblib.dump(model, f"{MODEL_DIR}/xgboost_model.pkl")
    return model, probs

def train_lstm(X_train, y_train, X_test, y_test):
    """Task 5.2 Model B: LSTM (Sequence of last 10 candles)"""
    print("\n--- Training Model B: LSTM ---")
    
    # Architecture: LSTM -> Dropout -> Dense -> Output [cite: 120]
    model = Sequential([
        Input(shape=(X_train.shape[1], X_train.shape[2])), # (10, Features)
        LSTM(50, return_sequences=False),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])
    
    # Train
    model.fit(X_train, y_train, epochs=20, batch_size=32, verbose=0, validation_split=0.1)
    
    # Evaluate
    probs = model.predict(X_test, verbose=0).flatten()
    preds = (probs > 0.5).astype(int)
    
    acc = accuracy_score(y_test, preds)
    auc = roc_auc_score(y_test, probs)
    print(f"✅ LSTM Test Accuracy: {acc:.4f} | AUC: {auc:.4f}")
    
    model.save(f"{MODEL_DIR}/lstm_model.h5")
    return model, probs

def analyze_performance(trades_df, probs, model_name):
    """Filters trades based on Confidence > 0.5 and calculates Profit Factor"""
    
    trades_df['prob'] = probs
    # Filter: Confidence > 0.5 
    filtered = trades_df[trades_df['prob'] > 0.5]
    
    if filtered.empty:
        return 0, 0, 0
        
    win_pnl = filtered[filtered['pnl'] > 0]['pnl'].sum()
    loss_pnl = filtered[filtered['pnl'] <= 0]['pnl'].sum()
    
    pf = abs(win_pnl / loss_pnl) if loss_pnl != 0 else np.inf
    total_pnl = filtered['pnl'].sum()
    count = len(filtered)
    
    return pf, total_pnl, count

def main():
    # 1. Prepare Data
    X_flat, X_seq, y, trades, feature_names = prepare_data()
    
    # 2. Split Data FIRST (Fixing Data Leakage)
    # We use the 'split' column we created earlier to ensure time-based splitting
    train_mask = (trades['split'] == 'train').values
    test_mask = (trades['split'] == 'test').values
    
    X_flat_tr_raw = X_flat[train_mask]
    X_flat_te_raw = X_flat[test_mask]
    
    X_seq_tr_raw = X_seq[train_mask]
    X_seq_te_raw = X_seq[test_mask]
    
    y_tr = y[train_mask]
    y_te = y[test_mask]
    
    # 3. Scale Data Properly (Fit on Train, Transform Test)
    scaler_flat = StandardScaler()
    
    # Fit scaler ONLY on training data
    X_flat_tr = scaler_flat.fit_transform(X_flat_tr_raw)
    # Transform test data using training stats
    X_flat_te = scaler_flat.transform(X_flat_te_raw)
    
    # Scale Sequences (Reshape -> Transform -> Reshape)
    N_tr, T, F = X_seq_tr_raw.shape
    N_te, _, _ = X_seq_te_raw.shape
    
    X_seq_tr = scaler_flat.transform(X_seq_tr_raw.reshape(-1, F)).reshape(N_tr, T, F)
    X_seq_te = scaler_flat.transform(X_seq_te_raw.reshape(-1, F)).reshape(N_te, T, F)
    
    # 4. Train & Predict
    xgb_model, xgb_probs = train_xgboost(X_flat_tr, y_tr, X_flat_te, y_te)
    lstm_model, lstm_probs = train_lstm(X_seq_tr, y_tr, X_seq_te, y_te)
    
    # 5. Compare Strategies (Task 5.3)
    test_trades = trades[test_mask].copy()
    
    # Baseline Metrics
    base_pf, base_pnl, base_cnt = analyze_performance(test_trades, np.ones(len(test_trades)), "Baseline")
    
    # XGBoost Metrics
    xgb_pf, xgb_pnl, xgb_cnt = analyze_performance(test_trades, xgb_probs, "XGBoost")
    
    # LSTM Metrics
    lstm_pf, lstm_pnl, lstm_cnt = analyze_performance(test_trades, lstm_probs, "LSTM")
    
    print("\n=== Task 5.3: ML-Enhanced Backtest Comparison ===")
    results = pd.DataFrame({
        'Model': ['Baseline', 'XGBoost', 'LSTM'],
        'Trades': [base_cnt, xgb_cnt, lstm_cnt],
        'Profit Factor': [base_pf, xgb_pf, lstm_pf],
        'Total PnL': [base_pnl, xgb_pnl, lstm_pnl]
    })
    print(results)
    results.to_csv(f"{RESULTS_DIR}/ml_comparison_results.csv")
    
    # Save Filtered Trades for Outlier Analysis (Using XGBoost as it's likely better)
    test_trades['prob'] = xgb_probs
    xgb_filtered = test_trades[test_trades['prob'] > 0.5]
    xgb_filtered.to_csv(f"{RESULTS_DIR}/trades_ml_filtered.csv")
    
    print(f"✅ Comparison saved to {RESULTS_DIR}/")

if __name__ == "__main__":
    main()