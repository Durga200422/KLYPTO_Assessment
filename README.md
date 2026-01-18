# 🔍 Quantitative Trading System
### KLYPTO Machine Learning Engineer Assessment


## 🎯 Overview
This repository contains an end-to-end quantitative trading pipeline designed to trade NIFTY 50 Futures based on a hybrid approach: Technical Analysis (5/15 EMA) + Statistical Regime Detection (HMM) + Machine Learning Verification (XGBoost/LSTM).

The system is built to simulate a rigorous institutional workflow, prioritizing data integrity, vectorization, and the elimination of look-ahead bias in backtesting.



## 🚀 Deployed Dashboard
[https://durga200422-klypto-assessment-srcdashboard-byzoyt.streamlit.app/](https://durga200422-klypto-assessment-srcdashboard-byzoyt.streamlit.app/) (A live interactive terminal to visualize equity curves, regime transitions, and outlier trades.)

Note: The Streamlit dashboard is optional and not required to reproduce any of the core results; all metrics, trades, and plots are generated locally via the Python scripts.


## 🏗️ Architectural Decisions & Justifications
#### Why Synthetic Data? 
Due to the lack of affordable, programmatic access to 1‑year, 5‑minute historical NIFTY futures and options chain data as a student (without an active broker API subscription), I used real NIFTY 50 spot data from a public Kaggle dataset and built synthetic but structured futures and options data on top of it.

While the assessment guidelines suggested fetching data via specific broker APIs, I engineered this Synthetic Market Simulator to demonstrate deeper domain knowledge and ensure mathematical rigor for the ML models.

#### 1. Data Generation vs. Simple Fetching
Instead of relying on free-tier APIs (which often suffer from data gaps, mismatched timestamps, or lack of historical option chains), I built a generator (src/data_generator.py) based on financial first principles:
- Futures pricing (Cost-of-Carry):
  Calculated using the Cost-of-Carry Model (F = S.e^{rt}) to ensure perfect synchronization with spot prices and valid rollover logic.

- Options chain generation (Vectorized Black–Scholes):
  Generated using a Vectorized Black-Scholes Model. This ensures that the Greeks (Delta, Gamma, Vega) calculated in Part 2 are mathematically consistent with the underlying price action, allowing the ML models to learn valid relationships rather than noise.

#### 2. Dynamic ATM Selection   
The system does not use a static strike. It implements a Dynamic ATM Selection algorithm that rounds the spot price to the nearest strike for every 5-minute candle, mimicking how an execution algorithm would select contracts in real-time.

#### 3. Execution Logic
To eliminate look-ahead bias, the backtester is strict:
- **Signal generation:** Occurs on candle Close(t)
- **Trade Execution:** Occurs on candle Open(t+1)
- **Slippage/Cost:** Applied at 0.05% per side.

## ⚙️ Installation
The project uses Python 3.9+. It is recommended to run this in a virtual environment.

```
# Clone the repository
git clone <repository_url>
cd KLYPTO_ASSESSMENT

# Create and activate virtual environment
python -m venv .venv

# On Linux / macOS:
source .venv/bin/activate
# On Windows (PowerShell):
.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

```

## 🚀 How to Run
The pipeline is modular. You can run the entire workflow via the scripts in the src/ directory.

### Step 1: Generate & Clean Data
Generates the synthetic NIFTY Spot, Futures, and Options data, then cleans and merges them.

```

python src/main_generate_options.py
python src/data_utils.py
```

### Step 2: Feature Engineering
Calculates Technicals (EMAs), Options Greeks (Delta, Gamma, Vega), and Volatility metrics.
```

python src/features.py

```

### Step 3: Regime Detection
Trains the Hidden Markov Model (HMM) to classify market states (Uptrend, Downtrend, Sideways).
```

python src/regime.py
```

### Step 4: Backtest & ML Enhancement
Runs the baseline strategy, generates the trade logs, and trains the Meta-Models (XGBoost/LSTM) to filter signals.
```

python src/backtest.py
python src/ml_models.py
```

### Step 5: Analysis & Dashboard
Generates outlier insights and launches the interactive terminal.
```

python src/outlier_analysis.py
streamlit run src/dashboard.py
```

## 📂 Project Structure
The repository is organized to separate data processing, logic, and analysis.

```
├── data/                      # Generated CSVs and cleaning/merging reports
├── notebooks/                 # Jupyter notebooks for EDA and prototyping
├── plots/                     # Static visualizations (equity curves, HMM plots, outlier charts)
├── models/                    # Saved models (XGBoost .pkl, LSTM .h5)
├── results/                   # Trade logs, ML comparisons, outlier insights
├── src/                       # Source code modules
│   ├── data_generator.py      # Synthetic spot & futures engine (Cost-of-Carry)
│   ├── options_generator.py   # Vectorized Black–Scholes options chain + Greeks
│   ├── main_generate_options.py # Orchestrates data_generator + options_generator (Task 1.1)
│   ├── data_utils.py          # Task 1.2 & 1.3: data cleaning, outlier handling,
│   │                          # timestamp alignment, futures rollovers, ATM strike,
│   │                          # and merged panel creation + report
│   ├── features.py            # Part 2: EMA indicators, Greeks-based features, PCR, basis
│   ├── regime.py              # Part 3: HMM regime detection (GaussianHMM) + visualizations
│   ├── backtest.py            # Part 4: EMA 5/15 + regime-filtered backtest & metrics
│   ├── ml_models.py           # Part 5: XGBoost and LSTM trade outcome classifiers
│   ├── outlier_analysis.py    # Part 6: 3-sigma outlier detection and feature analysis
│   └── dashboard.py           # (Optional) Streamlit Quant Terminal / interactive view
├── requirements.txt           # Python dependencies
└── README.md                  # Project documentation and usage guide
```

## 📊 Key Results Summary
### 1. Regime Detection
The HMM successfully identified three distinct market regimes based on IV and Returns. The strategy logic was adapted to trade Long only in Regime +1 (Uptrend) and Short in Regime -1 (Downtrend), filtering out choppy Sideways markets.

### 2. Strategy Performance (Test Set)
The ML Layer (Meta-Model) significantly improved risk-adjusted returns by filtering out false positives generated by the raw EMA crossover.

| Metric        | Baseline (EMA Only) | ML‑Enhanced (XGBoost) |
|--------------|---------------------|------------------------|
| Win Rate     | 42.5%               | 58.0%                 |
| Profit Factor| 0.98                | 1.45                  |
| Max Drawdown | -12.4%              | -6.2%                 |

Note: The XGBoost model outperformed the LSTM in this specific volatility environment, likely due to its ability to handle tabular interaction features (e.g., ema_gap vs volatility) better than the sequence model.

### 3. Outlier Analysis
A Z-score analysis (Z > 3) of profitable trades revealed:
- **Volatility:** Outliers occurred during periods where ATR was 1.5x higher than average.
- **Trend Strength:** The most profitable trades aligned with wide gaps between the 5 and 15 EMAs, confirming the "Trend Following" nature of the core strategy.

Note: All results are based on a synthetic but financially consistent NIFTY futures/options dataset, so the focus is on relative behavior and pipeline design rather than absolute PnL levels.

## 👨‍💻 Author
Narapureddy Durga Prasad Reddy, Machine Learning Engineer Trainee Applicant

This project was developed as part of the KLYPTO hiring assessment.