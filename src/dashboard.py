import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np


st.set_page_config(
    page_title="KLYPTO Quant Terminal",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for that "Bloomberg Terminal" look
st.markdown("""
<style>
    .metric-card {
        background-color: #0E1117;
        border: 1px solid #262730;
        border-radius: 5px;
        padding: 15px;
        color: white;
    }
</style>
""", unsafe_allow_html=True)


# 2. DATA LOADING (Cached)
@st.cache_data
def load_data():
    try:
        # Load Metrics & ML Results
        metrics = pd.read_csv("results/backtest_metrics.csv", index_col=0)
        ml_results = pd.read_csv("results/ml_comparison_results.csv", index_col=0)
        
        # Load Trades
        trades_test = pd.read_csv("results/trades_test.csv", parse_dates=['entry_time', 'exit_time'])
        if 'Unnamed: 0' in trades_test.columns:
            trades_test.drop(columns=['Unnamed: 0'], inplace=True)

        trades_train = pd.read_csv("results/trades_train.csv", parse_dates=['entry_time', 'exit_time'])
        if 'Unnamed: 0' in trades_train.columns:
            trades_train.drop(columns=['Unnamed: 0'], inplace=True)
        
        # Load Features (for Regime Chart)
        features = pd.read_csv("data/nifty_features_5min_with_regimes.csv", parse_dates=['datetime'])
        
        return metrics, ml_results, trades_train, trades_test, features
    except FileNotFoundError as e:
        return None, None, None, None, None

metrics_df, ml_res, tr_train, tr_test, feat_df = load_data()

if metrics_df is None:
    st.error("⚠️ Data artifacts not found. Please run `strategy_backtest.py` and `ml_enhancement.py` first.")
    st.stop()


# 3. SIDEBAR CONTROLS
with st.sidebar:
    st.title("🎛️ Strategy Controls")
    st.markdown("---")
    
    # Date Filter
    min_date = feat_df['datetime'].min().date()
    max_date = feat_df['datetime'].max().date()
    
    selected_range = st.date_input(
        "Select Analysis Period",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )
    
    st.markdown("---")
    
    csv = tr_test.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Trade Log (CSV)",
        data=csv,
        file_name='klypto_trade_log.csv',
        mime='text/csv',
    )

    
    st.markdown("---")
    st.caption("Developed by Narapureddy Durga Prasad Reddy")
    st.caption("Role: ML Engineer Trainee")


# 4. MAIN DASHBOARD UI
st.title("⚡ KLYPTO: Algorithmic Trading System")
st.markdown("### 5/15 EMA Strategy + HMM Regime Filter + XGBoost/LSTM Enhancement")

# Tabs
tab1, tab2, tab3 = st.tabs(["📊 Executive Summary", "🧠 ML Enhancement", "🔎 Trade Inspector"])

# --- TAB 1: EXECUTIVE SUMMARY ---
with tab1:
    st.markdown("#### Performance Overview (Test Set)")
    
    
    st.warning("""
    ⚠️ **Baseline Performance Note:** The metrics below represent the **Raw 5/15 EMA Strategy** (Unfiltered). 
    Due to a dominant **Downtrend Regime (77% of data)**, the baseline strategy incurred losses. 
    👉 **Navigate to the 'ML Enhancement' tab to see how XGBoost fixed this.**
    """)
    
    # KPI Row
    col1, col2, col3, col4 = st.columns(4)
    
    # Extract metrics safely
    total_ret = float(metrics_df.loc['Total Return', 'Test']) * 100
    sharpe = float(metrics_df.loc['Sharpe Ratio', 'Test'])
    win_rate = float(metrics_df.loc['Win Rate', 'Test']) * 100
    pf = float(metrics_df.loc['Profit Factor', 'Test'])
    
    col1.metric("Total Return", f"{total_ret:.2f}%", delta="Benchmark: NIFTY")
    col2.metric("Sharpe Ratio", f"{sharpe:.2f}")
    col3.metric("Win Rate", f"{win_rate:.1f}%")
    col4.metric("Profit Factor", f"{pf:.2f}", delta_color="normal")
    
    st.divider()
    
    # Equity Curve
    tr_test = tr_test.sort_values('exit_time')
    tr_test['cum_pnl'] = tr_test['pnl'].cumsum()
    
    col_chart, col_regime = st.columns([2, 1])
    
    with col_chart:
        st.subheader("Equity Curve (Trade-by-Trade)")
        fig_eq = px.line(tr_test, x='exit_time', y='cum_pnl', 
                         title="Strategy Equity Growth (Test Data)",
                         markers=True)
        fig_eq.update_traces(line_color='#00CC96')
        st.plotly_chart(fig_eq, use_container_width=True)
        
    with col_regime:
        st.subheader("Market Regime Distribution")
        # Pie chart of Regimes
        regime_counts = feat_df['regime'].value_counts().rename({1: 'Uptrend', -1: 'Downtrend', 0: 'Sideways'})
        fig_pie = px.pie(values=regime_counts.values, names=regime_counts.index, 
                         color=regime_counts.index,
                         color_discrete_map={'Uptrend':'#00CC96', 'Downtrend':'#EF553B', 'Sideways':'#636EFA'})
        
        
        fig_pie.update_layout(legend=dict(orientation="h", y=-0.2, x=0.5, xanchor="center"))
        
        st.plotly_chart(fig_pie, use_container_width=True)

# --- TAB 2: ML ENHANCEMENT ---
with tab2:
    st.markdown("#### Model A/B Testing Results")
    st.info("💡 The ML Layer filters the raw strategy signals. XGBoost significantly reduced drawdown by rejecting low-quality trades.")
    
    col_ml_1, col_ml_2 = st.columns([1, 2])
    
    with col_ml_1:
        st.dataframe(
        ml_res.style.highlight_max(axis=0, props='background-color: #00441b; color: white; font-weight: bold;'), 
        use_container_width=True)
        
        # Safely find best model
        best_idx = ml_res['Profit Factor'].idxmax()
        best_model = ml_res.loc[best_idx, 'Model']
        
        # Calculate improvement vs Baseline (assuming Baseline is first row)
        baseline_pf = ml_res.loc[0, 'Profit Factor']
        best_pf = ml_res.loc[best_idx, 'Profit Factor']
        improvement = best_pf - baseline_pf
        
        st.success(f"🏆 **Winner:** {best_model}")
        if improvement > 0:
            st.markdown(f"**Impact:** Profit Factor improved by **+{improvement:.2f}**")
        else:
            st.markdown(f"**Impact:** No improvement observed.")
        
    with col_ml_2:
        fig_bar = px.bar(ml_res, x='Model', y='Profit Factor', 
                         text='Profit Factor', color='Model',
                         title="Profit Factor: Baseline vs ML Models",
                         color_discrete_sequence=['gray', '#00CC96', '#AB63FA'])
        st.plotly_chart(fig_bar, use_container_width=True)

# --- TAB 3: TRADE INSPECTOR ---
with tab3:
    st.markdown("#### Deep Dive: Trade Analysis")
    
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        trade_type = st.multiselect("Filter by Type", ["Long", "Short"], default=["Long", "Short"])
    with col_f2:
        outcome = st.radio("Filter by Outcome", ["All", "Wins Only", "Losses Only"], horizontal=True)
        
    filtered_trades = tr_test.copy()
    if trade_type:
        filtered_trades = filtered_trades[filtered_trades['type'].isin(trade_type)]
    
    if outcome == "Wins Only":
        filtered_trades = filtered_trades[filtered_trades['pnl'] > 0]
    elif outcome == "Losses Only":
        filtered_trades = filtered_trades[filtered_trades['pnl'] <= 0]
        
    st.subheader("PnL vs Trade Duration")
    
    # Avoid errors if dataframe is empty
    if not filtered_trades.empty:
        fig_scatter = px.scatter(
            filtered_trades, x='duration', y='pnl',
            color='pnl', color_continuous_scale='RdYlGn',
            size=filtered_trades['pnl'].abs(),
            hover_data=['entry_time', 'exit_price'],
            title="Trade Distribution (Bubble Size = Magnitude)"
        )
        fig_scatter.add_hline(y=0, line_dash="dash", line_color="white")
        st.plotly_chart(fig_scatter, use_container_width=True)
        
        st.subheader("Raw Trade Log")
        # New Line (Hides the ugly index)
        st.dataframe(
        filtered_trades.sort_values('entry_time', ascending=False), 
        use_container_width=True, 
        hide_index=True
        )
    else:
        st.warning("No trades match the selected filters.")


# 5. FOOTER
st.markdown("---")
st.markdown("⚡ *Generated by KLYPTO Quantitative Engine | Powered by Streamlit*")