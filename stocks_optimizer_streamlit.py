# stocks_optimizer_streamlit.py
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt
import datetime
from matplotlib.cm import get_cmap

# --- PAGE SETUP ---
st.set_page_config(page_title="Portfolio Optimization App", layout="wide")
st.title("📈 Portfolio Optimization App")

# --- STOCK UNIVERSE ---
available_tickers = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "TSLA",
    "META", "NVDA", "JPM", "V", "DIS",
    "NFLX", "PYPL", "INTC", "ADBE", "KO"
]

# --- USER INPUTS ---
st.subheader("Select tickers to include in your portfolio")
tickers = st.multiselect(
    "Choose from these stocks:",
    options=available_tickers,
    default=available_tickers[:5]
)
if not tickers:
    st.error("Please select at least one ticker.")
    st.stop()

today = datetime.date.today()
default_start = today.replace(year=today.year-1)
start_date = st.date_input("Start Date", value=default_start)
end_date = st.date_input("End Date", value=today, max_value=today)
if start_date >= end_date:
    st.error("Start date must be before end date.")
    st.stop()

risk_aversion = st.slider("Risk Aversion (Higher = More conservative)", 0.0, 5.0, 2.0)

allow_short = st.checkbox("Allow short-selling (negative weights)", value=False)

# --- DOWNLOAD DATA ---
raw_data = yf.download(tickers, start=start_date, end=end_date)
if raw_data.empty:
    st.error("No data found for the selected tickers and date range.")
    st.stop()

# --- CLEAN PRICE DATA ---
data = pd.DataFrame()
for t in tickers:
    if isinstance(raw_data.columns, pd.MultiIndex):
        # MultiIndex handling
        if 'Adj Close' in raw_data.columns.levels[0]:
            data[t] = raw_data['Adj Close'][t]
        elif 'Close' in raw_data.columns.levels[0]:
            data[t] = raw_data['Close'][t]
        else:
            st.warning(f"No price data for {t}, skipping.")
            tickers.remove(t)
    else:
        if 'Adj Close' in raw_data.columns:
            data[t] = raw_data['Adj Close']
        else:
            data[t] = raw_data['Close']

if data.empty:
    st.error("No valid price data available.")
    st.stop()

st.subheader("Step 1: Price Data")
st.dataframe(data.tail())

# --- DAILY RETURNS ---
returns = data.pct_change().dropna()
st.subheader("Step 2: Daily Returns")
st.dataframe(returns.tail())

# --- MEAN & COVARIANCE ---
mean_returns = returns.mean()
cov_matrix = returns.cov()
st.subheader("Step 3: Mean Daily Returns & Covariance Matrix")
st.write("Mean Daily Returns:")
st.dataframe(mean_returns)
st.write("Covariance Matrix:")
st.dataframe(cov_matrix)

# --- OPTIMAL PORTFOLIO ---
n = len(tickers)
w = cp.Variable(n)
gamma = risk_aversion

objective = cp.Maximize(mean_returns.values @ w - gamma / 2 * cp.quad_form(w, cov_matrix.values))

# --- CONSTRAINTS ---
constraints = [cp.sum(w) == 1]
if allow_short:
    # Allow short-selling: weights between -0.5 and 0.5
    constraints += [w >= -0.5, w <= 0.5]
else:
    # Long-only: weights between 0.05 and 0.5
    constraints += [w >= 0.05, w <= 0.5]

problem = cp.Problem(objective, constraints)
problem.solve(solver=cp.SCS)

opt_weights = w.value
st.subheader("Step 4: Optimal Portfolio Weights")
for t, weight in zip(tickers, opt_weights):
    st.write(f"{t}: {weight:.4f}")

# --- PORTFOLIO METRICS ---
exp_return = mean_returns.values @ opt_weights
port_std = np.sqrt(opt_weights.T @ cov_matrix.values @ opt_weights)
st.subheader("Step 5: Portfolio Metrics")
st.write(f"Expected Daily Return: {exp_return*100:.4f}%")
st.write(f"Portfolio Daily Risk (Std Dev): {port_std*100:.4f}%")

# --- PIE CHART ---
fig, ax = plt.subplots(figsize=(5, 5))
# Use consistent color map
colors = get_cmap('tab20').colors
pos_weights = [w for w in opt_weights if w > 0]
pos_tickers = [t for t, w in zip(tickers, opt_weights) if w > 0]

ax.pie(
    pos_weights,
    labels=pos_tickers,
    autopct=lambda p: f'{p:.1f}%' if p > 0 else '',
    startangle=90,
    textprops={'fontsize': 10},
    colors=colors[:len(pos_tickers)]
)
ax.set_title("Portfolio Allocation", fontsize=12)
st.pyplot(fig)