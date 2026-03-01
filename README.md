# 📈 Portfolio Optimization App

<!-- Short description of the project -->
A Streamlit web application that performs stock portfolio optimization using Modern Portfolio Theory (Mean-Variance Optimization).  

The app allows users to select stocks, define a historical date range, adjust risk preferences, and compute an optimal portfolio allocation using convex optimization.  

Built with Python, Streamlit, yfinance, and CVXPY.

---

## 🚀 Live Demo

[Try it here!](https://share.streamlit.io/maddisonbn/portfolio-optimizer/main/stocks_optimizer_streamlit.py)

---

## 📊 Features

- Multi-stock portfolio selection
- Custom historical date range (future dates disabled)
- Adjustable risk aversion parameter
- Automatic handling of invalid inputs
- Computes:
  - Daily returns
  - Mean returns
  - Covariance matrix
  - Optimal portfolio weights
  - Expected portfolio return
  - Portfolio volatility (standard deviation)
- Clean, resized portfolio allocation pie chart
- Fully responsive Streamlit interface

---

## 🧠 Methodology

This application implements **Mean-Variance Optimization**:

**Objective Function:**  

\[
\text{Maximize: Expected Return − γ × Portfolio Variance}
\]

Where:  

- γ (gamma) = risk aversion parameter  
- Portfolio variance is computed using the covariance matrix  
- Portfolio weights sum to 1  

Optimization is solved using **CVXPY** with a convex quadratic programming formulation.

---

## 🛠 Tech Stack

- Python 3.9+
- Streamlit
- Pandas
- NumPy
- yfinance
- CVXPY
- Matplotlib

---

## 📦 Installation

Clone the repository:

```bash
git clone https://github.com/maddisonbn/portfolio-optimizer.git
cd portfolio-optimizer


⚡ Quick Start
Install dependencies:
pip install -r requirements.txt
Run the app:
streamlit run stocks_optimizer_streamlit.py
