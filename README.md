# AI Stock Market Predictor (LSTM)

An interactive, end-to-end Machine Learning web application that predicts future stock prices using a Long Short-Term Memory (LSTM) neural network. Built with modern tools for real-time analysis and forecasting.

## 🚀 Features
- **Real-Time Data**: Fetches live stock data using `yfinance` (works for global stocks like `AAPL` and Indian stocks like `RELIANCE.NS`).
- **Interactive UI**: Built with Streamlit for a fast, responsive user experience.
- **Deep Learning**: Uses TensorFlow/Keras LSTM networks to analyze 60-day sliding windows of historical prices to predict future trends.
- **Beautiful Visualizations**: Interactive candlestick charts and moving average plots powered by Plotly.

## 🛠️ Tech Stack
- **Data Source**: `yfinance`
- **Web Framework**: `Streamlit`
- **Machine Learning**: `TensorFlow`, `Keras`, `scikit-learn`
- **Data Manipulation**: `pandas`, `numpy`
- **Data Visualization**: `plotly`

## 💻 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/KRISHNAJAISWAL04/-AI-Stock-Market-Predictor-LSTM-.git
   cd -AI-Stock-Market-Predictor-LSTM-
   ```

2. **Install dependencies:**
   Make sure you have Python 3.8+ installed.
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

## ☁️ Deployment (Render)
This repository includes a `render.yaml` Blueprint for easy 1-click deployment on [Render.com](https://render.com). 

*Note for Free Tier: Deep Learning (TensorFlow) uses a significant amount of RAM. On Render's 512MB free tier, the build or runtime may occasionally experience Out-Of-Memory (OOM) issues depending on the data size.*

## 📈 Usage
1. Open the app in your browser (default: `http://localhost:8501`).
2. Enter any valid Yahoo Finance stock ticker in the sidebar. 
   - US Stocks: `MSFT`, `TSLA`, `GOOG`
   - Indian Stocks (NSE): `RELIANCE.NS`, `TCS.NS`, `HDFCBANK.NS`
3. Adjust the historical data period and the number of future days to predict.
4. Click **Fetch Data & Train Model** and wait for the AI to train!
