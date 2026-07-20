import os
os.environ['TF_USE_LEGACY_KERAS'] = '1'

import streamlit as st
import numpy as np
import plotly.graph_objects as go
from datetime import timedelta

# Local modules
from data_loader import fetch_data, add_technical_indicators
from model_trainer import prepare_data, build_model, predict_future

# --- PAGE CONFIG ---
st.set_page_config(page_title="AI Stock Predictor", page_icon="📈", layout="wide")

st.title("📈 AI Stock Market Predictor (LSTM)")
st.write("Predict future stock prices in real-time using Deep Learning.")

# --- SIDEBAR SETTINGS ---
st.sidebar.header("Configuration")
ticker = st.sidebar.text_input("Enter Stock Ticker", "RELIANCE.NS").upper()
years = st.sidebar.slider("Years of Historical Data", 1, 10, 5)
future_days = st.sidebar.slider("Days to Predict", 1, 30, 5)
train_button = st.sidebar.button("Fetch Data & Train Model")

# --- MAIN APP LOGIC ---
if train_button:
    if not ticker:
        st.error("Please enter a valid stock ticker.")
        st.stop()
        
    with st.spinner(f"Fetching data for {ticker}..."):
        df = fetch_data(ticker, years)
        
    if df is None or df.empty:
        st.error(f"Could not fetch data for {ticker}. Please check the symbol.")
        st.stop()
        
    df = add_technical_indicators(df)
    
    st.success(f"Successfully loaded {len(df)} days of data for {ticker}.")
    
    # Show basic stats
    col1, col2, col3 = st.columns(3)
    col1.metric("Latest Close", f"${df['Close'].iloc[-1]:.2f}")
    col2.metric("52-Week High", f"${df['High'].tail(252).max():.2f}")
    col3.metric("52-Week Low", f"${df['Low'].tail(252).min():.2f}")

    # --- PLOT HISTORICAL DATA ---
    st.subheader(f"{ticker} Historical Data & Moving Averages")
    
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=df['Date'],
                open=df['Open'], high=df['High'],
                low=df['Low'], close=df['Close'], name="Market Data"))
    
    fig.add_trace(go.Scatter(x=df['Date'], y=df['SMA_100'], line=dict(color='orange', width=1.5), name='100-Day SMA'))
    fig.add_trace(go.Scatter(x=df['Date'], y=df['SMA_200'], line=dict(color='blue', width=1.5), name='200-Day SMA'))
    
    fig.update_layout(xaxis_rangeslider_visible=False, height=500, template='plotly_dark')
    st.plotly_chart(fig, use_container_width=True)

    # --- ML TRAINING ---
    st.subheader(f"🤖 Training LSTM Neural Network")
    
    with st.spinner("Preprocessing time-series data..."):
        look_back = 60
        x_train, y_train, x_test, y_test, scaler, raw_data, split_idx = prepare_data(df, look_back)
    
    with st.spinner("Training LSTM Model (This may take a minute)..."):
        model = build_model(look_back)
        # Train for a few epochs for demonstration
        model.fit(x_train, y_train, batch_size=32, epochs=5, verbose=0)
        
    # Generate predictions for the test set
    predictions = model.predict(x_test)
    predictions = scaler.inverse_transform(predictions)
    
    # Calculate RMSE
    rmse = np.sqrt(np.mean(((predictions - y_test) ** 2)))
    st.write(f"**Model Root Mean Squared Error (RMSE):** {rmse:.2f}")

    # Plot Predictions vs Actual
    train_df = df[:split_idx]
    valid_df = df[split_idx:]
    # Ensure lengths match (test data generation truncates the first 'look_back' samples)
    valid_df = valid_df.copy()
    valid_df['Predictions'] = np.nan
    # The valid_df length might be slightly longer than predictions because of look_back
    # So we align them from the end
    valid_df.iloc[-len(predictions):, valid_df.columns.get_loc('Predictions')] = predictions.flatten()
    
    st.subheader("Model Validation (Test Data)")
    fig_val = go.Figure()
    fig_val.add_trace(go.Scatter(x=train_df['Date'], y=train_df['Close'], name="Train Data"))
    fig_val.add_trace(go.Scatter(x=valid_df['Date'], y=valid_df['Close'], name="Actual Price (Test)"))
    fig_val.add_trace(go.Scatter(x=valid_df['Date'], y=valid_df['Predictions'], name="Predicted Price"))
    fig_val.update_layout(height=500, template='plotly_dark')
    st.plotly_chart(fig_val, use_container_width=True)

    # --- FUTURE PREDICTIONS ---
    st.subheader(f"🔮 Future Predictions ({future_days} Days)")
    with st.spinner(f"Predicting next {future_days} days..."):
        # Get the last 60 days of scaled data
        last_60_days = raw_data[-look_back:]
        last_60_days_scaled = scaler.transform(last_60_days)
        
        # Reshape to [1, look_back, 1]
        X_test_future = np.reshape(last_60_days_scaled, (1, look_back, 1))
        
        future_prices = predict_future(model, X_test_future, scaler, future_days)
        
    # Create dates for future predictions
    last_date = df['Date'].iloc[-1]
    future_dates = [last_date + timedelta(days=i) for i in range(1, future_days + 1)]
    
    # Filter out weekends (naive approach)
    actual_future_dates = []
    days_added = 0
    curr_date = last_date
    while days_added < future_days:
        curr_date += timedelta(days=1)
        if curr_date.weekday() < 5: # Monday = 0, Friday = 4
            actual_future_dates.append(curr_date)
            days_added += 1
            
    fig_future = go.Figure()
    fig_future.add_trace(go.Scatter(x=df['Date'].tail(90), y=df['Close'].tail(90), name="Recent History", line=dict(color='white')))
    fig_future.add_trace(go.Scatter(x=actual_future_dates, y=future_prices.flatten(), name="Future Predictions", line=dict(color='red', width=3, dash='dash')))
    fig_future.update_layout(height=400, template='plotly_dark')
    st.plotly_chart(fig_future, use_container_width=True)
    
    st.success("Analysis Complete!")
