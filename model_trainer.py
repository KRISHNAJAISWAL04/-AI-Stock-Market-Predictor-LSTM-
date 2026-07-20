import os
os.environ['TF_USE_LEGACY_KERAS'] = '1'

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout

def prepare_data(df, look_back=60):
    """Prepares time-series data for LSTM."""
    # We use the 'Close' price for prediction
    data = df.filter(['Close']).values
    
    # Scale data between 0 and 1
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)
    
    # Split training and testing (80/20)
    training_data_len = int(np.ceil(len(data) * 0.8))
    train_data = scaled_data[0:int(training_data_len), :]
    
    x_train, y_train = [], []
    for i in range(look_back, len(train_data)):
        x_train.append(train_data[i-look_back:i, 0])
        y_train.append(train_data[i, 0])
        
    x_train, y_train = np.array(x_train), np.array(y_train)
    # Reshape for LSTM [samples, time steps, features]
    x_train = np.reshape(x_train, (x_train.shape[0], x_train.shape[1], 1))
    
    # Testing data
    test_data = scaled_data[training_data_len - look_back:, :]
    x_test = []
    y_test = data[training_data_len:, :]
    
    for i in range(look_back, len(test_data)):
        x_test.append(test_data[i-look_back:i, 0])
        
    x_test = np.array(x_test)
    if len(x_test) > 0:
        x_test = np.reshape(x_test, (x_test.shape[0], x_test.shape[1], 1))
        
    return x_train, y_train, x_test, y_test, scaler, data, training_data_len

def build_model(look_back=60):
    """Builds the LSTM model architecture."""
    model = Sequential()
    model.add(LSTM(50, return_sequences=True, input_shape=(look_back, 1)))
    model.add(LSTM(50, return_sequences=False))
    model.add(Dense(25))
    model.add(Dense(1))
    
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

def predict_future(model, last_sequence, scaler, days=1):
    """Predicts future prices for N days."""
    future_predictions = []
    current_seq = last_sequence.copy()
    
    for _ in range(days):
        # Predict next step
        pred = model.predict(current_seq)
        future_predictions.append(pred[0,0])
        
        # Update sequence
        current_seq = np.append(current_seq[:, 1:, :], [pred], axis=1)
        
    # Inverse transform to get actual prices
    future_prices = scaler.inverse_transform(np.array(future_predictions).reshape(-1, 1))
    return future_prices
