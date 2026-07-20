import yfinance as yf
import pandas as pd
from datetime import date, timedelta

def fetch_data(symbol, years=10):
    """Fetches historical stock data from yfinance."""
    end_date = date.today()
    start_date = end_date - timedelta(days=years * 365)
    
    # Try fetching data
    try:
        df = yf.download(symbol, start=start_date, end=end_date)
        if df.empty:
            return None
        
        # Format the dataframe
        df.reset_index(inplace=True)
        # Handle MultiIndex columns if yfinance returns them
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
            
        return df
    except Exception as e:
        print(f"Error fetching data: {e}")
        return None

def add_technical_indicators(df):
    """Calculates simple moving averages."""
    if df is None or df.empty:
        return df
        
    df['SMA_100'] = df['Close'].rolling(window=100).mean()
    df['SMA_200'] = df['Close'].rolling(window=200).mean()
    return df
