import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import ta
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model
import datetime
import matplotlib.pyplot as plt

# --- App Title ---
st.set_page_config(page_title="DeepTrend Predictor", page_icon="📈")
st.title('DeepTrend: Stock Trend Predictor')
st.caption('A deep learning app to predict the next day\'s stock trend.')

# --- Sidebar for User Input ---
st.sidebar.header('User Input')
ticker_input = st.sidebar.text_input('Enter Stock Ticker', 'AAPL').upper()
predict_button = st.sidebar.button('Predict Next Day Trend')

# --- Main Prediction Logic ---
if predict_button:
    ticker_symbol = ticker_input
    st.header(f'Prediction for {ticker_symbol}')
    
    with st.spinner('Fetching latest data...'):
        end_date = datetime.date.today()
        start_date = end_date - datetime.timedelta(days=365)
        
        df = yf.download(ticker_symbol, start=start_date, end=end_date, progress=False)
        
        if df.empty and '.' not in ticker_symbol:
            st.warning(f"Could not find '{ticker_symbol}'. Trying '{ticker_symbol}.NS' for the Indian market...")
            ticker_ns = f"{ticker_symbol}.NS"
            df = yf.download(ticker_ns, start=start_date, end=end_date, progress=False)
            
            if not df.empty:
                ticker_symbol = ticker_ns
        
        if df.empty:
            st.error(f"Could not find any data for '{ticker_input}'. Please enter a valid global ticker (e.g., 'GOOGL') or a specific Indian ticker (e.g., 'RELIANCE.NS').")
            st.stop()
    
    st.success(f"Data fetched successfully for **{ticker_symbol}**!")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
            
    st.subheader('Latest Market Data')
    st.dataframe(df.tail())

    st.subheader('Historical Price Chart')
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(df.index, df['Close'], label='Close Price')
    ax.set_title(f'{ticker_symbol} Historical Closing Price')
    ax.set_xlabel('Date')
    ax.set_ylabel('Price')
    ax.legend()
    ax.grid(True)
    st.pyplot(fig)

    with st.spinner('Calculating technical indicators...'):
        df['SMA_20'] = ta.trend.sma_indicator(df['Close'], window=20)
        df['SMA_50'] = ta.trend.sma_indicator(df['Close'], window=50)
        df['RSI_14'] = ta.momentum.rsi(df['Close'], window=14)
        macd = ta.trend.MACD(df['Close'])
        df['MACD'] = macd.macd()
        df['MACD_Signal'] = macd.macd_signal()
        bollinger = ta.volatility.BollingerBands(df['Close'])
        df['BB_High'] = bollinger.bollinger_hband()
        df['BB_Low'] = bollinger.bollinger_lband()
        df.dropna(inplace=True)

    with st.spinner('Preparing data for the model...'):
        features_to_scale = ['Open', 'High', 'Low', 'Close', 'Volume', 'SMA_20', 'SMA_50', 'RSI_14', 'MACD', 'MACD_Signal', 'BB_High', 'BB_Low']
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_features = scaler.fit_transform(df[features_to_scale])
        last_60_days = scaled_features[-60:]

        if len(last_60_days) < 60:
            st.error(f"Not enough data to make a prediction for {ticker_symbol}. Need at least 60 days of valid data after calculating indicators.")
            st.stop()

        X_pred = np.reshape(last_60_days, (1, 60, len(features_to_scale)))

    with st.spinner('Making a prediction...'):
        model = load_model('deeptrend_model.keras')
        prediction_proba = model.predict(X_pred)[0][0]
        
    st.subheader('Prediction Result')
    confidence = prediction_proba if prediction_proba > 0.5 else 1 - prediction_proba
    
    if prediction_proba > 0.5:
        st.success(f'**Prediction: UP** (Confidence: {confidence:.2%})')
        # --- UPDATED TO USE YOUR LOCAL IMAGE ---
        st.image('images/UP.jpeg', caption='Bullish Outlook')
    else:
        st.warning(f'**Prediction: DOWN** (Confidence: {confidence:.2%})')
        # --- UPDATED TO USE YOUR LOCAL IMAGE ---
        st.image('images/DWN.jpeg', caption='Bearish Outlook')

else:
    st.info('Enter a stock ticker in the sidebar and click "Predict" to start.')