import yfinance as yf
import pandas as pd
import numpy as np
import ta
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import confusion_matrix, classification_report
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
import matplotlib.pyplot as plt
import seaborn as sns

# --- 1-4. Data Pipeline (Loads from CSV if available) ---
try:
    final_df = pd.read_csv('aapl_data_final.csv', index_col='Date', parse_dates=True)
    print("--- Reading final data from CSV ---")
except FileNotFoundError:
    # (The full data prep pipeline is here for completeness, but won't run if CSV exists)
    print("--- CSV not found, running full data prep pipeline ---")
    ticker_symbol = "AAPL"
    start_date = "2015-01-01"
    end_date = "2024-12-31"
    df = yf.download(ticker_symbol, start=start_date, end=end_date)
    df.columns = df.columns.droplevel(1)
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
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
    features_to_scale = ['Open', 'High', 'Low', 'Close', 'Volume', 'SMA_20', 'SMA_50', 'RSI_14', 'MACD', 'MACD_Signal', 'BB_High', 'BB_Low']
    X_df = df[features_to_scale]
    y_df = df['Target']
    scaler = MinMaxScaler(feature_range=(0, 1))
    X_scaled = scaler.fit_transform(X_df)
    X_scaled_df = pd.DataFrame(X_scaled, columns=features_to_scale, index=X_df.index)
    final_df = pd.concat([X_scaled_df, y_df], axis=1)
    final_df.to_csv('aapl_data_final.csv')

# --- 5 & 6. Data Structuring and Train-Test Split ---
TIME_STEPS = 60
X_scaled = final_df.drop('Target', axis=1).values
y = final_df['Target'].values
X_lstm, y_lstm = [], []
for i in range(len(X_scaled) - TIME_STEPS):
    X_lstm.append(X_scaled[i:(i + TIME_STEPS), :])
    y_lstm.append(y[i + TIME_STEPS])
X_lstm, y_lstm = np.array(X_lstm), np.array(y_lstm)
split_ratio = 0.8
split_index = int(len(X_lstm) * split_ratio)
X_train, X_test = X_lstm[:split_index], X_lstm[split_index:]
y_train, y_test = y_lstm[:split_index], y_lstm[split_index:]


# --- 10. Model Evaluation ---
print("\n--- Starting Model Evaluation ---")
# Load the saved model
model = load_model('deeptrend_model.keras')

# Make predictions on the test data
y_pred_proba = model.predict(X_test)
y_pred = (y_pred_proba > 0.5).astype(int) # Convert probabilities to binary classes (0 or 1)

# Generate and print the classification report
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred, target_names=['Down (0)', 'Up (1)']))

# Generate and plot the confusion matrix
print("\n--- Confusion Matrix ---")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# Plotting the confusion matrix
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Down (0)', 'Up (1)'], yticklabels=['Down (0)', 'Up (1)'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()