import math
import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential # type: ignore
from tensorflow.keras.layers import Dense, LSTM, Dropout # type: ignore

# --- Configuration ---
# Easy place to change the variables without digging through the code
TICKER = 'AAPL'
START_DATE = '2016-01-01'
END_DATE = '2023-10-01'
LOOKBACK_DAYS = 60 # Number of past days we use to predict the next day

def main():
    print(f"--- Starting Stock Predictor for {TICKER} ---")
    
    # 1. Pull historical data
    print("Fetching data from Yahoo Finance...")
    data = yf.download(TICKER, start=START_DATE, end=END_DATE)
    
    if data.empty:
        print("Error: Failed to get data. Double-check the ticker symbol or dates.")
        return

    # Select 'Close' column and drop any missing (NaN) values
    df = data[['Close']].dropna() 
    dataset = df.values
    # Standard 80/20 train-test split
    train_len = math.ceil(len(dataset) * 0.8)

    # Scale the data between 0 and 1 so the neural network doesn't struggle with large numbers
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(dataset)

    # 2. Prep training data
    train_data = scaled_data[0:train_len, :]
    x_train, y_train = [], []

    for i in range(LOOKBACK_DAYS, len(train_data)):
        x_train.append(train_data[i-LOOKBACK_DAYS:i, 0])
        y_train.append(train_data[i, 0])

    x_train, y_train = np.array(x_train), np.array(y_train)
    
    # Reshaping because LSTMs expect a 3D input format: (samples, time steps, features)
    x_train = np.reshape(x_train, (x_train.shape[0], x_train.shape[1], 1))

    # 3. Build the network
    print("Constructing the LSTM model...")
    model = Sequential()
    model.add(LSTM(50, return_sequences=True, input_shape=(x_train.shape[1], 1)))
    model.add(Dropout(0.2)) # Dropouts help prevent the model from overfitting
    model.add(LSTM(50, return_sequences=False))
    model.add(Dropout(0.2))
    model.add(Dense(25))
    model.add(Dense(1))

    model.compile(optimizer='adam', loss='mean_squared_error')
    
    # 4. Train it
    print("Training model... grab a coffee, this might take a minute.")
    model.fit(x_train, y_train, batch_size=32, epochs=10, verbose=1)

    # 5. Prep testing data
    test_data = scaled_data[train_len - LOOKBACK_DAYS:, :]
    x_test = []
    y_test = dataset[train_len:, :] # The actual real-world prices

    for i in range(LOOKBACK_DAYS, len(test_data)):
        x_test.append(test_data[i-LOOKBACK_DAYS:i, 0])

    x_test = np.array(x_test)
    x_test = np.reshape(x_test, (x_test.shape[0], x_test.shape[1], 1))

    # Get the predictions and un-scale them back to actual dollar amounts
    preds = model.predict(x_test)
    preds = scaler.inverse_transform(preds)

    # 6. Quick sanity check on accuracy (RMSE)
    rmse = np.sqrt(np.mean(((preds - y_test) ** 2)))
    print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")

    # 7. Plotting the results
    # Using .copy() to avoid Pandas SettingWithCopy warnings
    train = df[:train_len].copy()
    valid = df[train_len:].copy()
    valid['Predictions'] = preds

    plt.figure(figsize=(14, 7))
    plt.title(f'{TICKER} - Actual vs Predicted Prices')
    plt.xlabel('Date')
    plt.ylabel('Closing Price USD ($)')
    plt.plot(train['Close'], label='Training Data')
    plt.plot(valid['Close'], label='Actual Price')
    plt.plot(valid['Predictions'], label='Predicted Price')
    plt.legend(loc='lower right')
    
    print("Displaying chart. Close the window to exit the script.")
    plt.show()

# Standard Python entry point
if __name__ == '__main__':
    main()