import pandas as pd
import numpy as np
import os

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.models import load_model
from sklearn.metrics import mean_squared_error, mean_absolute_error


# -----------------------------
# 1. LOAD DATA
# -----------------------------
def load_data():
    train_df = pd.read_csv("data/processed/train.csv")
    test_df = pd.read_csv("data/processed/test.csv")
    return train_df, test_df


# -----------------------------
# 2. CREATE SEQUENCES
# -----------------------------
def create_sequences(data, target_col, seq_length):
    X, y = [], []
    values = data[target_col].values

    for i in range(len(values) - seq_length):
        X.append(values[i:i + seq_length])
        y.append(values[i + seq_length])

    return np.array(X), np.array(y)


# -----------------------------
# 3. BUILD LSTM MODEL
# -----------------------------
def build_lstm_model(seq_length):
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(seq_length, 1)),
        Dropout(0.2),
        LSTM(32),
        Dense(1)
    ])

    model.compile(
        optimizer="adam",
        loss="mse"
    )

    return model


# -----------------------------
# 4. MAIN PIPELINE
# -----------------------------
def main():
    os.makedirs("models", exist_ok=True)

    SEQ_LENGTH = 24  # 24 hours

    train_df, test_df = load_data()

    X_train, y_train = create_sequences(train_df, "energy_kwh", SEQ_LENGTH)
    X_test, y_test = create_sequences(test_df, "energy_kwh", SEQ_LENGTH)

    # Reshape for LSTM: (samples, timesteps, features)
    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

    model = build_lstm_model(SEQ_LENGTH)

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    history = model.fit(
        X_train, y_train,
        validation_split=0.1,
        epochs=30,
        batch_size=32,
        callbacks=[early_stop],
        verbose=1
    )

    # Evaluation
    predictions = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    mae = mean_absolute_error(y_test, predictions)

    print("\nLSTM Forecasting Results")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE : {mae:.4f}")

    model.save("models/lstm_energy_forecast.h5")
    print("\n✅ LSTM model saved to models/lstm_energy_forecast.h5")


# -----------------------------
# 5. RUN
# -----------------------------
if __name__ == "__main__":
    main()
