
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib
import os

# -----------------------------
# 1. LOAD DATA
# -----------------------------
def load_data(path):
    df = pd.read_csv(path, parse_dates=['datetime'])
    df = df.sort_values('datetime')
    return df


# -----------------------------
# 2. HANDLE MISSING VALUES
# -----------------------------
def handle_missing(df):
    # Set datetime as index for time interpolation
    df = df.set_index('datetime')

    # Interpolate energy usage using time index
    df['energy_kwh'] = df['energy_kwh'].interpolate(method='time')

    # Fill temperature with mean
    df['temperature'] = df['temperature'].fillna(df['temperature'].mean())

    # Restore datetime as column
    df = df.reset_index()

    return df


# -----------------------------
# 3. TIME-BASED FEATURES
# -----------------------------
def create_time_features(df):
    df['hour'] = df['datetime'].dt.hour
    df['day'] = df['datetime'].dt.day
    df['month'] = df['datetime'].dt.month
    df['dayofweek'] = df['datetime'].dt.dayofweek
    df['is_weekend'] = df['dayofweek'].isin([5, 6]).astype(int)
    return df


# -----------------------------
# 4. LAG FEATURES (CRITICAL)
# -----------------------------
def create_lag_features(df):
    df['lag_1'] = df['energy_kwh'].shift(1)
    df['lag_24'] = df['energy_kwh'].shift(24)
    df['lag_168'] = df['energy_kwh'].shift(168)  # 1 week

    df.dropna(inplace=True)
    return df


# -----------------------------
# 5. FEATURE SCALING
# -----------------------------
def scale_features(df, feature_cols):
    scaler = StandardScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])
    return df, scaler


# -----------------------------
# 6. TRAIN-TEST SPLIT (TIME AWARE)
# -----------------------------
def train_test_split_time(df, test_size=0.2):
    split_index = int(len(df) * (1 - test_size))
    train_df = df.iloc[:split_index]
    test_df = df.iloc[split_index:]
    return train_df, test_df


# -----------------------------
# 7. FULL PIPELINE
# -----------------------------
def preprocess_pipeline(input_path):
    df = load_data(input_path)
    df = handle_missing(df)
    df = create_time_features(df)
    df = create_lag_features(df)

    feature_cols = [
        'temperature',
        'hour',
        'day',
        'month',
        'dayofweek',
        'is_weekend',
        'lag_1',
        'lag_24',
        'lag_168'
    ]

    df, scaler = scale_features(df, feature_cols)

    return df, feature_cols, scaler


# -----------------------------
# 8. MAIN EXECUTION
# -----------------------------
if __name__ == "__main__":
    INPUT_PATH = "data/processed/energy_consumption.csv"
    OUTPUT_PATH = "data/processed/energy_preprocessed.csv"
    SCALER_PATH = "models/scaler.pkl"

    os.makedirs("models", exist_ok=True)

    df, feature_cols, scaler = preprocess_pipeline(INPUT_PATH)

    train_df, test_df = train_test_split_time(df)

    # Save outputs
    df.to_csv(OUTPUT_PATH, index=False)
    train_df.to_csv("data/processed/train.csv", index=False)
    test_df.to_csv("data/processed/test.csv", index=False)
    joblib.dump(scaler, SCALER_PATH)

    print("✅ Preprocessing completed successfully")
    print(f"Train shape: {train_df.shape}")
    print(f"Test shape: {test_df.shape}")
