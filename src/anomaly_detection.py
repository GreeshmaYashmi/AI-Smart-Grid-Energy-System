import pandas as pd
import numpy as np
import os
import joblib

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


# -----------------------------
# 1. LOAD DATA
# -----------------------------
def load_data():
    df = pd.read_csv("data/processed/energy_preprocessed.csv")
    return df


# -----------------------------
# 2. PREPARE FEATURES
# -----------------------------
def prepare_features(df):
    feature_cols = df.drop(columns=["datetime", "energy_kwh"]).columns
    X = df[feature_cols]

    # Scale features for better anomaly separation
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, feature_cols, scaler


# -----------------------------
# 3. TRAIN ISOLATION FOREST
# -----------------------------
def train_isolation_forest(X):
    model = IsolationForest(
        n_estimators=300,
        contamination=0.02,  # 2% anomalies assumption
        random_state=42
    )
    model.fit(X)
    return model


# -----------------------------
# 4. DETECT ANOMALIES
# -----------------------------
def detect_anomalies(model, X):
    scores = model.decision_function(X)
    predictions = model.predict(X)

    # Convert: -1 → anomaly (1), 1 → normal (0)
    anomaly_labels = np.where(predictions == -1, 1, 0)

    # Convert score into intuitive anomaly score (higher = more abnormal)
    anomaly_score = -scores

    return anomaly_labels, anomaly_score


# -----------------------------
# 5. MAIN PIPELINE
# -----------------------------
def main():
    os.makedirs("models", exist_ok=True)

    df = load_data()

    X_scaled, feature_cols, scaler = prepare_features(df)

    model = train_isolation_forest(X_scaled)

    labels, scores = detect_anomalies(model, X_scaled)

    df["anomaly"] = labels
    df["anomaly_score"] = scores

    # Clear anomaly threshold
    threshold = np.percentile(scores, 98)
    df["anomaly_flag"] = (scores >= threshold).astype(int)

    # Save results
    df.to_csv("data/processed/energy_with_anomalies.csv", index=False)

    joblib.dump(model, "models/isolation_forest.pkl")
    joblib.dump(scaler, "models/anomaly_scaler.pkl")

    anomaly_count = df["anomaly_flag"].sum()

    print("✅ Advanced Anomaly Detection Completed")
    print(f"Total anomalies detected (threshold-based): {anomaly_count}")
    print(f"Anomaly threshold: {threshold:.4f}")


# -----------------------------
# 6. RUN
# -----------------------------
if __name__ == "__main__":
    main()