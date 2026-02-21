import pandas as pd
import numpy as np
import joblib
import os

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error


# -----------------------------
# 1. LOAD DATA
# -----------------------------
def load_data():
    train_df = pd.read_csv("data/processed/train.csv")
    test_df = pd.read_csv("data/processed/test.csv")
    return train_df, test_df


# -----------------------------
# 2. SPLIT FEATURES & TARGET
# -----------------------------
def split_xy(df):
    X = df.drop(columns=["energy_kwh", "datetime"])
    y = df["energy_kwh"]
    return X, y


# -----------------------------
# 3. TRAIN & EVALUATE MODEL
# -----------------------------
def train_and_evaluate(model, X_train, y_train, X_test, y_test):
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    mae = mean_absolute_error(y_test, predictions)

    return rmse, mae, model


# -----------------------------
# 4. MAIN PIPELINE
# -----------------------------
def main():
    os.makedirs("models", exist_ok=True)

    train_df, test_df = load_data()

    X_train, y_train = split_xy(train_df)
    X_test, y_test = split_xy(test_df)

    models = {
        "LinearRegression": LinearRegression(),
        "RidgeRegression": Ridge(alpha=1.0),
        "LassoRegression": Lasso(alpha=0.001)
    }

    results = {}

    for name, model in models.items():
        rmse, mae, trained_model = train_and_evaluate(
            model, X_train, y_train, X_test, y_test
        )

        results[name] = {
            "RMSE": rmse,
            "MAE": mae
        }

        joblib.dump(trained_model, f"models/{name}.pkl")

        print(f"\n{name}")
        print(f"RMSE: {rmse:.4f}")
        print(f"MAE : {mae:.4f}")

    print("\n✅ ML Forecasting Completed")
    print("Saved models in /models directory")


# -----------------------------
# 5. RUN
# -----------------------------
if __name__ == "__main__":
    main()
