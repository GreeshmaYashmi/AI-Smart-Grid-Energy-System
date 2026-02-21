from flask import Flask, render_template, jsonify, request
import pandas as pd
import joblib
import shap
import numpy as np

app = Flask(__name__)

DATA_PATH = "data/processed/energy_with_anomalies.csv"

df_full = pd.read_csv(DATA_PATH)
df_live = df_full.tail(1000).reset_index(drop=True)

# ----------------------------
# Dashboard
# ----------------------------
@app.route("/")
def dashboard():
    return render_template("index.html")


# ----------------------------
# Streaming endpoint
# ----------------------------
current_index = 0

@app.route("/stream")
def stream():
    global current_index

    threshold = float(request.args.get("threshold", 0.98))

    # Load fresh data every call (safe + accurate)
    df_live = pd.read_csv(DATA_PATH).tail(1000).reset_index(drop=True)

    if current_index >= len(df_live):
        current_index = 0

    row = df_live.iloc[current_index]
    current_index += 1

    row_dict = row.to_dict()

    score = row_dict.get("anomaly_score", 0)

    threshold_value = np.quantile(df_live["anomaly_score"], threshold)

    dynamic_flag = 1 if score >= threshold_value else 0

    row_dict["dynamic_anomaly_flag"] = dynamic_flag
    row_dict["threshold_value"] = threshold_value

    return jsonify(row_dict)


@app.route("/initial_data")
def initial_data():
    df = pd.read_csv(DATA_PATH).tail(50)
    return jsonify(df.to_dict(orient="records"))

# ----------------------------
# SHAP Endpoint
# ----------------------------
@app.route("/shap_data")
def shap_data():
    global shap_cache

    if shap_cache is not None:
        return jsonify(shap_cache)

    model = joblib.load("models/RidgeRegression.pkl")
    df = pd.read_csv("data/processed/test.csv")

    X = df.drop(columns=["energy_kwh","datetime"]).sample(300)

    explainer = shap.Explainer(model, X)
    shap_values = explainer(X)

    importance = np.abs(shap_values.values).mean(axis=0)
    importance_percent = 100 * importance / importance.sum()

    shap_cache = {
        "features": X.columns.tolist(),
        "importance": importance_percent.tolist()
    }

    return jsonify(shap_cache)

@app.route("/optimization_data")
def optimization_data():

    df = pd.read_csv(DATA_PATH)

    current_energy = df["energy_kwh"].iloc[-1]
    peak_load = df["energy_kwh"].max()

    # Rolling average (last 24 points)
    rolling_avg = df["energy_kwh"].tail(24).mean()

    utilization = (current_energy / peak_load) * 100

    # Dynamic logic
    if utilization > 85:
        status = "Critical"
        suggested_reduction = utilization - 75
    elif utilization > 60:
        status = "Warning"
        suggested_reduction = utilization - 60
    else:
        status = "Stable"
        suggested_reduction = 0

    estimated_savings = suggested_reduction * 0.08  # improved cost factor

    return jsonify({
        "current_energy": round(current_energy,3),
        "peak_load": round(peak_load,3),
        "rolling_avg": round(rolling_avg,3),
        "utilization": round(utilization,2),
        "suggested_reduction": round(suggested_reduction,2),
        "estimated_savings": round(estimated_savings,2),
        "status": status
    })


if __name__ == "__main__":
    app.run(debug=True)
