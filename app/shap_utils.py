import shap
import pandas as pd
import joblib

def generate_shap_plot():
    model = joblib.load("models/RidgeRegression.pkl")
    df = pd.read_csv("data/processed/test.csv")

    X = df.drop(columns=["energy_kwh", "datetime"]).sample(200)

    explainer = shap.Explainer(model, X)
    shap_values = explainer(X)

    shap.plots.bar(shap_values, show=False)