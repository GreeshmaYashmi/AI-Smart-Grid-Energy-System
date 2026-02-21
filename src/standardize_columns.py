import pandas as pd

def standardize():
    df = pd.read_csv(
        "data/processed/energy_hourly.csv",
        parse_dates=['datetime']
    )

    df = df[['datetime', 'energy_kwh', 'temperature']]

    df.to_csv("data/processed/energy_consumption.csv", index=False)
    print("Final dataset ready")

if __name__ == "__main__":
    standardize()
