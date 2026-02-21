import pandas as pd

def aggregate_hourly():
    df = pd.read_csv(
        "data/raw/household_power_consumption.csv",
        parse_dates=['datetime']
    )

    df.set_index('datetime', inplace=True)

    df['Global_active_power'] = pd.to_numeric(
        df['Global_active_power'], errors='coerce'
    )

    # ✅ FIX: use 'h' instead of 'H'
    hourly = df.resample('h').mean()

    hourly['energy_kwh'] = hourly['Global_active_power']
    hourly['temperature'] = hourly['Voltage']

    hourly = hourly[['energy_kwh', 'temperature']]
    hourly.dropna(inplace=True)

    hourly.to_csv("data/processed/energy_hourly.csv")
    print("Hourly aggregation completed")

if __name__ == "__main__":
    aggregate_hourly()
