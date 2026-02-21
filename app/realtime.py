import pandas as pd
import time

DATA_PATH = "data/processed/energy_with_anomalies.csv"

def stream_data(delay=2):
    df = pd.read_csv(DATA_PATH)

    for _, row in df.iterrows():
        yield row.to_dict()
        time.sleep(delay)