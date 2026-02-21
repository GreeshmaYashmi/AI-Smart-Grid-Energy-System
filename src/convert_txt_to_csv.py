import pandas as pd

def convert_txt_to_csv():
    file_path = "data/raw/household_power_consumption.txt"

    df = pd.read_csv(
        file_path,
        sep=';',
        na_values='?',
        low_memory=False
    )

    # Combine Date and Time
    df['datetime'] = pd.to_datetime(
        df['Date'] + ' ' + df['Time'],
        format='%d/%m/%Y %H:%M:%S'
    )

    df.drop(['Date', 'Time'], axis=1, inplace=True)

    df.to_csv("data/raw/household_power_consumption.csv", index=False)
    print("TXT converted to CSV successfully")

if __name__ == "__main__":
    convert_txt_to_csv()
