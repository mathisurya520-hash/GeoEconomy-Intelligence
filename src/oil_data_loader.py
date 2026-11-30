
import requests
import pandas as pd
from pathlib import Path

# Project folder location
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

# Brent Crude Oil price dataset from FRED
URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DCOILBRENTEU"


def download_oil_data():

    print("Downloading Brent Crude Oil data...")

    try:
        response = requests.get(URL, timeout=60)
        response.raise_for_status()

        from io import StringIO
        df = pd.read_csv(StringIO(response.text))

        # Rename columns
        df.columns = ["date", "oil_price"]

        # Clean data
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["oil_price"] = pd.to_numeric(
            df["oil_price"], errors="coerce"
        )

        df = df.dropna()

        # Filter 2020–2025
        df = df[
            (df["date"].dt.year >= 2020) &
            (df["date"].dt.year <= 2025)
        ]

        df = df.sort_values("date")

        # Save dataset
        output_path = DATA_DIR / "brent_oil_prices.csv"
        df.to_csv(output_path, index=False)

        print("\nDownload successful!")
        print("Dataset shape:", df.shape)
        print("Saved location:", output_path)
        print("\nFirst 5 records:")
        print(df.head())

    except Exception as error:
        print("Download failed:", error)


if __name__ == "__main__":
    download_oil_data()
