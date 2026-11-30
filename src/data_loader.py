
import requests
import pandas as pd
from pathlib import Path

# Project data folder
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

# World Bank indicators
INDICATORS = {
    "GDP": "NY.GDP.MKTP.CD",
    "Inflation": "FP.CPI.TOTL.ZG",
    "Unemployment": "SL.UEM.TOTL.ZS"
}

COUNTRIES = {
    "UKR": "Ukraine",
    "RUS": "Russia",
    "DEU": "Germany",
    "POL": "Poland",
    "USA": "United States",
    "IND": "India"
}

def fetch_indicator(indicator_name, indicator_code):
    country_codes = ";".join(COUNTRIES.keys())

    url = (
        f"https://api.worldbank.org/v2/country/"
        f"{country_codes}/indicator/{indicator_code}"
        f"?date=2020:2025&format=json&per_page=2000"
    )

    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()

        result = response.json()

        if not isinstance(result, list) or len(result) < 2:
            print(f"No data returned for {indicator_name}")
            return pd.DataFrame()

        df = pd.json_normalize(result[1])

        if df.empty:
            return pd.DataFrame()

        output = pd.DataFrame({
            "country_code": df["countryiso3code"],
            "country": df["country.value"],
            "year": pd.to_numeric(df["date"]),
            "indicator": indicator_name,
            "value": pd.to_numeric(df["value"], errors="coerce")
        })

        return output

    except (requests.RequestException, ValueError, KeyError) as error:
        print(f"Error downloading {indicator_name}: {error}")
        return pd.DataFrame()


def download_all_data():
    all_data = []

    for name, code in INDICATORS.items():
        print(f"Downloading {name} data...")

        df = fetch_indicator(name, code)

        if not df.empty:
            all_data.append(df)

    if not all_data:
        raise RuntimeError("No World Bank data downloaded. Check connection.")

    final_df = pd.concat(all_data, ignore_index=True)

    final_df = final_df.sort_values(
        ["country", "year", "indicator"]
    )

    output_path = DATA_DIR / "world_bank_economic_data.csv"
    final_df.to_csv(output_path, index=False)

    print("\nDownload completed!")
    print(f"Saved to: {output_path}")
    print(f"Dataset shape: {final_df.shape}")

    return final_df


if __name__ == "__main__":
    data = download_all_data()
    print(data.head(10))
