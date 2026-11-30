
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "world_bank_economic_data.csv"

df = pd.read_csv(DATA_PATH)

print("\n========== DATASET OVERVIEW ==========")
print("Dataset Shape:", df.shape)

print("\nFirst 10 Rows:")
print(df.head(10))

print("\n========== DATA TYPES ==========")
print(df.dtypes)

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== COUNTRY-WISE SUMMARY ==========")
print(
    df.groupby("country")["value"]
    .agg(["count", "mean", "min", "max"])
)

print("\n========== INDICATOR SUMMARY ==========")
print(
    df.groupby("indicator")["value"]
    .agg(["count", "mean", "min", "max"])
)

print("\n========== YEAR-WISE DATA ==========")
print(
    df.groupby(["year", "indicator"])["value"]
    .mean()
    .round(2)
)

print("\nAnalysis completed!")
