
import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/raw/Telco-Customer-Churn.csv")

if not DATA_PATH.exists():
    raise FileNotFoundError("Telco dataset not found. Download it first.")

df = pd.read_csv(DATA_PATH)

print("\n========== TELCO DATASET INSPECTION ==========")

print("\nDataset shape:", df.shape)

print("\nFirst 5 records:")
print(df.head().to_string())

print("\nColumn names:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())

print("\nDuplicate customer IDs:", df["customerID"].duplicated().sum())

print("\nChurn distribution:")
print(df["Churn"].value_counts(dropna=False))

print("\nChurn percentages:")
print(
    df["Churn"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\nTotalCharges conversion check:")
total_charges = pd.to_numeric(df["TotalCharges"], errors="coerce")
print("Values that cannot be converted:", total_charges.isna().sum())

print("\nNumeric summary:")
print(df.describe().to_string())

print("\n========== INSPECTION COMPLETE ==========")
