
import pandas as pd
from pathlib import Path

# Dataset location
DATA_PATH = Path("data/raw/saas_subscriptions.csv")

# Check whether file exists
if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

# Load dataset
df = pd.read_csv(DATA_PATH)

print("\n========== DATASET OVERVIEW ==========")

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nUnique values in categorical columns:")
for col in df.select_dtypes(include="object").columns:
    print(f"\n{col}:")
    print(df[col].nunique())

print("\nDate range:")
for col in ["signed_up_on", "churned_at"]:
    if col in df.columns:
        dates = pd.to_datetime(df[col], errors="coerce")
        print(f"{col}: {dates.min()} to {dates.max()}")

print("\n========== INSPECTION COMPLETE ==========")
