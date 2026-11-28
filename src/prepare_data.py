
import pandas as pd
from pathlib import Path

# -----------------------------------------
# 1. PROJECT PATHS
# -----------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

RAW_PATH = ROOT_DIR / "data" / "raw" / "Telco-Customer-Churn.csv"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
OUTPUT_PATH = PROCESSED_DIR / "telco_clean.csv"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------------------
# 2. LOAD DATA
# -----------------------------------------

print("\nLoading dataset...")

df = pd.read_csv(RAW_PATH)

print("Original shape:", df.shape)

# -----------------------------------------
# 3. REMOVE DUPLICATES
# -----------------------------------------

df = df.drop_duplicates()

df = df.drop_duplicates(subset="customerID")

# -----------------------------------------
# 4. CONVERT NUMERIC COLUMNS
# -----------------------------------------

numeric_columns = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# -----------------------------------------
# 5. HANDLE TARGET VARIABLE
# -----------------------------------------

df["Churn"] = df["Churn"].str.strip().map({
    "No": 0,
    "Yes": 1
})

if df["Churn"].isna().any():
    raise ValueError("Unexpected or missing churn labels found.")

df["Churn"] = df["Churn"].astype(int)

# -----------------------------------------
# 6. REMOVE IDENTIFIER
# -----------------------------------------

df = df.drop(columns=["customerID"])

# -----------------------------------------
# 7. DATA VALIDATION
# -----------------------------------------

print("\n========== CLEANING REPORT ==========")

print("Final shape:", df.shape)

print("\nMissing values:")
print(df.isnull().sum())

print("\nTarget distribution:")
print(df["Churn"].value_counts())

print("\nTarget percentage:")
print(
    df["Churn"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\nNumeric summary:")
print(df[numeric_columns].describe())

# -----------------------------------------
# 8. SAVE CLEANED DATA
# -----------------------------------------

df.to_csv(OUTPUT_PATH, index=False)

print("\nCleaned dataset saved successfully!")
print("Location:", OUTPUT_PATH)

print("\n========== CLEANING COMPLETE ==========")
