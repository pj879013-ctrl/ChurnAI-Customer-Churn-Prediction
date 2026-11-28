
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# -----------------------------------------
# PROJECT PATHS
# -----------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT_DIR / "data" / "processed" / "telco_clean.csv"
FIGURE_DIR = ROOT_DIR / "reports" / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------------------
# LOAD DATA
# -----------------------------------------

df = pd.read_csv(DATA_PATH)

sns.set_theme(style="whitegrid")

print("\n========== EXPLORATORY DATA ANALYSIS ==========")

# -----------------------------------------
# 1. CHURN DISTRIBUTION
# -----------------------------------------

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Churn",
    hue="Churn",
    palette=["#2EAD75", "#E76F51"],
    legend=False
)

plt.title("Customer Churn Distribution")
plt.xlabel("Churn (0 = No, 1 = Yes)")
plt.ylabel("Number of Customers")
plt.tight_layout()

plt.savefig(FIGURE_DIR / "churn_distribution.png", dpi=300)
plt.close()

# -----------------------------------------
# 2. CHURN BY CONTRACT
# -----------------------------------------

contract_data = (
    df.groupby("Contract", observed=True)["Churn"]
    .mean()
    .mul(100)
    .sort_values(ascending=False)
)

plt.figure(figsize=(9, 5))

sns.barplot(
    x=contract_data.index,
    y=contract_data.values,
    hue=contract_data.index,
    palette="viridis",
    legend=False
)

plt.title("Churn Rate by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Churn Rate (%)")
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(FIGURE_DIR / "churn_by_contract.png", dpi=300)
plt.close()

# -----------------------------------------
# 3. CHURN BY PAYMENT METHOD
# -----------------------------------------

payment_data = (
    df.groupby("PaymentMethod", observed=True)["Churn"]
    .mean()
    .mul(100)
    .sort_values(ascending=False)
)

plt.figure(figsize=(10, 5))

sns.barplot(
    x=payment_data.index,
    y=payment_data.values,
    hue=payment_data.index,
    palette="magma",
    legend=False
)

plt.title("Churn Rate by Payment Method")
plt.xlabel("Payment Method")
plt.ylabel("Churn Rate (%)")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()

plt.savefig(FIGURE_DIR / "churn_by_payment.png", dpi=300)
plt.close()

# -----------------------------------------
# 4. TENURE DISTRIBUTION
# -----------------------------------------

plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="tenure",
    hue="Churn",
    bins=30,
    kde=True,
    multiple="stack"
)

plt.title("Customer Tenure Distribution")
plt.xlabel("Tenure (Months)")
plt.ylabel("Number of Customers")
plt.tight_layout()

plt.savefig(FIGURE_DIR / "tenure_distribution.png", dpi=300)
plt.close()

# -----------------------------------------
# 5. MONTHLY CHARGES VS CHURN
# -----------------------------------------

plt.figure(figsize=(9, 5))

sns.boxplot(
    data=df,
    x="Churn",
    y="MonthlyCharges",
    hue="Churn",
    palette=["#2EAD75", "#E76F51"],
    legend=False
)

plt.title("Monthly Charges by Churn Status")
plt.xlabel("Churn (0 = No, 1 = Yes)")
plt.ylabel("Monthly Charges")
plt.tight_layout()

plt.savefig(FIGURE_DIR / "monthly_charges_churn.png", dpi=300)
plt.close()

# -----------------------------------------
# PRINT BUSINESS INSIGHTS
# -----------------------------------------

print("\nOverall churn rate:")
print(round(df["Churn"].mean() * 100, 2), "%")

print("\nChurn rate by contract:")
print(contract_data.round(2))

print("\nChurn rate by payment method:")
print(payment_data.round(2))

print("\nAverage tenure by churn status:")
print(df.groupby("Churn")["tenure"].mean().round(2))

print("\nAverage monthly charges by churn status:")
print(df.groupby("Churn")["MonthlyCharges"].mean().round(2))

print("\nSaved charts:")
for file in sorted(FIGURE_DIR.glob("*.png")):
    print(file.name)

print("\n========== EDA COMPLETED ==========")
