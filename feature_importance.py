
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance

# ==========================================
# 1. PATHS
# ==========================================

ROOT = Path(__file__).resolve().parent

DATA_PATH = ROOT / "data" / "processed" / "telco_clean.csv"
MODEL_PATH = ROOT / "models" / "best_churn_model.joblib"

REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. LOAD DATA AND MODEL
# ==========================================

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["Churn"])
y = df["Churn"]

model = joblib.load(MODEL_PATH)

# ==========================================
# 3. RECREATE VALIDATION SPLIT
# ==========================================

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

# ==========================================
# 4. PERMUTATION IMPORTANCE
# ==========================================

print("\nCalculating feature importance...")

result = permutation_importance(
    model,
    X_val,
    y_val,
    scoring="roc_auc",
    n_repeats=10,
    random_state=42,
    n_jobs=-1
)

importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": result.importances_mean,
    "Std": result.importances_std
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

# ==========================================
# 5. DISPLAY RESULTS
# ==========================================

print("\n========== FEATURE IMPORTANCE ==========")

print(
    importance_df.round(5).to_string(index=False)
)

# ==========================================
# 6. SAVE RESULTS
# ==========================================

importance_df.to_csv(
    REPORT_DIR / "feature_importance.csv",
    index=False
)

# ==========================================
# 7. VISUALIZATION
# ==========================================

top_features = importance_df.head(12).sort_values(
    by="Importance"
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"],
    xerr=top_features["Std"],
    capsize=3
)

plt.title("Top Customer Churn Predictors")
plt.xlabel("Decrease in Validation ROC-AUC")
plt.ylabel("Customer Features")

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "feature_importance.png",
    dpi=300
)

plt.close()

print("\nSaved:")
print("reports/feature_importance.csv")
print("reports/figures/feature_importance.png")

print("\nFEATURE IMPORTANCE COMPLETED!")
