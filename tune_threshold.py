
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)

# ==========================================
# 1. PATHS
# ==========================================

ROOT = Path(__file__).resolve().parent

DATA_PATH = ROOT / "data" / "processed" / "telco_clean.csv"
MODEL_PATH = ROOT / "models" / "best_churn_model.joblib"
OUTPUT_PATH = ROOT / "reports" / "threshold_comparison.csv"
CONFIG_PATH = ROOT / "models" / "threshold_config.json"

RANDOM_STATE = 42

# ==========================================
# 2. LOAD DATA AND MODEL
# ==========================================

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["Churn"])
y = df["Churn"]

model = joblib.load(MODEL_PATH)

# ==========================================
# 3. RECREATE ORIGINAL DATA SPLIT
# ==========================================

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=y_temp
)

# ==========================================
# 4. VALIDATION PROBABILITIES
# ==========================================

probabilities = model.predict_proba(X_val)[:, 1]

# ==========================================
# 5. COMPARE THRESHOLDS
# ==========================================

results = []

thresholds = np.arange(0.20, 0.81, 0.02)

for threshold in thresholds:

    predictions = (
        probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_val,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        predictions,
        zero_division=0
    )

    # F2 gives more importance to recall
    if (4 * precision + recall) > 0:
        f2 = (
            5 * precision * recall
        ) / (4 * precision + recall)
    else:
        f2 = 0.0

    results.append({
        "Threshold": round(float(threshold), 2),
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "F2 Score": f2
    })

results_df = pd.DataFrame(results)

# ==========================================
# 6. SELECT THRESHOLD
# ==========================================

best_row = results_df.loc[
    results_df["F2 Score"].idxmax()
]

best_threshold = float(best_row["Threshold"])

print("\n========== THRESHOLD COMPARISON ==========")

print(
    results_df.round(4).to_string(index=False)
)

print("\n========== SELECTED THRESHOLD ==========")

print("Threshold:", best_threshold)
print("Precision:", round(best_row["Precision"], 4))
print("Recall:", round(best_row["Recall"], 4))
print("F1 Score:", round(best_row["F1 Score"], 4))
print("F2 Score:", round(best_row["F2 Score"], 4))

# ==========================================
# 7. SAVE RESULTS
# ==========================================

results_df.to_csv(OUTPUT_PATH, index=False)

config = {
    "selected_threshold": best_threshold,
    "selection_metric": "F2 Score",
    "selection_dataset": "Validation"
}

with open(CONFIG_PATH, "w") as file:
    json.dump(config, file, indent=4)

print("\nThreshold comparison saved:", OUTPUT_PATH)
print("Threshold configuration saved:", CONFIG_PATH)

print("\nTHRESHOLD OPTIMISATION COMPLETED!")
