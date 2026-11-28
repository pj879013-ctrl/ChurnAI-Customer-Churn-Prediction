
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

# ==========================================
# 1. PATHS
# ==========================================

ROOT = Path(__file__).resolve().parent

DATA_PATH = ROOT / "data" / "processed" / "telco_clean.csv"
MODEL_PATH = ROOT / "models" / "best_churn_model.joblib"
CONFIG_PATH = ROOT / "models" / "threshold_config.json"

REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(exist_ok=True)

# ==========================================
# 2. LOAD DATA AND MODEL
# ==========================================

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["Churn"])
y = df["Churn"]

model = joblib.load(MODEL_PATH)

with open(CONFIG_PATH, "r") as file:
    config = json.load(file)

selected_threshold = config["selected_threshold"]

# ==========================================
# 3. RECREATE ORIGINAL SPLIT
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
# 4. GET TEST PROBABILITIES
# ==========================================

probabilities = model.predict_proba(X_test)[:, 1]

# ==========================================
# 5. COMPARE TWO THRESHOLDS
# ==========================================

results = []

for threshold in [0.50, selected_threshold]:

    predictions = (
        probabilities >= threshold
    ).astype(int)

    results.append({
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC AUC": roc_auc_score(y_test, probabilities),
        "PR AUC": average_precision_score(y_test, probabilities)
    })

comparison = pd.DataFrame(results)

print("\n========== FINAL TEST COMPARISON ==========")
print(comparison.round(4).to_string(index=False))

# ==========================================
# 6. FINAL SELECTED THRESHOLD
# ==========================================

final_predictions = (
    probabilities >= selected_threshold
).astype(int)

final_metrics = {
    "model": "Gradient Boosting",
    "threshold": float(selected_threshold),
    "accuracy": float(
        accuracy_score(y_test, final_predictions)
    ),
    "precision": float(
        precision_score(y_test, final_predictions, zero_division=0)
    ),
    "recall": float(
        recall_score(y_test, final_predictions, zero_division=0)
    ),
    "f1_score": float(
        f1_score(y_test, final_predictions, zero_division=0)
    ),
    "roc_auc": float(
        roc_auc_score(y_test, probabilities)
    ),
    "pr_auc": float(
        average_precision_score(y_test, probabilities)
    )
}

print("\n========== FINAL TEST METRICS ==========")

for name, value in final_metrics.items():
    if isinstance(value, float):
        print(f"{name}: {value:.4f}")
    else:
        print(f"{name}: {value}")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        final_predictions,
        target_names=["Retained", "Churned"],
        zero_division=0
    )
)

# ==========================================
# 7. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(y_test, final_predictions)

fig, ax = plt.subplots(figsize=(7, 5))

image = ax.imshow(cm, cmap="Blues")

ax.set_title(
    f"Test Confusion Matrix - Threshold {selected_threshold:.2f}"
)

ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])

ax.set_xticklabels(["Retained", "Churned"])
ax.set_yticklabels(["Retained", "Churned"])

for i in range(2):
    for j in range(2):
        ax.text(
            j, i, str(cm[i, j]),
            ha="center",
            va="center",
            fontsize=13
        )

fig.colorbar(image, ax=ax)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "final_confusion_matrix.png",
    dpi=300
)

plt.close()

# ==========================================
# 8. SAVE FINAL RESULTS
# ==========================================

with open(
    REPORT_DIR / "final_test_metrics.json",
    "w"
) as file:
    json.dump(final_metrics, file, indent=4)

comparison.to_csv(
    REPORT_DIR / "test_threshold_comparison.csv",
    index=False
)

print("\nSaved final evaluation files:")
print("reports/final_test_metrics.json")
print("reports/test_threshold_comparison.csv")
print("reports/final_confusion_matrix.png")

print("\nFINAL TEST EVALUATION COMPLETED!")
