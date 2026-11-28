
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parent

DATA_PATH = ROOT / "data" / "processed" / "telco_clean.csv"
MODEL_PATH = ROOT / "models" / "best_churn_model.joblib"

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

print("Loading dataset and existing model...")

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["Churn"])
y = df["Churn"]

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

base_model = joblib.load(MODEL_PATH)

print("Training calibrated model...")

calibrated_model = CalibratedClassifierCV(
    estimator=base_model,
    method="sigmoid",
    cv=5
)

calibrated_model.fit(X_train, y_train)

print("Calibration completed.")

# Select threshold using validation data only
val_probabilities = calibrated_model.predict_proba(X_val)[:, 1]

threshold_results = []

for threshold in np.arange(0.10, 0.91, 0.01):
    predictions = (val_probabilities >= threshold).astype(int)

    threshold_results.append({
        "threshold": round(float(threshold), 2),
        "precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_val, predictions, zero_division=0
        ),
        "f2": fbeta_score(
            y_val, predictions, beta=2, zero_division=0
        )
    })

threshold_df = pd.DataFrame(threshold_results)

best_row = threshold_df.loc[threshold_df["f2"].idxmax()]
best_threshold = float(best_row["threshold"])

threshold_df.to_csv(
    REPORT_DIR / "calibrated_threshold_comparison.csv",
    index=False
)

threshold_config = {
    "selected_threshold": best_threshold,
    "selection_metric": "F2 Score",
    "selection_dataset": "Validation",
    "calibration_method": "Sigmoid"
}

with open(
    MODEL_DIR / "calibrated_threshold_config.json",
    "w"
) as file:
    json.dump(threshold_config, file, indent=4)

print("\n========== SELECTED VALIDATION THRESHOLD ==========")
print(f"Threshold: {best_threshold:.2f}")
print(f"Precision: {best_row['precision']:.4f}")
print(f"Recall: {best_row['recall']:.4f}")
print(f"F1 Score: {best_row['f1']:.4f}")
print(f"F2 Score: {best_row['f2']:.4f}")

# Evaluate once on the held-out test set
test_probabilities = calibrated_model.predict_proba(X_test)[:, 1]
test_predictions = (test_probabilities >= best_threshold).astype(int)

metrics = {
    "model": "Calibrated Gradient Boosting",
    "calibration_method": "Sigmoid",
    "threshold": best_threshold,
    "accuracy": accuracy_score(y_test, test_predictions),
    "precision": precision_score(
        y_test, test_predictions, zero_division=0
    ),
    "recall": recall_score(
        y_test, test_predictions, zero_division=0
    ),
    "f1_score": f1_score(
        y_test, test_predictions, zero_division=0
    ),
    "roc_auc": roc_auc_score(y_test, test_probabilities),
    "pr_auc": average_precision_score(y_test, test_probabilities),
    "brier_score": brier_score_loss(y_test, test_probabilities)
}

print("\n========== CALIBRATED TEST METRICS ==========")

for key, value in metrics.items():
    if isinstance(value, float):
        print(f"{key}: {value:.4f}")
    else:
        print(f"{key}: {value}")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        test_predictions,
        target_names=["Retained", "Churned"],
        zero_division=0
    )
)

with open(
    REPORT_DIR / "calibrated_test_metrics.json",
    "w"
) as file:
    json.dump(metrics, file, indent=4)

# Save calibrated model
joblib.dump(
    calibrated_model,
    MODEL_DIR / "calibrated_churn_model.joblib"
)

# Calibration curve: diagnostic only, not used for fitting
fraction_positive, mean_predicted = calibration_curve(
    y_test,
    test_probabilities,
    n_bins=10,
    strategy="uniform"
)

plt.figure(figsize=(8, 6))
plt.plot(
    mean_predicted,
    fraction_positive,
    marker="o",
    label="Calibrated model"
)
plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect calibration"
)
plt.xlabel("Mean predicted probability")
plt.ylabel("Observed churn frequency")
plt.title("Customer Churn Probability Calibration")
plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "calibration_curve.png",
    dpi=300
)
plt.close()

print("\nSaved calibrated model and evaluation reports.")
print("CALIBRATION PROCESS COMPLETED!")
