"""
Generate a confusion matrix for the calibrated churn model.

Run from the project root:
    python generate_confusion_matrix.py

This script uses the same stratified 70% / 15% / 15% split
(random_state=42) used during model development. It does not
retrain the model or use the test set to fit anything.
"""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent

DATA_PATH = ROOT / "data" / "processed" / "telco_clean.csv"
MODEL_PATH = ROOT / "models" / "calibrated_churn_model.joblib"
THRESHOLD_PATH = ROOT / "models" / "calibrated_threshold_config.json"
OUTPUT_DIR = ROOT / "reports" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading processed data, calibrated model and threshold...")

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Calibrated model not found: {MODEL_PATH}")
if not THRESHOLD_PATH.exists():
    raise FileNotFoundError(f"Threshold configuration not found: {THRESHOLD_PATH}")

df = pd.read_csv(DATA_PATH)

if "Churn" not in df.columns:
    raise ValueError("The processed dataset must contain the 'Churn' target column.")

X = df.drop(columns=["Churn"])
y = df["Churn"].astype(int)

with open(THRESHOLD_PATH, "r", encoding="utf-8") as file:
    threshold_config = json.load(file)

threshold = float(threshold_config["selected_threshold"])
model = joblib.load(MODEL_PATH)

# Recreate the exact split used in model development.
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y,
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp,
)

print(f"Test records: {len(X_test)}")
print(f"Decision threshold: {threshold:.4f}")
print("Generating predictions with the calibrated model...")

probabilities = model.predict_proba(X_test)[:, 1]
predictions = (probabilities >= threshold).astype(int)

cm = confusion_matrix(y_test, predictions, labels=[0, 1])
tn, fp, fn, tp = cm.ravel()

print("\n========== CALIBRATED MODEL CONFUSION MATRIX ==========")
print("Rows = actual class; columns = predicted class")
print(pd.DataFrame(
    cm,
    index=["Actual Retained", "Actual Churned"],
    columns=["Predicted Retained", "Predicted Churned"],
))
print(f"\nTN: {tn} | FP: {fp} | FN: {fn} | TP: {tp}")

print("\nClassification report:")
print(classification_report(
    y_test,
    predictions,
    labels=[0, 1],
    target_names=["Retained", "Churned"],
    zero_division=0,
))

# Draw a readable, high-resolution confusion matrix.
fig, ax = plt.subplots(figsize=(8, 6))
image = ax.imshow(cm, interpolation="nearest", cmap="Blues")
fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

ax.set(
    title=f"Calibrated Churn Model — Confusion Matrix\nDecision threshold: {threshold:.0%}",
    xlabel="Predicted label",
    ylabel="Actual label",
    xticks=[0, 1],
    yticks=[0, 1],
    xticklabels=["Retained", "Churned"],
    yticklabels=["Retained", "Churned"],
)

# Keep annotation text legible on both light and dark cells.
midpoint = cm.max() / 2 if cm.size else 0
for row in range(cm.shape[0]):
    for col in range(cm.shape[1]):
        value = cm[row, col]
        ax.text(
            col,
            row,
            f"{value:,}",
            ha="center",
            va="center",
            fontsize=16,
            fontweight="bold",
            color="white" if value > midpoint else "#17233c",
        )

fig.tight_layout()

output_path = OUTPUT_DIR / "calibrated_confusion_matrix.png"
fig.savefig(output_path, dpi=220, bbox_inches="tight")
plt.close(fig)

print(f"\nSaved calibrated confusion matrix:\n{output_path}")
print("\nCompleted. The model was loaded only; it was not retrained.")
