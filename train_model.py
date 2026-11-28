
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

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

# ==================================================
# 1. PROJECT PATHS
# ==================================================

ROOT_DIR = Path(__file__).resolve().parent

DATA_PATH = ROOT_DIR / "data" / "processed" / "telco_clean.csv"
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42

# ==================================================
# 2. LOAD DATA
# ==================================================

print("\n========== CUSTOMER CHURN MODEL TRAINING ==========")

df = pd.read_csv(DATA_PATH)

print("\nDataset shape:", df.shape)

# Separate features and target
X = df.drop(columns=["Churn"])
y = df["Churn"]

if y.nunique() != 2:
    raise ValueError("Expected a binary churn target.")

if X.isna().all().any():
    raise ValueError("A feature column contains only missing values.")

# ==================================================
# 3. IDENTIFY FEATURE TYPES
# ==================================================

numeric_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    exclude=["number"]
).columns.tolist()

print("\nNumeric features:", numeric_features)
print("\nCategorical features:", categorical_features)

# ==================================================
# 4. SPLIT DATA
# ==================================================

# First: 70% training, 30% temporary
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=y
)

# Second: split temporary into 15% validation and 15% test
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=y_temp
)

print("\n========== DATA SPLIT ==========")

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

# ==================================================
# 5. PREPROCESSING PIPELINE
# ==================================================

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_transformer, numeric_features),
        ("categorical", categorical_transformer, categorical_features)
    ],
    remainder="drop"
)

# ==================================================
# 6. DEFINE MODELS
# ==================================================

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=400,
        max_depth=None,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=2,
        random_state=RANDOM_STATE
    )
}

# ==================================================
# 7. TRAIN AND COMPARE MODELS
# ==================================================

comparison_results = []
trained_models = {}

for model_name, classifier in models.items():

    print(f"\nTraining {model_name}...")

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ]
    )

    pipeline.fit(X_train, y_train)

    val_probabilities = pipeline.predict_proba(X_val)[:, 1]
    val_predictions = (val_probabilities >= 0.50).astype(int)

    metrics = {
        "Model": model_name,
        "Accuracy": accuracy_score(y_val, val_predictions),
        "Precision": precision_score(
            y_val, val_predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_val, val_predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_val, val_predictions, zero_division=0
        ),
        "ROC AUC": roc_auc_score(y_val, val_probabilities),
        "PR AUC": average_precision_score(
            y_val, val_probabilities
        )
    }

    comparison_results.append(metrics)
    trained_models[model_name] = pipeline

    print("Validation ROC-AUC:", round(metrics["ROC AUC"], 4))

# ==================================================
# 8. SELECT BEST MODEL USING VALIDATION DATA
# ==================================================

comparison_df = pd.DataFrame(comparison_results)

comparison_df = comparison_df.sort_values(
    by="ROC AUC",
    ascending=False
)

comparison_path = REPORT_DIR / "model_comparison.csv"

comparison_df.to_csv(comparison_path, index=False)

best_model_name = comparison_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

print("\n========== MODEL COMPARISON ==========")
print(comparison_df.to_string(index=False))

print("\nSelected model:", best_model_name)

# ==================================================
# 9. FINAL TEST EVALUATION
# ==================================================

test_probabilities = best_model.predict_proba(X_test)[:, 1]

# Default decision threshold
test_predictions = (
    test_probabilities >= 0.50
).astype(int)

test_metrics = {
    "selected_model": best_model_name,
    "decision_threshold": 0.50,
    "accuracy": float(accuracy_score(y_test, test_predictions)),
    "precision": float(
        precision_score(y_test, test_predictions, zero_division=0)
    ),
    "recall": float(
        recall_score(y_test, test_predictions, zero_division=0)
    ),
    "f1_score": float(
        f1_score(y_test, test_predictions, zero_division=0)
    ),
    "roc_auc": float(
        roc_auc_score(y_test, test_probabilities)
    ),
    "pr_auc": float(
        average_precision_score(y_test, test_probabilities)
    )
}

print("\n========== FINAL TEST RESULTS ==========")

for metric, value in test_metrics.items():
    if isinstance(value, float):
        print(f"{metric}: {value:.4f}")
    else:
        print(f"{metric}: {value}")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        test_predictions,
        target_names=["Retained", "Churned"],
        zero_division=0
    )
)

# ==================================================
# 10. CONFUSION MATRIX
# ==================================================

cm = confusion_matrix(y_test, test_predictions)

fig, ax = plt.subplots(figsize=(7, 5))

image = ax.imshow(cm, cmap="Blues")

ax.set_title("Customer Churn - Confusion Matrix")
ax.set_xlabel("Predicted Label")
ax.set_ylabel("Actual Label")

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
    REPORT_DIR / "confusion_matrix.png",
    dpi=300
)

plt.close()

# ==================================================
# 11. SAVE MODEL AND METRICS
# ==================================================

model_path = MODEL_DIR / "best_churn_model.joblib"

joblib.dump(best_model, model_path)

metrics_path = REPORT_DIR / "test_metrics.json"

with open(metrics_path, "w") as file:
    json.dump(test_metrics, file, indent=4)

# ==================================================
# 12. FINAL SUMMARY
# ==================================================

print("\n========== MODEL SAVED ==========")

print("Model:", model_path)
print("Comparison:", comparison_path)
print("Metrics:", metrics_path)
print("Confusion matrix:", REPORT_DIR / "confusion_matrix.png")

print("\nMODEL TRAINING COMPLETED SUCCESSFULLY!")
