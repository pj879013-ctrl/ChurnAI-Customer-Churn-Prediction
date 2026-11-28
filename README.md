# ChurnAI – Customer Churn & Retention Risk Prediction

An AI/ML-powered customer churn classification application built using Python, Scikit-learn and Streamlit.
## 🚀 Live Demo

🌐 **[Open ChurnAI – Live Application](https://churnai-customer-churn-prediction-pfk8za3ky78t22fvzktapp7.streamlit.app/)**

Try the interactive dashboard, individual customer predictions, batch predictions and model insights.

## Project Overview

ChurnAI is a machine learning project that analyses historical telecommunications customer data and estimates whether a customer record is likely to be classified as churned or retained.

The project includes data preprocessing, exploratory data analysis, model training, probability calibration, threshold selection, model evaluation, feature importance and an interactive web application.

**Important:** This project uses a historical customer churn dataset. It demonstrates historical churn classification and does not establish verified future subscription renewal predictions.

## Features

- Customer churn analytics dashboard
- Individual customer churn risk prediction
- Batch prediction using CSV uploads
- Downloadable prediction results
- Customer churn visualizations
- Model performance evaluation
- Confusion matrix
- Probability calibration curve
- Permutation feature importance
- Interactive Streamlit interface

## Dataset

- Dataset: IBM Telco Customer Churn
- Total records: 7,043
- Model input features: 19
- Target variable: `Churn`
- Target classes: Yes and No

## Machine Learning Workflow

1. Data cleaning and preprocessing
2. Exploratory Data Analysis (EDA)
3. Stratified training, validation and test split
4. Comparison of machine learning models
5. Gradient Boosting model selection
6. Sigmoid probability calibration
7. Validation-based decision threshold selection
8. Test-set evaluation
9. Permutation feature importance
10. Streamlit application development

## Model Performance

The calibrated Gradient Boosting model was evaluated on a held-out test dataset.

| Metric | Result |
|---|---:|
| Accuracy | 66.32% |
| Precision | 43.50% |
| Recall | 89.32% |
| F1 Score | 58.51% |
| ROC-AUC | 83.98% |
| PR-AUC | 66.65% |
| Brier Score | 0.1374 |
| Decision Threshold | 13% |

### Confusion Matrix

| Actual / Predicted | Retained | Churned |
|---|---:|---:|
| Retained | 450 | 326 |
| Churned | 30 | 251 |

The selected threshold prioritizes recall, meaning the model identifies a high proportion of churned customers but also flags some retained customers incorrectly.

These results are from the held-out test split and are not guarantees of performance on new customer data.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Plotly
- Streamlit

## Project Structure

```text
Subscription_Renewal_Prediction/
│
├── app.py
├── train_model.py
├── tune_threshold.py
├── calibrate_model.py
├── evaluate_threshold.py
├── feature_importance.py
├── generate_confusion_matrix.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── calibrated_churn_model.joblib
│   └── calibrated_threshold_config.json
│
├── notebooks/
├── reports/
│   ├── figures/
│   └── feature_importance.csv
│
├── src/
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Subscription_Renewal_Prediction
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit application

```bash
streamlit run app.py
```

## Application Pages

1. Dashboard – Historical customer churn analytics.
2. Predict Customer – Individual customer churn classification.
3. Batch Prediction – Upload CSV files and generate predictions.
4. Model Insights – Explore model performance and feature importance.
5. About Project – Project overview and methodology.

## Limitations

- The dataset represents historical telecommunications customer records.
- Predictions are estimates, not guaranteed outcomes.
- The selected threshold prioritizes recall and can produce false positives.
- Performance on new datasets may differ from the reported test results.
- This project is an educational machine learning demonstration, not a validated production decision system.

## Author

Developed as an AI/ML portfolio project.

**Project:** ChurnAI – Customer Churn & Retention Risk Prediction
