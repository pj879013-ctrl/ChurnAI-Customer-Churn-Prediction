import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ============================================================
# 1. PATHS AND PAGE CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "models" / "calibrated_churn_model.joblib"
THRESHOLD_PATH = ROOT / "models" / "calibrated_threshold_config.json"
DATA_PATH = ROOT / "data" / "processed" / "telco_clean.csv"
METRICS_PATH = ROOT / "reports" / "calibrated_test_metrics.json"
IMPORTANCE_PATH = ROOT / "reports" / "feature_importance.csv"
FIGURE_DIR = ROOT / "reports" / "figures"

st.set_page_config(
    page_title="ChurnAI | Customer Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# 2. PREMIUM DARK THEME
# ============================================================

st.markdown(
    """
    <style>
    :root {
        --navy: #0b1220;
        --panel: #15213a;
        --panel-light: #1b2b49;
        --cyan: #36cfc9;
        --blue: #6875f5;
        --text: #edf2ff;
        --muted: #a9b8d5;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 8% 0%, rgba(89,75,190,.20), transparent 38%),
            radial-gradient(ellipse at 92% 8%, rgba(0,190,220,.13), transparent 34%),
            linear-gradient(135deg, #080d1b 0%, #10172b 52%, #0b1220 100%);
        color: var(--text);
    }

    .block-container {
        max-width: 1450px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    @keyframes fadeUp {
        from { opacity: 0; transform: translateY(14px); }
        to { opacity: 1; transform: translateY(0); }
    }

    @keyframes softGlow {
        0%, 100% { box-shadow: 0 8px 28px rgba(0,0,0,.18); }
        50% { box-shadow: 0 8px 30px rgba(70,120,255,.16); }
    }

    main .block-container {
        animation: fadeUp .55s ease-out;
    }

    h1, h2, h3 {
        color: #f4f7ff !important;
        font-weight: 750 !important;
        letter-spacing: -.5px;
    }

    p, label, [data-testid="stMarkdownContainer"] {
        color: #c4cee3;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #111a30 0%, #0b1221 100%);
        border-right: 1px solid rgba(133,158,255,.16);
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.5rem;
    }

    [data-testid="stSidebar"] [role="radiogroup"] {
        gap: 8px;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label {
        background: rgba(255,255,255,.035);
        border: 1px solid rgba(150,170,220,.09);
        border-radius: 10px;
        padding: 9px 12px;
        transition: all .22s ease;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: rgba(91,112,255,.16);
        border-color: rgba(117,140,255,.5);
        transform: translateX(3px);
    }

    [data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(31,45,76,.94), rgba(19,29,51,.94));
        border: 1px solid rgba(126,151,255,.19);
        border-radius: 16px;
        padding: 18px 20px;
        box-shadow: 0 8px 28px rgba(0,0,0,.18);
        transition: transform .25s ease, border-color .25s ease;
        animation: fadeUp .55s ease-out;
    }

    [data-testid="stMetric"]:hover {
        transform: translateY(-4px);
        border-color: rgba(91,205,255,.62);
    }

    [data-testid="stMetricLabel"] {
        color: #a9b8d5 !important;
    }

    [data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-weight: 750 !important;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(22,33,57,.58);
        border: 1px solid rgba(130,154,220,.16);
        border-radius: 16px;
    }

    .stButton > button,
    .stFormSubmitButton > button,
    .stDownloadButton > button {
        background: linear-gradient(110deg, #5965ed, #168fc8);
        color: white !important;
        border: 0;
        border-radius: 11px;
        padding: .65rem 1.15rem;
        font-weight: 700;
        transition: all .22s ease;
        box-shadow: 0 5px 18px rgba(66,105,225,.20);
    }

    .stButton > button:hover,
    .stFormSubmitButton > button:hover,
    .stDownloadButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 9px 24px rgba(55,155,245,.30);
    }

    .stTextInput input,
    .stNumberInput input,
    .stSelectbox div[data-baseweb="select"] > div {
        background-color: #17233c !important;
        color: #f1f5ff !important;
        border-color: rgba(135,160,220,.25) !important;
        border-radius: 10px !important;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid rgba(130,154,220,.18);
        border-radius: 12px;
        overflow: hidden;
    }

    [data-testid="stAlert"] {
        border-radius: 12px;
        border: 1px solid rgba(130,154,220,.2);
    }

    .stProgress > div > div > div {
        background: linear-gradient(90deg, #5965ed, #22c6e8);
    }

    [data-testid="stPlotlyChart"] {
        background: rgba(19,29,50,.42);
        border: 1px solid rgba(126,151,255,.13);
        border-radius: 15px;
        padding: 7px;
        animation: fadeUp .65s ease-out;
    }

    hr {
        border-color: rgba(140,160,220,.17) !important;
    }

    footer { visibility: hidden; }

    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            animation-duration: .01ms !important;
            transition-duration: .01ms !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

px.defaults.template = "plotly_dark"


# ============================================================
# 3. SHARED FEATURE DEFINITIONS
# ============================================================

FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

NUMERIC_COLUMNS = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]


# ============================================================
# 4. LOAD MODEL, DATA AND REPORTS
# ============================================================

@st.cache_resource
def load_model(model_path):
    return joblib.load(model_path)


@st.cache_data
def load_json(json_path):
    with open(json_path, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_data(csv_path):
    return pd.read_csv(csv_path)


@st.cache_data
def load_importance(csv_path):
    return pd.read_csv(csv_path)


try:
    model = load_model(MODEL_PATH)
    threshold_config = load_json(THRESHOLD_PATH)
    threshold = float(threshold_config["selected_threshold"])
    df = load_data(DATA_PATH)
    metrics = load_json(METRICS_PATH)
    importance_df = load_importance(IMPORTANCE_PATH)

except Exception as error:
    st.error(f"Unable to load a required project file: {error}")
    st.info(
        "Check that the calibrated model, threshold configuration, "
        "processed dataset and report files exist in their expected folders."
    )
    st.stop()


# ============================================================
# 5. COMMON FUNCTIONS
# ============================================================

def style_chart(fig, height=390):
    """Apply the same transparent dark styling to every Plotly chart."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Arial", "color": "#DCE7FF", "size": 13},
        title_font={"color": "#FFFFFF", "size": 19},
        legend={
            "font": {"color": "#DCE7FF"},
            "bgcolor": "rgba(0,0,0,0)",
        },
        margin={"l": 20, "r": 20, "t": 60, "b": 35},
        height=height,
        hoverlabel={
            "bgcolor": "#1B2945",
            "font": {"color": "#FFFFFF"},
        },
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor="rgba(160,180,220,.12)",
        zeroline=False,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(160,180,220,.12)",
        zeroline=False,
    )
    return fig


def risk_category(probability):
    if probability >= 0.50:
        return "High"
    if probability >= threshold:
        return "Elevated"
    return "Low"


def predict_customers(input_df):
    """Return predictions for a dataframe containing all model features."""
    model_input = input_df[FEATURES].copy()

    for column in NUMERIC_COLUMNS:
        model_input[column] = pd.to_numeric(
            model_input[column], errors="coerce"
        )

    probabilities = model.predict_proba(model_input)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    return pd.DataFrame(
        {
            "Churn Probability (%)": (probabilities * 100).round(2),
            "Predicted Churn": [
                "Yes" if value == 1 else "No" for value in predictions
            ],
            "Risk Category": [
                risk_category(value) for value in probabilities
            ],
        }
    )


def show_metrics():
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
    col2.metric("Precision", f"{metrics['precision']:.2%}")
    col3.metric("Recall", f"{metrics['recall']:.2%}")
    col4.metric("ROC-AUC", f"{metrics['roc_auc']:.2%}")


def show_page_header(eyebrow, title, description):
    st.markdown(
        f"""
        <div style="
            padding: 23px 27px;
            border-radius: 18px;
            background: linear-gradient(
                110deg,
                rgba(79,91,213,.28),
                rgba(0,181,216,.12)
            );
            border: 1px solid rgba(130,160,255,.25);
            margin-bottom: 20px;
            animation: fadeUp .65s ease-out;
        ">
            <div style="
                font-size: 12px;
                color: #70d9ff;
                letter-spacing: 2px;
                font-weight: 750;
            ">{eyebrow}</div>
            <div style="
                color: #f4f7ff;
                font-size: 34px;
                font-weight: 800;
                margin: 8px 0;
                line-height: 1.2;
            ">{title}</div>
            <div style="color: #bdcbe5; font-size: 15px;">
                {description}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# 6. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.markdown(
    """
    <div style="padding: 12px 0 22px 0;">
        <div style="font-size: 28px; font-weight: 850; color: white;">
            ✦ CHURN<span style="color:#62d7ff;">AI</span>
        </div>
        <div style="
            font-size: 11px;
            letter-spacing: 1.5px;
            color: #91a5c8;
        ">
            CUSTOMER INTELLIGENCE PLATFORM
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Predict Customer",
        "Batch Prediction",
        "Model Insights",
        "About Project",
    ],
)

st.sidebar.divider()
st.sidebar.metric("Decision Threshold", f"{threshold:.0%}")
st.sidebar.caption(
    "Predictions are estimates based on a historical customer dataset."
)
st.sidebar.divider()
st.sidebar.caption("Built with Python, Scikit-learn, Plotly and Streamlit")


# ============================================================
# 7. PAGE: DASHBOARD
# ============================================================

if page == "Dashboard":
    show_page_header(
        "AI-POWERED CUSTOMER ANALYTICS",
        "Customer Churn Intelligence",
        "Understand customer behaviour, explore churn patterns and review "
        "machine-learning model performance.",
    )

    total_customers = len(df)
    churned = int(df["Churn"].sum())
    retained = total_customers - churned
    churn_rate = (churned / total_customers * 100) if total_customers else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Customers", f"{total_customers:,}")
    c2.metric("Churned Customers", f"{churned:,}")
    c3.metric("Retained Customers", f"{retained:,}")
    c4.metric("Historical Churn Rate", f"{churn_rate:.2f}%")

    st.divider()
    left, right = st.columns(2)

    with left:
        st.subheader("Customer Churn Distribution")
        churn_chart = pd.DataFrame(
            {
                "Customer Status": ["Retained", "Churned"],
                "Customers": [retained, churned],
            }
        )
        fig = px.pie(
            churn_chart,
            names="Customer Status",
            values="Customers",
            hole=0.58,
            color="Customer Status",
            color_discrete_map={
                "Retained": "#36CFC9",
                "Churned": "#7778FF",
            },
        )
        fig.update_traces(
            textposition="inside",
            textinfo="percent",
            marker={"line": {"color": "#111a30", "width": 3}},
        )
        fig = style_chart(fig)
        st.plotly_chart(
            fig,
            use_container_width=True,
            key="dashboard_churn_distribution",
        )

    with right:
        st.subheader("Churn by Contract")
        contract_data = (
            df.groupby("Contract")["Churn"]
            .mean()
            .mul(100)
            .reset_index(name="Churn Rate")
        )
        fig = px.bar(
            contract_data,
            x="Contract",
            y="Churn Rate",
            text_auto=".1f",
            title="Historical Churn Rate by Contract",
            color="Churn Rate",
            color_continuous_scale=["#36CFC9", "#7778FF", "#FF729F"],
        )
        fig.update_traces(
            marker_line_color="rgba(255,255,255,.18)",
            marker_line_width=1,
        )
        fig = style_chart(fig)
        st.plotly_chart(
            fig,
            use_container_width=True,
            key="dashboard_contract_churn",
        )

    st.divider()
    st.subheader("Model Performance")
    show_metrics()
    st.caption(
        "Metrics are from the held-out test split. They are not guarantees "
        "of performance on future customers."
    )

    with st.expander("Preview historical customer data"):
        st.dataframe(df.head(10), use_container_width=True)


# ============================================================
# 8. PAGE: INDIVIDUAL CUSTOMER PREDICTION
# ============================================================

elif page == "Predict Customer":
    show_page_header(
        "INDIVIDUAL CUSTOMER ANALYSIS",
        "Predict Customer Churn Risk",
        "Enter customer details to receive a model-based churn risk estimate.",
    )

    with st.form("customer_prediction_form"):
        st.subheader("Customer Profile")
        col1, col2, col3 = st.columns(3)

        with col1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox(
                "Senior Citizen",
                [0, 1],
                format_func=lambda value: "Yes" if value == 1 else "No",
            )
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])
            tenure = st.number_input(
                "Tenure (months)", min_value=0, max_value=72, value=12
            )
            phone = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox(
                "Multiple Lines", ["No phone service", "No", "Yes"]
            )

        with col2:
            internet = st.selectbox(
                "Internet Service", ["DSL", "Fiber optic", "No"]
            )
            online_security = st.selectbox(
                "Online Security", ["No internet service", "No", "Yes"]
            )
            online_backup = st.selectbox(
                "Online Backup", ["No internet service", "No", "Yes"]
            )
            device_protection = st.selectbox(
                "Device Protection", ["No internet service", "No", "Yes"]
            )
            tech_support = st.selectbox(
                "Tech Support", ["No internet service", "No", "Yes"]
            )
            streaming_tv = st.selectbox(
                "Streaming TV", ["No internet service", "No", "Yes"]
            )
            streaming_movies = st.selectbox(
                "Streaming Movies", ["No internet service", "No", "Yes"]
            )

        with col3:
            contract = st.selectbox(
                "Contract", ["Month-to-month", "One year", "Two year"]
            )
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )
            monthly_charges = st.number_input(
                "Monthly Charges ($)", min_value=0.0, value=70.0, step=1.0
            )
            total_charges = st.number_input(
                "Total Charges ($)", min_value=0.0, value=840.0, step=10.0
            )

        submitted = st.form_submit_button(
            "✨ Predict Churn Risk", use_container_width=True
        )

    if submitted:
        customer = pd.DataFrame(
            [
                {
                    "gender": gender,
                    "SeniorCitizen": senior,
                    "Partner": partner,
                    "Dependents": dependents,
                    "tenure": tenure,
                    "PhoneService": phone,
                    "MultipleLines": multiple_lines,
                    "InternetService": internet,
                    "OnlineSecurity": online_security,
                    "OnlineBackup": online_backup,
                    "DeviceProtection": device_protection,
                    "TechSupport": tech_support,
                    "StreamingTV": streaming_tv,
                    "StreamingMovies": streaming_movies,
                    "Contract": contract,
                    "PaperlessBilling": paperless,
                    "PaymentMethod": payment,
                    "MonthlyCharges": monthly_charges,
                    "TotalCharges": total_charges,
                }
            ]
        )

        probability = float(model.predict_proba(customer[FEATURES])[0, 1])
        prediction = int(probability >= threshold)
        category = risk_category(probability)

        st.divider()
        st.subheader("Prediction Result")

        r1, r2, r3 = st.columns(3)
        r1.metric("Estimated Churn Probability", f"{probability:.1%}")
        r2.metric("Model Classification", "Churn" if prediction else "Retained")
        r3.metric("Risk Band", category)

        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=probability * 100,
                number={"suffix": "%", "font": {"color": "#FFFFFF", "size": 34}},
                title={
                    "text": "Estimated churn probability",
                    "font": {"color": "#DCE7FF", "size": 17},
                },
                gauge={
                    "axis": {
                        "range": [0, 100],
                        "tickcolor": "#DCE7FF",
                        "tickfont": {"color": "#DCE7FF"},
                    },
                    "bar": {"color": "#36CFC9"},
                    "bgcolor": "rgba(0,0,0,0)",
                    "borderwidth": 0,
                    "steps": [
                        {"range": [0, threshold * 100], "color": "#183D49"},
                        {"range": [threshold * 100, 50], "color": "#37365F"},
                        {"range": [50, 100], "color": "#57364F"},
                    ],
                    "threshold": {
                        "line": {"color": "#FFFFFF", "width": 3},
                        "thickness": 0.8,
                        "value": threshold * 100,
                    },
                },
            )
        )
        gauge = style_chart(gauge, height=330)
        gauge.update_layout(margin={"l": 35, "r": 35, "t": 65, "b": 20})

        gauge_col, explanation_col = st.columns([1.15, 1])
        with gauge_col:
            st.plotly_chart(
                gauge,
                use_container_width=True,
                key="individual_prediction_gauge",
            )

        with explanation_col:
            st.markdown("### Risk interpretation")
            st.markdown(
                f"""
                **Decision threshold:** {threshold:.0%}

                **Estimated probability:** {probability:.1%}

                **Risk band:** {category}
                """
            )
            if prediction:
                st.warning(
                    "The model classifies this record as churn-positive "
                    "at the selected decision threshold."
                )
            else:
                st.success(
                    "The model classifies this record as churn-negative "
                    "at the selected decision threshold."
                )

        st.caption(
            "This is a statistical model estimate based on historical "
            "telecommunications data. It is not a certainty or a verified "
            "future outcome."
        )


# ============================================================
# 9. PAGE: BATCH PREDICTION
# ============================================================

elif page == "Batch Prediction":
    show_page_header(
        "BULK CUSTOMER ANALYSIS",
        "Batch Churn Prediction",
        "Upload a CSV file to score multiple customer records in one run.",
    )

    st.info(
        "Your CSV must contain the 19 model input columns. "
        "A customerID column is optional and will be preserved. "
        "Do not include the Churn target column."
    )

    uploaded_file = st.file_uploader(
        "Upload customer CSV",
        type=["csv"],
        key="batch_customer_csv",
    )

    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)

            if batch_df.empty:
                st.error("The uploaded CSV contains no customer records.")

            elif "Churn" in batch_df.columns:
                st.error(
                    "Remove the Churn target column before uploading. "
                    "The target must not be used as a prediction input."
                )

            else:
                missing_columns = [
                    column for column in FEATURES
                    if column not in batch_df.columns
                ]

                if missing_columns:
                    st.error(
                        "Missing required columns: "
                        + ", ".join(missing_columns)
                    )

                else:
                    input_data = batch_df[FEATURES].copy()

                    for column in NUMERIC_COLUMNS:
                        input_data[column] = pd.to_numeric(
                            input_data[column], errors="coerce"
                        )

                    invalid_senior_values = (
                        input_data["SeniorCitizen"].notna()
                        & ~input_data["SeniorCitizen"].isin([0, 1])
                    )

                    if invalid_senior_values.any():
                        st.error(
                            "SeniorCitizen must contain only 0 or 1 "
                            "(or a blank value)."
                        )
                    else:
                        results = predict_customers(input_data)
                        output = batch_df.copy()

                        for column in results.columns:
                            output[column] = results[column].values

                        st.success(
                            f"Successfully generated predictions for "
                            f"{len(output):,} customer records."
                        )

                        result_col1, result_col2, result_col3 = st.columns(3)
                        result_col1.metric("Records Scored", f"{len(output):,}")
                        result_col2.metric(
                            "Classified as Churn",
                            int((results["Predicted Churn"] == "Yes").sum()),
                        )
                        result_col3.metric(
                            "High Risk",
                            int((results["Risk Category"] == "High").sum()),
                        )

                        st.dataframe(output, use_container_width=True)

                        csv_data = output.to_csv(index=False).encode("utf-8")
                        st.download_button(
                            "⬇ Download Prediction Results",
                            data=csv_data,
                            file_name="customer_churn_predictions.csv",
                            mime="text/csv",
                            use_container_width=True,
                        )

        except Exception as error:
            st.error(f"Unable to process the uploaded CSV: {error}")


# ============================================================
# 10. PAGE: MODEL INSIGHTS
# ============================================================

elif page == "Model Insights":
    show_page_header(
        "MODEL EXPLAINABILITY",
        "Model Insights",
        "Review predictive feature importance, evaluation metrics and "
        "probability calibration diagnostics.",
    )

    st.subheader("Feature Importance")
    st.write(
        "Permutation importance measures how much validation ROC-AUC "
        "changes when a feature is shuffled. Higher values indicate a "
        "greater predictive contribution in this evaluation."
    )

    top_features = (
        importance_df.head(12)
        .sort_values("Importance", ascending=True)
    )

    fig = px.bar(
        top_features,
        x="Importance",
        y="Feature",
        orientation="h",
        title="Top Customer Churn Predictors",
        color="Importance",
        color_continuous_scale=["#36CFC9", "#7778FF"],
    )
    fig = style_chart(fig, height=470)
    st.plotly_chart(
        fig,
        use_container_width=True,
        key="model_insights_feature_importance",
    )

    st.divider()
    st.subheader("Calibrated Model Test Performance")
    show_metrics()

    metric_col1, metric_col2, metric_col3 = st.columns(3)
    metric_col1.metric("PR-AUC", f"{metrics['pr_auc']:.2%}")
    metric_col2.metric("Brier Score", f"{metrics['brier_score']:.4f}")
    metric_col3.metric("Selected Threshold", f"{threshold:.2f}")

    st.caption(
        "The threshold was selected using validation data. The displayed "
        "test metrics evaluate the calibrated model at that threshold."
    )

    st.divider()
    matrix_path = FIGURE_DIR / "calibrated_confusion_matrix.png"
    calibration_path = FIGURE_DIR / "calibration_curve.png"

    image_left, image_right = st.columns(2)

    with image_left:
        st.subheader("Confusion Matrix")
        if matrix_path.exists():
            st.image(
                str(matrix_path),
                caption=(
                    "Calibrated Gradient Boosting model at the "
                    "validation-selected threshold of 13%."
                ),
                use_container_width=True,
            )
        else:
            st.info("The calibrated confusion matrix image is unavailable.")

    with image_right:
        st.subheader("Calibration Curve")
        if calibration_path.exists():
            st.image(
                str(calibration_path),
                caption=(
                    "Calibrated model diagnostic on the held-out test split."
                ),
                use_container_width=True,
            )
        else:
            st.info("The calibration curve image is unavailable.")


# ============================================================
# 11. PAGE: ABOUT PROJECT
# ============================================================

elif page == "About Project":
    show_page_header(
        "PROJECT OVERVIEW",
        "About ChurnAI",
        "A machine-learning demonstration for historical customer churn "
        "classification and risk analysis.",
    )

    st.markdown(
        """
        ## Customer Churn & Retention Risk Prediction

        This project uses machine learning to classify historical
        telecommunications customer records according to churn risk.

        ### Dataset

        - IBM Telco Customer Churn dataset
        - 7,043 customer records
        - 19 input features
        - Binary target: Churn (Yes / No)

        ### Machine Learning Workflow

        - Data cleaning and exploratory data analysis
        - Preprocessing pipeline for numeric and categorical features
        - Gradient Boosting classifier
        - Sigmoid probability calibration
        - Validation-based decision threshold selection
        - Permutation feature importance

        ### Technologies

        - Python, Pandas and NumPy
        - Scikit-learn and Joblib
        - Plotly and Streamlit

        ### Important Limitation

        This dataset is a historical snapshot containing a Churn label.
        It does not provide a verified future subscription renewal outcome.
        Therefore, this application demonstrates historical customer churn
        classification; it should not be described as a proven subscription
        renewal forecasting system.
        """
    )

    st.divider()
    st.subheader("Model Evaluation")
    show_metrics()
    st.caption(
        "Metrics are based on the held-out test split used during model "
        "development. Actual performance may differ on new data."
    )


# 12. FOOTER
# ============================================================

st.divider()
st.markdown(
    """
    <div style="
        text-align: center;
        color: #8293b5;
        font-size: 12px;
        padding: 10px 0 4px 0;
    ">
        CHURNAI · CUSTOMER INTELLIGENCE PLATFORM
        <br>
        Built with Python, Scikit-learn, Plotly and Streamlit
    </div>
    """,
    unsafe_allow_html=True,
)
