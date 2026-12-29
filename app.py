
from pathlib import Path

import pandas as pd
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer


# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Credit Card Fraud Detection")
st.write("Enter transaction details to check whether a transaction may be fraudulent.")

DATA = Path(__file__).parent / "credit_card_fraud_2026.csv"


# --------------------------------
# MODEL TRAINING
# --------------------------------

@st.cache_resource
def train():

    if not DATA.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA}"
        )

    df = pd.read_csv(DATA)

    if "transaction_id" not in df.columns:
        raise ValueError("transaction_id column is missing.")

    if "is_fraud" not in df.columns:
        raise ValueError("is_fraud target column is missing.")

    if df.empty:
        raise ValueError("Dataset is empty.")

    X = df.drop(
        columns=["transaction_id", "is_fraud"]
    )

    y = df["is_fraud"]

    if y.isna().any():
        raise ValueError("Target column contains missing values.")

    if y.nunique() != 2:
        raise ValueError("Target must contain exactly two classes.")

    text_cols = [
        c for c in X.columns
        if not pd.api.types.is_numeric_dtype(X[c])
    ]

    num_cols = [
        c for c in X.columns
        if c not in text_cols
    ]

    transformers = []

    if text_cols:
        text_pipeline = Pipeline([
            ("imputer", SimpleImputer(
                strategy="constant",
                fill_value="Missing",
                keep_empty_features=True
            )),
            ("encoder", OneHotEncoder(
                handle_unknown="ignore"
            ))
        ])

        transformers.append(
            ("text", text_pipeline, text_cols)
        )

    if num_cols:
        num_pipeline = Pipeline([
            ("imputer", SimpleImputer(
                strategy="median",
                keep_empty_features=True
            )),
            ("scaler", StandardScaler())
        ])

        transformers.append(
            ("num", num_pipeline, num_cols)
        )

    model = Pipeline([
        ("prep", ColumnTransformer(transformers)),
        ("clf", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ])

    model.fit(X, y)

    return model, X


# --------------------------------
# LOAD MODEL
# --------------------------------

try:

    with st.spinner("Training fraud detection model..."):
        model, X = train()

    st.success("Model trained successfully!")

except Exception as e:

    st.error("Unable to train the model.")

    st.exception(e)

    st.stop()


# --------------------------------
# TRANSACTION INPUT
# --------------------------------

st.subheader("Transaction Details")

values = {}

with st.form("transaction_form"):

    for col in X.columns:

        label = col.replace("_", " ").title()

        if pd.api.types.is_bool_dtype(X[col]):

            values[col] = st.checkbox(label)

        elif pd.api.types.is_numeric_dtype(X[col]):

            median_value = X[col].median()

            if pd.isna(median_value):
                median_value = 0

            if pd.api.types.is_integer_dtype(X[col]):

                values[col] = st.number_input(
                    label,
                    value=int(median_value),
                    step=1
                )

            else:

                values[col] = st.number_input(
                    label,
                    value=float(median_value)
                )

        else:

            options = sorted(
                X[col].dropna().unique().tolist(),
                key=str
            )

            if not options:
                options = ["Missing"]

            values[col] = st.selectbox(
                label,
                options
            )

    submitted = st.form_submit_button(
        "Check Transaction",
        type="primary"
    )


# --------------------------------
# FRAUD PREDICTION
# --------------------------------

if submitted:

    try:

        row = pd.DataFrame(
            [values],
            columns=X.columns
        )

        prediction = model.predict(row)[0]

        probabilities = model.predict_proba(row)[0]

        fraud_index = list(model.classes_).index(1)

        score = probabilities[fraud_index]

        st.divider()

        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Fraud Probability",
                f"{score * 100:.2f}%"
            )

        with col2:
            st.metric(
                "Prediction",
                "Fraud" if prediction == 1 else "Genuine"
            )

        if prediction == 1:

            st.error(
                "⚠️ Flagged as a possible fraudulent transaction."
            )

        else:

            st.success(
                "✅ Transaction classified as genuine."
            )

        st.caption(
            "This is a machine learning prediction, "
            "not a definitive fraud determination."
        )

    except Exception as e:

        st.error("Prediction failed.")

        st.exception(e)
