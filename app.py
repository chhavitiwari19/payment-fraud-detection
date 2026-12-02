
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Payment Fraud Detection",
    page_icon="💳",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load("payment_fraud_model.pkl")

model = load_model()
features = list(model.feature_names_in_)

st.title("💳 Payment Fraud Detection System")
st.write("Machine Learning Based Transaction Risk Classification")

st.info(
    "Upload a CSV file containing transaction features "
    "to identify potentially fraudulent transactions."
)

st.subheader("Upload Transaction Dataset")

uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    data = pd.read_csv(uploaded_file)

    missing_columns = [
        col for col in features if col not in data.columns
    ]

    if missing_columns:
        st.error(
            "Missing required columns: "
            + ", ".join(missing_columns)
        )

    elif data.empty:
        st.warning("The uploaded CSV file is empty.")

    else:
        X = data[features].copy()

        try:
            X = X.apply(pd.to_numeric, errors="raise")

            if X.isnull().any().any():
                st.error("Dataset contains missing values.")
            elif not __import__("numpy").isfinite(X.to_numpy()).all():
                st.error("Dataset contains infinite values.")
            else:
                predictions = model.predict(X)
                probabilities = model.predict_proba(X)[:, 1]

                results = data.copy()
                results["Prediction"] = [
                    "Potential Fraud" if p == 1
                    else "Likely Legitimate"
                    for p in predictions
                ]
                results["Fraud Probability (%)"] = (
                    probabilities * 100
                ).round(2)

                total = len(results)
                fraud_count = int((predictions == 1).sum())
                legitimate_count = total - fraud_count

                st.subheader("Prediction Summary")

                col1, col2, col3 = st.columns(3)

                col1.metric("Total Transactions", total)
                col2.metric("Potential Fraud", fraud_count)
                col3.metric("Likely Legitimate", legitimate_count)

                st.subheader("Transaction Results")
                st.dataframe(results, use_container_width=True)

                csv = results.to_csv(index=False).encode("utf-8")

                st.download_button(
                    "Download Prediction Report",
                    data=csv,
                    file_name="payment_fraud_results.csv",
                    mime="text/csv"
                )

        except (ValueError, TypeError) as error:
            st.error(f"Invalid transaction data: {error}")

st.divider()

st.caption(
    "Educational prototype. This model uses a historical "
    "European credit-card transaction dataset as a proxy. "
    "Predictions are not proof of fraud and should not be "
    "used to approve or block real payments."
)
