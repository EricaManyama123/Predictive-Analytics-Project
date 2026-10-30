
import streamlit as st
import pandas as pd

from src.components.predict import PredictionPipeline


st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="wide"
)

st.title("🏦 Loan Approval Prediction")
st.write(
    "Enter applicant information to receive a machine-learning "
    "prediction of the loan outcome."
)

st.info(
    "This application is an educational project. Its predictions "
    "are not actual bank lending decisions."
)

with st.form("loan_application_form"):
    st.subheader("Applicant Information")

    col1, col2 = st.columns(2)

    with col1:
        dependents = st.number_input(
            "Number of dependants",
            min_value=0,
            max_value=20,
            value=2
        )

        education = st.selectbox(
            "Education",
            ["Graduate", "Not Graduate"]
        )

        self_employed = st.selectbox(
            "Self-employed?",
            ["No", "Yes"]
        )

        income = st.number_input(
            "Annual income (INR)",
            min_value=0,
            value=5000000,
            step=100000
        )

        loan_amount = st.number_input(
            "Loan amount (INR)",
            min_value=0,
            value=15000000,
            step=100000
        )

        loan_term = st.number_input(
            "Loan term (years)",
            min_value=1,
            max_value=30,
            value=10
        )

    with col2:
        cibil_score = st.number_input(
            "CIBIL score",
            min_value=300,
            max_value=900,
            value=750
        )

        residential_assets = st.number_input(
            "Residential assets value (INR)",
            min_value=0,
            value=5000000,
            step=100000
        )

        commercial_assets = st.number_input(
            "Commercial assets value (INR)",
            min_value=0,
            value=2000000,
            step=100000
        )

        luxury_assets = st.number_input(
            "Luxury assets value (INR)",
            min_value=0,
            value=3000000,
            step=100000
        )

        bank_assets = st.number_input(
            "Bank assets value (INR)",
            min_value=0,
            value=2000000,
            step=100000
        )

    submitted = st.form_submit_button(
        "Predict Loan Status",
        use_container_width=True
    )


if submitted:
    applicant = pd.DataFrame([{
        "no_of_dependents": dependents,
        "education": education,
        "self_employed": self_employed,
        "income_annum": income,
        "loan_amount": loan_amount,
        "loan_term": loan_term,
        "cibil_score": cibil_score,
        "residential_assets_value": residential_assets,
        "commercial_assets_value": commercial_assets,
        "luxury_assets_value": luxury_assets,
        "bank_asset_value": bank_assets
    }])

    try:
        predictor = PredictionPipeline()
        result = predictor.predict(applicant)

        status = result.loc[0, "predicted_loan_status"]
        probability = result.loc[0, "approval_probability"]

        st.subheader("Prediction Result")

        if status == "Approved":
            st.success(f"Predicted outcome: {status}")
        else:
            st.warning(f"Predicted outcome: {status}")

        st.metric(
            "Estimated approval probability",
            f"{probability:.2%}"
        )

        st.caption(
            "This is a model-estimated probability, not a guarantee "
            "of approval or a calibrated estimate of real-world "
            "lending outcomes."
        )

    except Exception as error:
        st.error("Prediction failed. Check the model and input data.")
        st.exception(error)
