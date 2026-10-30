
import os
import sys
import joblib
import pandas as pd

from src.logger import logging
from src.exception import CustomException


class PredictionPipeline:
    def __init__(self):
        self.model_path = os.path.join(
    "artifacts", "model.pkl"
)

        self.required_features = [
            "no_of_dependents",
            "education",
            "self_employed",
            "income_annum",
            "loan_amount",
            "loan_term",
            "cibil_score",
            "residential_assets_value",
            "commercial_assets_value",
            "luxury_assets_value",
            "bank_asset_value"
        ]

    def predict(self, applicant_data: pd.DataFrame):
        try:
            logging.info("Starting loan approval prediction")

            if not os.path.exists(self.model_path):
                raise FileNotFoundError(
                    f"Trained model not found: {self.model_path}"
                )

            # Load the saved, fitted preprocessing and model pipeline
            model = joblib.load(self.model_path)

            # Work with a copy of the applicant data
            applicant_data = applicant_data.copy()
            applicant_data.columns = (
                applicant_data.columns.str.strip()
            )

            # Check that all required input features are provided
            missing_columns = [
                column
                for column in self.required_features
                if column not in applicant_data.columns
            ]

            if missing_columns:
                raise ValueError(
                    f"Missing applicant features: {missing_columns}"
                )

            # Keep features in the same order as training
            applicant_data = applicant_data[
                self.required_features
            ]

            # Clean categorical text values
            for column in ["education", "self_employed"]:
                applicant_data[column] = (
                    applicant_data[column]
                    .astype("string")
                    .str.strip()
                )

            # Validate the categorical inputs
            valid_education = {
                "Graduate", "Not Graduate"
            }
            valid_employment = {"Yes", "No"}

            if not applicant_data["education"].isin(
                valid_education
            ).all():
                raise ValueError(
                    "education must be Graduate or Not Graduate"
                )

            if not applicant_data["self_employed"].isin(
                valid_employment
            ).all():
                raise ValueError(
                    "self_employed must be Yes or No"
                )

            # Predict the class and approval probability
            predictions = model.predict(applicant_data)
            probabilities = model.predict_proba(
                applicant_data
            )

            # Find the probability corresponding to Approved (class 1)
            class_labels = list(model.classes_)
            approved_index = class_labels.index(1)

            results = applicant_data.copy()

            results["predicted_loan_status"] = [
                "Approved" if prediction == 1 else "Rejected"
                for prediction in predictions
            ]

            results["approval_probability"] = (
                probabilities[:, approved_index]
            ).round(4)

            logging.info("Prediction completed successfully")

            return results[
                [
                    "predicted_loan_status",
                    "approval_probability"
                ]
            ]

        except Exception as e:
            raise CustomException(e, sys)
