
import os
import sys
import joblib
import pandas as pd

from src.exception import CustomException


class CustomData:
    def __init__(
        self,
        no_of_dependents,
        education,
        self_employed,
        income_annum,
        loan_amount,
        loan_term,
        cibil_score,
        residential_assets_value,
        commercial_assets_value,
        luxury_assets_value,
        bank_asset_value
    ):
        self.no_of_dependents = no_of_dependents
        self.education = education
        self.self_employed = self_employed
        self.income_annum = income_annum
        self.loan_amount = loan_amount
        self.loan_term = loan_term
        self.cibil_score = cibil_score
        self.residential_assets_value = residential_assets_value
        self.commercial_assets_value = commercial_assets_value
        self.luxury_assets_value = luxury_assets_value
        self.bank_asset_value = bank_asset_value

    def to_dataframe(self):
        try:
            data = {
                "no_of_dependents": [self.no_of_dependents],
                "education": [self.education],
                "self_employed": [self.self_employed],
                "income_annum": [self.income_annum],
                "loan_amount": [self.loan_amount],
                "loan_term": [self.loan_term],
                "cibil_score": [self.cibil_score],
                "residential_assets_value": [
                    self.residential_assets_value
                ],
                "commercial_assets_value": [
                    self.commercial_assets_value
                ],
                "luxury_assets_value": [
                    self.luxury_assets_value
                ],
                "bank_asset_value": [self.bank_asset_value]
            }

            return pd.DataFrame(data)

        except Exception as e:
            raise CustomException(e, sys)


class PredictPipeline:
    def __init__(self):
        self.model_path = os.path.join(
            "artifacts", "model.pkl"
        )

    def predict(self, input_df):
        try:
            if not os.path.exists(self.model_path):
                raise FileNotFoundError(
                    f"Model file not found: {self.model_path}"
                )

            model = joblib.load(self.model_path)

            predictions = model.predict(input_df)
            probabilities = model.predict_proba(input_df)

            # The project maps Approved to 1 and Rejected to 0.
            class_labels = list(model.classes_)
            approved_index = class_labels.index(1)

            prediction = int(predictions[0])
            probability = float(
                probabilities[0][approved_index]
            )

            return prediction, probability

        except Exception as e:
            raise CustomException(e, sys)
