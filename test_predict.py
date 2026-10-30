
import pandas as pd

from src.components.predict import PredictionPipeline


if __name__ == "__main__":

    # Example applicant information
    applicant = pd.DataFrame([
        {
            "no_of_dependents": 2,
            "education": "Graduate",
            "self_employed": "No",
            "income_annum": 5000000,
            "loan_amount": 15000000,
            "loan_term": 10,
            "cibil_score": 750,
            "residential_assets_value": 5000000,
            "commercial_assets_value": 2000000,
            "luxury_assets_value": 3000000,
            "bank_asset_value": 2000000
        }
    ])

    predictor = PredictionPipeline()
    result = predictor.predict(applicant)

    print("\nLoan Prediction Result")
    print(result.to_string(index=False))
    print(
        "\nNote: This is a model prediction, "
        "not an actual bank lending decision."
    )
