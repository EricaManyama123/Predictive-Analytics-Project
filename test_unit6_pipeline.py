
from src.pipeline.predict_pipeline import (
    CustomData,
    PredictPipeline
)


if __name__ == "__main__":
    applicant = CustomData(
        no_of_dependents=2,
        education="Graduate",
        self_employed="No",
        income_annum=5000000,
        loan_amount=15000000,
        loan_term=10,
        cibil_score=750,
        residential_assets_value=5000000,
        commercial_assets_value=2000000,
        luxury_assets_value=3000000,
        bank_asset_value=2000000
    )

    input_df = applicant.to_dataframe()

    predictor = PredictPipeline()
    prediction, probability = predictor.predict(input_df)

    result = "Approved" if prediction == 1 else "Rejected"

    print("Applicant Data:")
    print(input_df.to_string(index=False))
    print("\nPredicted loan status:", result)
    print(f"Estimated approval probability: {probability:.2%}")
