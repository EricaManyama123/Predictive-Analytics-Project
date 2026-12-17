
import os
import math
import pandas as pd

from flask import Flask, render_template, request
from src.pipeline.predict_pipeline import (
    CustomData,
    PredictPipeline
)

app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True

# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_PATH = os.path.join(BASE_DIR, "artifacts", "train.csv")

# Load training data ranges once at startup
train_data = pd.read_csv(TRAIN_PATH)

NUMERIC_FEATURES = [
    "no_of_dependents",
    "income_annum",
    "loan_amount",
    "loan_term",
    "cibil_score",
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value"
]

TRAINING_RANGES = {
    feature: (
        float(train_data[feature].min()),
        float(train_data[feature].max())
    )
    for feature in NUMERIC_FEATURES
}

# Load model once at startup
pipeline = PredictPipeline()


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        form = request.form

        applicant = CustomData(
            no_of_dependents=int(form["no_of_dependents"]),
            education=form["education"],
            self_employed=form["self_employed"],
            income_annum=float(form["income_annum"]),
            loan_amount=float(form["loan_amount"]),
            loan_term=int(form["loan_term"]),
            cibil_score=int(form["cibil_score"]),
            residential_assets_value=float(
                form["residential_assets_value"]
            ),
            commercial_assets_value=float(
                form["commercial_assets_value"]
            ),
            luxury_assets_value=float(
                form["luxury_assets_value"]
            ),
            bank_asset_value=float(
                form["bank_asset_value"]
            )
        )

        input_df = applicant.to_dataframe()

        # Validate categorical inputs
        if applicant.education not in ["Graduate", "Not Graduate"]:
            raise ValueError("Invalid education selection.")

        if applicant.self_employed not in ["Yes", "No"]:
            raise ValueError("Invalid self-employment selection.")

        # Check for invalid numeric values
        for feature in NUMERIC_FEATURES:
            value = float(input_df.iloc[0][feature])

            if not math.isfinite(value):
                raise ValueError(
                    f"{feature} must be a valid finite number."
                )

        # Check whether inputs are within training ranges
        outside_features = []

        for feature, (minimum, maximum) in TRAINING_RANGES.items():
            value = float(input_df.iloc[0][feature])

            if value < minimum or value > maximum:
                outside_features.append(
                    f"{feature}: entered {value:,.2f}; "
                    f"training range {minimum:,.2f} to {maximum:,.2f}"
                )

        # Third outcome: Outside Training Range
        if outside_features:
            return render_template(
                "index.html",
                result="Outside Training Range",
                error=(
                    "Prediction blocked. The following inputs "
                    "are outside the model's training range: "
                    + "; ".join(outside_features)
                )
            )

        # Make prediction only when all numeric inputs are valid
        prediction, probability = pipeline.predict(input_df)

        result = "Approved" if prediction == 1 else "Rejected"

        return render_template(
            "index.html",
            result=result,
            probability=f"{probability:.2%}"
        )

    except (ValueError, KeyError) as error:
        return render_template(
            "index.html",
            error=str(error)
        ), 400

    except Exception:
        app.logger.exception("Loan prediction failed")

        return render_template(
            "index.html",
            error=(
                "The prediction could not be completed. "
                "Please check the application setup and try again."
            )
        ), 500


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        threaded=False
    )
