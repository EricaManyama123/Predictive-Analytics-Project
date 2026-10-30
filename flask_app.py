
from flask import Flask, render_template, request
from src.pipeline.predict_pipeline import (
    CustomData,
    PredictPipeline
)

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        form = request.form

        applicant = CustomData(
            no_of_dependents=int(
                form["no_of_dependents"]
            ),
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

        # Basic server-side input validation
        if (input_df.select_dtypes(include="number") < 0).any().any():
            raise ValueError("Numeric values cannot be negative.")

        if not 300 <= applicant.cibil_score <= 900:
            raise ValueError("CIBIL score must be between 300 and 900.")

        if applicant.loan_term <= 0:
            raise ValueError("Loan term must be greater than zero.")

        if applicant.education not in ["Graduate", "Not Graduate"]:
            raise ValueError("Invalid education selection.")

        if applicant.self_employed not in ["Yes", "No"]:
            raise ValueError("Invalid self-employment selection.")

        prediction, probability = PredictPipeline().predict(
            input_df
        )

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
    app.run(host="127.0.0.1", port=5000, debug=True)
