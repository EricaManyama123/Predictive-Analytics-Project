
import os
import sys
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score

from src.logger import logging
from src.exception import CustomException


class ModelInterpretation:
    def initiate_feature_importance(self):
        try:
            logging.info("Starting model interpretation")

            # Load the tuned pipeline
            model = joblib.load("artifacts/model.pkl")

            # Load the held-out test data
            test_df = pd.read_csv("artifacts/test.csv")
            test_df.columns = test_df.columns.str.strip()

            for column in test_df.select_dtypes(
                include=["object"]
            ).columns:
                test_df[column] = test_df[column].str.strip()

            # Separate input features and target
            X_test = test_df.drop(
                columns=["loan_status", "loan_id"]
            )

            y_test = test_df["loan_status"].map({
                "Approved": 1,
                "Rejected": 0
            })

            if y_test.isna().any():
                raise ValueError("Unexpected loan_status values")

            # Measure importance using macro F1
            result = permutation_importance(
                model,
                X_test,
                y_test,
                scoring="f1_macro",
                n_repeats=10,
                random_state=42,
                n_jobs=-1
            )

            # Summarize importance for original input features
            importance_df = pd.DataFrame({
                "Feature": X_test.columns,
                "Importance": result.importances_mean,
                "Std_Deviation": result.importances_std
            }).sort_values(
                by="Importance",
                ascending=False
            )

            os.makedirs("artifacts", exist_ok=True)

            importance_df.to_csv(
                "artifacts/feature_importance.csv",
                index=False
            )

            print("\nFeature Importance:")
            print(importance_df.to_string(index=False))

            # Plot the 10 most important features
            top_features = importance_df.head(10).sort_values(
                by="Importance",
                ascending=True
            )

            plt.figure(figsize=(10, 6))
            plt.barh(
                top_features["Feature"],
                top_features["Importance"],
                xerr=top_features["Std_Deviation"]
            )
            plt.xlabel("Decrease in macro F1 when shuffled")
            plt.ylabel("Applicant feature")
            plt.title("XGBoost: Permutation Feature Importance")
            plt.tight_layout()

            plt.savefig(
                "artifacts/feature_importance.png",
                dpi=300,
                bbox_inches="tight"
            )
            plt.show()

            logging.info("Feature importance analysis completed")

            print("\nSaved results:")
            print("artifacts/feature_importance.csv")
            print("artifacts/feature_importance.png")

            return importance_df

        except Exception as e:
            raise CustomException(e, sys)
