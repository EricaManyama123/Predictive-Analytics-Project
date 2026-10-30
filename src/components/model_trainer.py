
import os
import sys
import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)

from src.components.data_transformation import DataTransformation
from src.logger import logging
from src.exception import CustomException


class ModelTrainer:
    def initiate_model_training(self):
        try:
            logging.info("Starting model training")

            # Load the original training and testing datasets
            train_df = pd.read_csv("artifacts/train.csv")
            test_df = pd.read_csv("artifacts/test.csv")

            # Clean column names and text values
            for df in [train_df, test_df]:
                df.columns = df.columns.str.strip()

                for column in df.select_dtypes(
                    include=["object"]
                ).columns:
                    df[column] = df[column].str.strip()

            # Separate features and target
            X_train = train_df.drop(
                columns=["loan_status", "loan_id"]
            )
            X_test = test_df.drop(
                columns=["loan_status", "loan_id"]
            )

            target_mapping = {
                "Approved": 1,
                "Rejected": 0
            }

            y_train = train_df["loan_status"].map(target_mapping)
            y_test = test_df["loan_status"].map(target_mapping)

            if y_train.isna().any() or y_test.isna().any():
                raise ValueError("Unexpected loan_status values")

            # Get the preprocessing pipeline structure
            transformer = DataTransformation()

            # Build a complete pipeline for each model
            models = {
                "Logistic Regression": Pipeline(
                    steps=[
                        (
                            "preprocessor",
                            transformer.get_data_transformer_object(
                                train_df
                            )
                        ),
                        (
                            "classifier",
                            LogisticRegression(max_iter=1000)
                        )
                    ]
                ),

                "Random Forest": Pipeline(
                    steps=[
                        (
                            "preprocessor",
                            transformer.get_data_transformer_object(
                                train_df
                            )
                        ),
                        (
                            "classifier",
                            RandomForestClassifier(
                                n_estimators=200,
                                random_state=42,
                                class_weight="balanced"
                            )
                        )
                    ]
                )
            }

            results = {}

            for model_name, model in models.items():
                logging.info(f"Training {model_name}")

                # Fit preprocessing and model on training data
                model.fit(X_train, y_train)

                # Evaluate on the untouched test set
                predictions = model.predict(X_test)
                probabilities = model.predict_proba(X_test)[:, 1]

                metrics = {
                    "Accuracy": accuracy_score(
                        y_test, predictions
                    ),
                    "Precision": precision_score(
                        y_test, predictions, zero_division=0
                    ),
                    "Recall": recall_score(
                        y_test, predictions, zero_division=0
                    ),
                    "F1 Score": f1_score(
                        y_test, predictions, zero_division=0
                    ),
                    "ROC-AUC": roc_auc_score(
                        y_test, probabilities
                    )
                }

                results[model_name] = metrics

                print(f"\n{'=' * 45}")
                print(model_name)
                print(f"{'=' * 45}")

                for metric, value in metrics.items():
                    print(f"{metric}: {value:.4f}")

                print("\nClassification Report:")
                print(
                    classification_report(
                        y_test,
                        predictions,
                        target_names=["Rejected", "Approved"],
                        zero_division=0
                    )
                )

            # Select the model with the highest test F1 score
            best_model_name = max(
                results,
                key=lambda name: results[name]["F1 Score"]
            )

            best_model = models[best_model_name]

            os.makedirs("artifacts", exist_ok=True)

            joblib.dump(
                best_model,
                "artifacts/best_model.pkl"
            )

            print("\nBest model:", best_model_name)
            print("Saved at: artifacts/best_model.pkl")

            logging.info("Model training completed successfully")

            return best_model, results

        except Exception as e:
            raise CustomException(e, sys)
