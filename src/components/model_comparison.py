
import sys
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier

from src.components.data_transformation import DataTransformation
from src.logger import logging
from src.exception import CustomException


class ModelComparison:
    def initiate_model_comparison(self):
        try:
            logging.info("Starting model comparison with 5-fold CV")

            # Load the training data only.
            # The held-out test set is not used for model selection.
            train_df = pd.read_csv("artifacts/train.csv")
            train_df.columns = train_df.columns.str.strip()

            for column in train_df.select_dtypes(
                include=["object"]
            ).columns:
                train_df[column] = train_df[column].str.strip()

            X_train = train_df.drop(
                columns=["loan_status", "loan_id"]
            )

            y_train = train_df["loan_status"].map({
                "Approved": 1,
                "Rejected": 0
            })

            if y_train.isna().any():
                raise ValueError("Unexpected loan_status values")

            # Create an independent preprocessor for each pipeline.
            transformer = DataTransformation()

            logistic_pipeline = Pipeline(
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
            )

            random_forest_pipeline = Pipeline(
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
                            random_state=42,
                            n_jobs=1
                        )
                    )
                ]
            )

            xgboost_pipeline = Pipeline(
                steps=[
                    (
                        "preprocessor",
                        transformer.get_data_transformer_object(
                            train_df
                        )
                    ),
                    (
                        "classifier",
                        XGBClassifier(
                            eval_metric="logloss",
                            random_state=42,
                            n_jobs=1
                        )
                    )
                ]
            )

            candidates = {
                "Logistic Regression": logistic_pipeline,
                "Random Forest": random_forest_pipeline,
                "XGBoost": xgboost_pipeline
            }

            # Keep class proportions similar in each fold.
            cv = StratifiedKFold(
                n_splits=5,
                shuffle=True,
                random_state=42
            )

            results = []

            for name, model in candidates.items():
                logging.info(f"Evaluating {name}")

                scores = cross_val_score(
                    model,
                    X_train,
                    y_train,
                    cv=cv,
                    scoring="roc_auc",
                    n_jobs=-1
                )

                mean_auc = scores.mean()
                std_auc = scores.std()

                results.append({
                    "Model": name,
                    "Mean CV ROC-AUC": mean_auc,
                    "Std CV ROC-AUC": std_auc
                })

                print(
                    f"{name}: "
                    f"fold scores = {scores.round(4)}, "
                    f"mean ROC-AUC = {mean_auc:.4f}, "
                    f"standard deviation = {std_auc:.4f}"
                )

            results_df = pd.DataFrame(results).sort_values(
                by="Mean CV ROC-AUC",
                ascending=False
            )

            results_df.to_csv(
                "artifacts/model_comparison.csv",
                index=False
            )

            print("\nModel comparison, ranked by mean CV ROC-AUC:")
            print(results_df.to_string(index=False))

            best_name = results_df.iloc[0]["Model"]

            print("\nBest candidate by mean CV ROC-AUC:", best_name)
            print("Results saved to artifacts/model_comparison.csv")

            logging.info("Model comparison completed successfully")

            return candidates, results_df, best_name

        except Exception as e:
            raise CustomException(e, sys)
