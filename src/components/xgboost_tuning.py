
import os
import sys
import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    classification_report,
    confusion_matrix
)
from xgboost import XGBClassifier

from src.components.data_transformation import DataTransformation
from src.logger import logging
from src.exception import CustomException


class XGBoostTuning:
    def initiate_tuning(self):
        try:
            logging.info("Starting XGBoost hyperparameter tuning")

            train_df = pd.read_csv("artifacts/train.csv")
            test_df = pd.read_csv("artifacts/test.csv")

            for df in [train_df, test_df]:
                df.columns = df.columns.str.strip()

                for column in df.select_dtypes(
                    include=["object"]
                ).columns:
                    df[column] = df[column].str.strip()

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

            transformer = DataTransformation()

            pipeline = Pipeline(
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

            param_grid = {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [3, 5],
                "classifier__learning_rate": [0.05, 0.1]
            }

            cv = StratifiedKFold(
                n_splits=5,
                shuffle=True,
                random_state=42
            )

            search = GridSearchCV(
                estimator=pipeline,
                param_grid=param_grid,
                scoring="roc_auc",
                cv=cv,
                n_jobs=-1,
                verbose=1,
                refit=True
            )

            # Hyperparameter tuning uses training data only
            search.fit(X_train, y_train)

            best_model = search.best_estimator_

            print("\nBest XGBoost parameters:")
            print(search.best_params_)

            print(
                "\nBest mean CV ROC-AUC:",
                round(search.best_score_, 6)
            )

            # Evaluate the selected pipeline once on held-out test data
            predictions = best_model.predict(X_test)
            probabilities = best_model.predict_proba(X_test)[:, 1]

            test_auc = roc_auc_score(y_test, probabilities)

            print("\nHeld-out test results:")
            print("Test ROC-AUC:", round(test_auc, 6))
            print(
                "Accuracy:",
                round(accuracy_score(y_test, predictions), 4)
            )

            print("\nConfusion matrix:")
            print(confusion_matrix(y_test, predictions, labels=[0, 1]))

            print("\nClassification report:")
            print(
                classification_report(
                    y_test,
                    predictions,
                    labels=[0, 1],
                    target_names=["Rejected", "Approved"],
                    zero_division=0
                )
            )

            os.makedirs("artifacts", exist_ok=True)

            joblib.dump(
                best_model,
                "artifacts/model.pkl"
            )

            print("\nFinal model saved to artifacts/model.pkl")
            print(
                "CV-to-test ROC-AUC difference:",
                round(search.best_score_ - test_auc, 6)
            )

            logging.info("XGBoost tuning completed successfully")

            return best_model, search.best_params_, search.best_score_, test_auc

        except Exception as e:
            raise CustomException(e, sys)
