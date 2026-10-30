
import os
import sys
import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score
)

from src.components.data_transformation import DataTransformation
from src.logger import logging
from src.exception import CustomException


class ModelTuning:
    def initiate_model_tuning(self):
        try:
            logging.info("Starting Random Forest hyperparameter tuning")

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

            # Create preprocessing and classifier pipeline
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
                        RandomForestClassifier(
                            random_state=42,
                            class_weight="balanced"
                        )
                    )
                ]
            )

            # Test different Random Forest settings
            param_grid = {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [None, 15],
                "classifier__min_samples_split": [2, 5],
                "classifier__min_samples_leaf": [1, 2]
            }

            cv = StratifiedKFold(
                n_splits=5,
                shuffle=True,
                random_state=42
            )

            search = GridSearchCV(
                estimator=pipeline,
                param_grid=param_grid,
                scoring="f1_macro",
                cv=cv,
                n_jobs=-1,
                verbose=1,
                refit=True
            )

            # Tune using training data only
            search.fit(X_train, y_train)

            best_model = search.best_estimator_

            print("\nBest parameters:")
            print(search.best_params_)

            print(
                "\nBest mean cross-validation macro F1:",
                round(search.best_score_, 4)
            )

            # Evaluate the selected model on the held-out test set
            predictions = best_model.predict(X_test)
            probabilities = best_model.predict_proba(X_test)[:, 1]

            print("\nFinal test results:")
            print(
                "Accuracy:",
                round(accuracy_score(y_test, predictions), 4)
            )
            print(
                "Macro F1:",
                round(
                    f1_score(
                        y_test,
                        predictions,
                        average="macro"
                    ),
                    4
                )
            )
            print(
                "ROC-AUC:",
                round(roc_auc_score(y_test, probabilities), 4)
            )

            print("\nConfusion matrix:")
            print(
                confusion_matrix(
                    y_test,
                    predictions,
                    labels=[0, 1]
                )
            )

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
                "artifacts/best_model.pkl"
            )

            logging.info("Tuning completed successfully")

            print("\nTuned model saved to artifacts/best_model.pkl")

            return best_model, search.best_params_, search.best_score_

        except Exception as e:
            raise CustomException(e, sys)
