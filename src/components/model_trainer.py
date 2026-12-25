
import os
import sys
import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

from xgboost import XGBClassifier

from src.components.data_transformation import DataTransformation
from src.logger import logging
from src.exception import CustomException


class ModelTrainer:

    def initiate_model_training(self):
        try:
            logging.info(
                "Starting model comparison and hyperparameter tuning"
            )

            # 1. Load cleaned datasets
            train_df = pd.read_csv("artifacts/train.csv")
            test_df = pd.read_csv("artifacts/test.csv")

            os.makedirs("artifacts", exist_ok=True)

            for df in [train_df, test_df]:
                df.columns = df.columns.str.strip()

                for column in df.select_dtypes(include=["object"]).columns:
                    df[column] = df[column].str.strip()

            # 2. Separate features and target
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

            # 3. Define cross-validation
            cv = StratifiedKFold(
                n_splits=5,
                shuffle=True,
                random_state=42
            )

            transformer = DataTransformation()

            def create_pipeline(classifier):
                return Pipeline(
                    steps=[
                        (
                            "preprocessor",
                            transformer.get_data_transformer_object(
                                train_df
                            )
                        ),
                        ("classifier", classifier)
                    ]
                )

            # 4. Logistic Regression baseline
            logging.info("Training Logistic Regression baseline")

            logistic_model = create_pipeline(
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced"
                )
            )

            logistic_cv_scores = cross_val_score(
                logistic_model,
                X_train,
                y_train,
                cv=cv,
                scoring="roc_auc",
                n_jobs=-1
            )

            logistic_model.fit(X_train, y_train)

            results = {
                "Logistic Regression": {
                    "CV ROC-AUC": logistic_cv_scores.mean()
                }
            }

            fitted_models = {
                "Logistic Regression": logistic_model
            }

            print("\nLogistic Regression")
            print(
                "Mean CV ROC-AUC:",
                round(logistic_cv_scores.mean(), 6)
            )
            print(
                "CV standard deviation:",
                round(logistic_cv_scores.std(), 6)
            )

            # 5. Random Forest tuning
            logging.info("Starting Random Forest tuning")

            rf_pipeline = create_pipeline(
                RandomForestClassifier(
                    random_state=42,
                    class_weight="balanced",
                    n_jobs=1
                )
            )

            rf_param_grid = {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [None, 15],
                "classifier__min_samples_split": [2, 5],
                "classifier__min_samples_leaf": [1, 2]
            }

            rf_search = GridSearchCV(
                estimator=rf_pipeline,
                param_grid=rf_param_grid,
                scoring="roc_auc",
                cv=cv,
                n_jobs=-1,
                verbose=1,
                refit=True
            )

            rf_search.fit(X_train, y_train)

            results["Random Forest"] = {
                "CV ROC-AUC": rf_search.best_score_
            }

            fitted_models["Random Forest"] = rf_search.best_estimator_

            print("\nRandom Forest")
            print("Best parameters:", rf_search.best_params_)
            print(
                "Mean CV ROC-AUC:",
                round(rf_search.best_score_, 6)
            )

            # 6. XGBoost tuning with CIBIL monotonic constraint
            logging.info("Starting XGBoost tuning")

            # Create the XGBoost preprocessor
            xgb_preprocessor = (
                transformer.get_data_transformer_object(train_df)
            )

            # Fit preprocessor to identify transformed feature names
            xgb_preprocessor.fit(X_train, y_train)

            # Get transformed feature names
            feature_names = xgb_preprocessor.get_feature_names_out()

            # Require CIBIL to have a positive relationship
            # with approval probability
            monotonic_constraints = tuple(
                1 if "cibil_score" in name.lower() else 0
                for name in feature_names
            )

            print("\nXGBoost monotonic constraints:")

            for name, constraint in zip(
                feature_names,
                monotonic_constraints
            ):
                print(f"{name}: {constraint}")

            xgb_pipeline = Pipeline(
                steps=[
                    ("preprocessor", xgb_preprocessor),
                    (
                        "classifier",
                        XGBClassifier(
                            eval_metric="logloss",
                            random_state=42,
                            n_jobs=1,
                            monotone_constraints=monotonic_constraints
                        )
                    )
                ]
            )

            # Hyperparameter combinations to test
            xgb_param_grid = {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [3, 5],
                "classifier__learning_rate": [0.05, 0.1]
            }

            # GridSearchCV tests all 8 combinations
            # using 5-fold cross-validation
            xgb_search = GridSearchCV(
                estimator=xgb_pipeline,
                param_grid=xgb_param_grid,
                scoring="roc_auc",
                cv=cv,
                n_jobs=-1,
                verbose=1,
                refit=True
            )

            xgb_search.fit(X_train, y_train)

            # 6A. SAVE ALL XGBOOST TUNING RESULTS
            xgb_tuning_results = pd.DataFrame(
                xgb_search.cv_results_
            )

            xgb_tuning_results = xgb_tuning_results[
                [
                    "param_classifier__learning_rate",
                    "param_classifier__max_depth",
                    "param_classifier__n_estimators",
                    "mean_test_score",
                    "std_test_score",
                    "rank_test_score"
                ]
            ]

            xgb_tuning_results = xgb_tuning_results.sort_values(
                by="rank_test_score"
            )

            xgb_tuning_results = xgb_tuning_results.rename(
                columns={
                    "param_classifier__learning_rate": "Learning Rate",
                    "param_classifier__max_depth": "Max Depth",
                    "param_classifier__n_estimators": "N Estimators",
                    "mean_test_score": "Mean CV ROC-AUC",
                    "std_test_score": "CV Standard Deviation",
                    "rank_test_score": "Rank"
                }
            )

            # Save the complete tuning results
            xgb_tuning_results.to_csv(
                "artifacts/xgboost_tuning_results.csv",
                index=False
            )

            print("\n" + "=" * 65)
            print("XGBOOST HYPERPARAMETER TUNING RESULTS")
            print("=" * 65)

            print(
                xgb_tuning_results.to_string(index=False)
            )

            # Display the best configuration
            print("\nBEST XGBOOST PARAMETERS:")
            print(xgb_search.best_params_)

            print(
                "\nBEST XGBOOST MEAN CV ROC-AUC:",
                round(xgb_search.best_score_, 6)
            )

            print(
                "\nAll tuning results saved to: "
                "artifacts/xgboost_tuning_results.csv"
            )

            # 6B. Store selected XGBoost model
            results["XGBoost"] = {
                "CV ROC-AUC": xgb_search.best_score_
            }

            fitted_models["XGBoost"] = xgb_search.best_estimator_

            # 7. Compare models using cross-validation only
            comparison = pd.DataFrame(results).T

            comparison = comparison.sort_values(
                by="CV ROC-AUC",
                ascending=False
            )

            print("\n" + "=" * 55)
            print("MODEL COMPARISON - CROSS-VALIDATION")
            print("=" * 55)

            print(comparison)

            comparison.to_csv(
                "artifacts/model_comparison_cv.csv"
            )

            # 8. Select best model without using test results
            best_model_name = comparison.index[0]
            best_model = fitted_models[best_model_name]

            print("\nSelected model:", best_model_name)

            # 9. Final evaluation on untouched test set
            predictions = best_model.predict(X_test)

            probabilities = best_model.predict_proba(X_test)[:, 1]

            test_metrics = {
                "Accuracy": accuracy_score(y_test, predictions),

                "Precision": precision_score(
                    y_test,
                    predictions,
                    zero_division=0
                ),

                "Recall": recall_score(
                    y_test,
                    predictions,
                    zero_division=0
                ),

                "F1 Score": f1_score(
                    y_test,
                    predictions,
                    zero_division=0
                ),

                "ROC-AUC": roc_auc_score(
                    y_test,
                    probabilities
                )
            }

            print("\n" + "=" * 55)
            print("FINAL HELD-OUT TEST RESULTS")
            print("=" * 55)

            for metric, value in test_metrics.items():
                print(f"{metric}: {value:.6f}")

            print("\nConfusion Matrix:")

            print(
                confusion_matrix(
                    y_test,
                    predictions,
                    labels=[0, 1]
                )
            )

            print("\nClassification Report:")

            print(
                classification_report(
                    y_test,
                    predictions,
                    labels=[0, 1],
                    target_names=["Rejected", "Approved"],
                    zero_division=0
                )
            )

            # 10. Save the winning complete pipeline
            joblib.dump(
                best_model,
                "artifacts/model.pkl"
            )

            # Save the winning model's preprocessor separately
            joblib.dump(
                best_model.named_steps["preprocessor"],
                "artifacts/preprocessor.pkl"
            )

            print("\nWinning model:", best_model_name)
            print("Final model saved to artifacts/model.pkl")
            print("Preprocessor saved to artifacts/preprocessor.pkl")

            logging.info(
                f"Training completed. Selected model: {best_model_name}"
            )

            return best_model, results, test_metrics

        except Exception as e:
            raise CustomException(e, sys)
