
import os
import sys
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from src.logger import logging
from src.exception import CustomException


class DataTransformation:
    def __init__(self):
        self.preprocessor_path = os.path.join(
            "artifacts", "preprocessor.pkl"
        )

    def get_data_transformer_object(self, train_df):
        try:
            logging.info("Creating the data transformation pipeline")

            # Remove the target and ID from the input features
            X = train_df.drop(
                columns=["loan_status", "loan_id"],
                errors="ignore"
            )

            # Identify numerical and categorical columns automatically
            numerical_columns = X.select_dtypes(
                include=["number"]
            ).columns.tolist()

            categorical_columns = X.select_dtypes(
                exclude=["number"]
            ).columns.tolist()

            logging.info(
                f"Numerical columns: {numerical_columns}"
            )
            logging.info(
                f"Categorical columns: {categorical_columns}"
            )

            # Pipeline for numerical features
            numerical_pipeline = Pipeline(
                steps=[
                    (
                        "imputer",
                        SimpleImputer(strategy="median")
                    ),
                    (
                        "scaler",
                        StandardScaler()
                    )
                ]
            )

            # Pipeline for categorical features
            categorical_pipeline = Pipeline(
                steps=[
                    (
                        "imputer",
                        SimpleImputer(strategy="most_frequent")
                    ),
                    (
                        "encoder",
                        OneHotEncoder(handle_unknown="ignore")
                    )
                ]
            )

            # Apply the appropriate pipeline to each column type
            preprocessor = ColumnTransformer(
                transformers=[
                    (
                        "num",
                        numerical_pipeline,
                        numerical_columns
                    ),
                    (
                        "cat",
                        categorical_pipeline,
                        categorical_columns
                    )
                ]
            )

            return preprocessor

        except Exception as e:
            raise CustomException(e, sys)

    def initiate_data_transformation(self):
        try:
            logging.info("Starting data transformation")

            # Load the training and testing datasets
            train_df = pd.read_csv("artifacts/train.csv")
            test_df = pd.read_csv("artifacts/test.csv")

            # Clean column names and text values
            for df in [train_df, test_df]:
                df.columns = df.columns.str.strip()

                for column in df.select_dtypes(
                    include=["object"]
                ).columns:
                    df[column] = df[column].str.strip()

            # Separate input features and target
            X_train = train_df.drop(
                columns=["loan_status", "loan_id"]
            )
            X_test = test_df.drop(
                columns=["loan_status", "loan_id"]
            )

            # Convert the target labels into numbers
            target_mapping = {
                "Approved": 1,
                "Rejected": 0
            }

            y_train = train_df["loan_status"].map(
                target_mapping
            )
            y_test = test_df["loan_status"].map(
                target_mapping
            )

            # Check that all target values were mapped
            if y_train.isna().any() or y_test.isna().any():
                raise ValueError(
                    "Unexpected values found in loan_status"
                )

            # Create the preprocessing object using training data
            preprocessor = self.get_data_transformer_object(
                train_df
            )

            # Learn preprocessing rules from training data only
            X_train_transformed = preprocessor.fit_transform(
                X_train
            )

            # Apply the learned rules to testing data
            X_test_transformed = preprocessor.transform(
                X_test
            )

            # Save the fitted preprocessing object
            os.makedirs("artifacts", exist_ok=True)

            joblib.dump(
                preprocessor,
                self.preprocessor_path
            )

            logging.info(
                "Data transformation completed successfully"
            )

            return (
                X_train_transformed,
                X_test_transformed,
                y_train,
                y_test,
                preprocessor
            )

        except Exception as e:
            raise CustomException(e, sys)
