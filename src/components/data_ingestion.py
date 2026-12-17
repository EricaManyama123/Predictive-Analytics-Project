
import os
import sys
import pandas as pd
from sklearn.model_selection import train_test_split

from src.logger import logging
from src.exception import CustomException


def load_raw_data(path: str) -> pd.DataFrame:
    try:
        logging.info(
            "Starting data ingestion for loan approval prediction dataset"
        )

        df = pd.read_csv(path)
        df.columns = df.columns.str.strip()

        logging.info(
            f"Loaded {df.shape[0]} rows and {df.shape[1]} columns"
        )

        return df

    except Exception as e:
        raise CustomException(e, sys)


class DataIngestion:
    def __init__(self):
        self.raw_data_path = os.path.join("artifacts", "raw.csv")
        self.train_data_path = os.path.join("artifacts", "train.csv")
        self.test_data_path = os.path.join("artifacts", "test.csv")

    def initiate_data_ingestion(self):
        try:
            logging.info("Starting the complete data ingestion process")

            df = load_raw_data("data/loan_approval_dataset.xls")

            os.makedirs("artifacts", exist_ok=True)

            # Save the original dataset before cleaning
            df.to_csv(self.raw_data_path, index=False)

            # Clean invalid negative residential asset values
            df["residential_assets_value"] = pd.to_numeric(
                df["residential_assets_value"],
                errors="coerce"
            )

            negative_count = (
                df["residential_assets_value"] < 0
            ).sum()

            df.loc[
                df["residential_assets_value"] < 0,
                "residential_assets_value"
            ] = float("nan")

            logging.info(
                f"Converted {negative_count} negative residential "
                "asset values into missing values"
            )

            logging.info(
                "Missing residential asset values will be handled "
                "by median imputation during preprocessing"
            )

            # Split the cleaned data into training and testing sets
            logging.info("Splitting data into training and testing sets")

            train_set, test_set = train_test_split(
                df,
                test_size=0.2,
                random_state=42,
                stratify=df["loan_status"].str.strip()
            )

            # Save cleaned training and testing datasets
            train_set.to_csv(self.train_data_path, index=False)
            test_set.to_csv(self.test_data_path, index=False)

            logging.info("Data ingestion completed successfully")

            return self.train_data_path, self.test_data_path

        except Exception as e:
            raise CustomException(e, sys)
