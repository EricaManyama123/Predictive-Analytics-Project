

from src.components.data_ingestion import DataIngestion

if __name__ == "__main__":
    ingestion = DataIngestion()
    train_path, test_path = ingestion.initiate_data_ingestion()

    print("Data ingestion completed successfully!")
    print("Training data saved at:", train_path)
    print("Testing data saved at:", test_path)
