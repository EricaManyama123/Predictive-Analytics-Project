

from src.components.data_transformation import DataTransformation

if __name__ == "__main__":
    transformation = DataTransformation()

    (
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor
    ) = transformation.initiate_data_transformation()

    print("\nData transformation completed successfully!")
    print("Training features shape:", X_train.shape)
    print("Testing features shape:", X_test.shape)
    print("Training target shape:", y_train.shape)
    print("Testing target shape:", y_test.shape)
    print("Preprocessor saved at: artifacts/preprocessor.pkl")
    print("Preprocessor type:", type(preprocessor).__name__)
