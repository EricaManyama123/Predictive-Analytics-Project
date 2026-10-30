
import joblib
import pandas as pd

from sklearn.metrics import confusion_matrix, classification_report

# Load the saved complete pipeline
model = joblib.load("artifacts/best_model.pkl")

# Load the test dataset
test_df = pd.read_csv("artifacts/test.csv")
test_df.columns = test_df.columns.str.strip()

for column in test_df.select_dtypes(include=["object"]).columns:
    test_df[column] = test_df[column].str.strip()

# Separate the features and actual loan outcomes
X_test = test_df.drop(columns=["loan_status", "loan_id"])
y_test = test_df["loan_status"].map({
    "Approved": 1,
    "Rejected": 0
})

# Generate predictions
y_pred = model.predict(X_test)

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred, labels=[0, 1]))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Rejected", "Approved"],
    zero_division=0
))
