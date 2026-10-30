
import joblib

preprocessor = joblib.load("artifacts/preprocessor.pkl")

print("Preprocessor loaded successfully.")
print("Object type:", type(preprocessor).__name__)
print("Transformer names:", preprocessor.named_transformers_.keys())
