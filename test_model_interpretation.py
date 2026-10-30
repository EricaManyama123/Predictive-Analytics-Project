
from src.components.model_interpretation import ModelInterpretation

if __name__ == "__main__":
    interpretation = ModelInterpretation()
    importance_df = interpretation.initiate_feature_importance()
