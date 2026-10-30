
from src.components.model_tuning import ModelTuning

if __name__ == "__main__":
    tuner = ModelTuning()
    best_model, best_params, cv_score = (
        tuner.initiate_model_tuning()
    )
