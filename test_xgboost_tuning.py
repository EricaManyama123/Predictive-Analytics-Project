
from src.components.xgboost_tuning import XGBoostTuning

if __name__ == "__main__":
    tuner = XGBoostTuning()

    best_model, best_params, cv_auc, test_auc = (
        tuner.initiate_tuning()
    )
