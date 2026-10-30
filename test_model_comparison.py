
from src.components.model_comparison import ModelComparison

if __name__ == "__main__":
    comparison = ModelComparison()

    candidates, results_df, best_name = (
        comparison.initiate_model_comparison()
    )
