
from src.components.model_trainer import ModelTrainer

if __name__ == "__main__":
    trainer = ModelTrainer()
    best_model, results, test_metrics = trainer.initiate_model_training()
