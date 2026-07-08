import time
import os
import csv
from datetime import datetime
import joblib
import pandas as pd
import scipy.sparse as sp
from typing import Dict, Any, Tuple

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

from src.models import BaseModel
from src.config import RANDOM_SEED, TRACKING_FILE, MODELS_DIR
from src.logger import get_logger

logger = get_logger(__name__)

class ModelEvaluator:
    """
    A generic training framework that handles identical conditions 
    (Train/Test split, seeds, metrics) for all models.
    """
    
    def __init__(self, X: sp.csr_matrix, y: pd.Series, feature_representation: str, test_size: float = 0.2):
        self.feature_representation = feature_representation
        logger.info(f"Initializing ModelEvaluator with {feature_representation} representations...")
        
        # Single reproducible train/test split for identical conditions
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=RANDOM_SEED, stratify=y
        )
        
        self._ensure_tracking_file()
        
    def _ensure_tracking_file(self):
        """Ensures the tracking CSV exists with headers."""
        if not TRACKING_FILE.exists():
            with open(TRACKING_FILE, mode='w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([
                    "Timestamp", "Model Name", "Feature Representation", 
                    "Best Hyperparameters", "Accuracy", "Precision", "Recall", 
                    "F1 Score", "ROC-AUC", "Confusion Matrix", "Training Time (s)", 
                    "Prediction Time (s)", "Model Size (MB)", "Storage Path"
                ])

    def train_and_evaluate(self, model_interface: BaseModel) -> Dict[str, Any]:
        """Trains the model with GridSearch, evaluates it, and logs the experiment."""
        model_name = model_interface.name
        logger.info(f"--- Starting Experiment: {model_name} with {self.feature_representation} ---")
        
        estimator = model_interface.get_estimator()
        param_grid = model_interface.get_param_grid()
        
        # Hyperparameter Tuning
        grid_search = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            cv=3,
            scoring='f1',
            n_jobs=1,
            verbose=1
        )
        
        # Train Model
        start_time = time.time()
        logger.info(f"[{model_name}] Training with GridSearchCV...")
        grid_search.fit(self.X_train, self.y_train)
        training_time = time.time() - start_time
        
        best_model = grid_search.best_estimator_
        best_params = grid_search.best_params_
        logger.info(f"[{model_name}] Best params found: {best_params} in {training_time:.2f}s")
        
        # Predictions
        start_time = time.time()
        y_pred = best_model.predict(self.X_test)
        
        # For ROC AUC, we need predict_proba
        try:
            y_pred_proba = best_model.predict_proba(self.X_test)[:, 1]
            roc_auc = roc_auc_score(self.y_test, y_pred_proba)
        except AttributeError:
            roc_auc = None  # Some models might not support predict_proba natively without flag
            
        prediction_time = time.time() - start_time
        
        # Calculate Metrics
        metrics = {
            "accuracy": accuracy_score(self.y_test, y_pred),
            "precision": precision_score(self.y_test, y_pred),
            "recall": recall_score(self.y_test, y_pred),
            "f1": f1_score(self.y_test, y_pred),
            "roc_auc": roc_auc,
            "confusion_matrix": confusion_matrix(self.y_test, y_pred).tolist()
        }
        
        logger.info(f"[{model_name}] Evaluation Metrics: {metrics}")
        
        # Save Model
        storage_path = MODELS_DIR / f"{model_name}_{self.feature_representation}_best.joblib"
        joblib.dump(best_model, storage_path)
        
        model_size_mb = os.path.getsize(storage_path) / (1024 * 1024)
        
        # Record Experiment
        self._record_experiment(
            model_name=model_name,
            best_params=best_params,
            metrics=metrics,
            training_time=training_time,
            prediction_time=prediction_time,
            model_size_mb=model_size_mb,
            storage_path=str(storage_path)
        )
        
        return {
            "model_name": model_name,
            "feature_representation": self.feature_representation,
            "best_params": best_params,
            "metrics": metrics,
            "training_time": training_time,
            "prediction_time": prediction_time
        }
        
    def _record_experiment(self, model_name: str, best_params: dict, metrics: dict, 
                           training_time: float, prediction_time: float, 
                           model_size_mb: float, storage_path: str):
        """Appends the experiment results to the central tracking CSV."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        row = [
            timestamp,
            model_name,
            self.feature_representation,
            str(best_params),
            round(metrics["accuracy"], 4),
            round(metrics["precision"], 4),
            round(metrics["recall"], 4),
            round(metrics["f1"], 4),
            round(metrics["roc_auc"], 4) if metrics["roc_auc"] else "N/A",
            str(metrics["confusion_matrix"]),
            round(training_time, 2),
            round(prediction_time, 4),
            round(model_size_mb, 2),
            storage_path
        ]
        
        with open(TRACKING_FILE, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(row)
        logger.info(f"[{model_name}] Experiment recorded to {TRACKING_FILE}")
