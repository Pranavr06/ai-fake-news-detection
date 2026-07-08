import os
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

from src.config import PARAM_GRIDS, RANDOM_SEED
from src.logger import get_logger

logger = get_logger(__name__)

class BaseModel(ABC):
    """
    Abstract base class for all machine learning models.
    Ensures every model adheres to the same interface.
    """
    
    def __init__(self, name: str):
        self.name = name
        self.model = None
        self.param_grid = PARAM_GRIDS.get(self.name, {})
        
    @abstractmethod
    def _initialize_model(self) -> Any:
        """Initialize and return the underlying scikit-learn estimator."""
        pass
        
    def get_estimator(self) -> Any:
        """Returns the base estimator for hyperparameter tuning or training."""
        if self.model is None:
            self.model = self._initialize_model()
        return self.model
        
    def get_param_grid(self) -> Dict[str, list]:
        """Returns the hyperparameter grid for tuning."""
        return self.param_grid


class LogisticRegressionModel(BaseModel):
    def __init__(self):
        super().__init__(name="logistic_regression")
        
    def _initialize_model(self) -> LogisticRegression:
        return LogisticRegression(random_state=RANDOM_SEED)


class KNNModel(BaseModel):
    def __init__(self):
        super().__init__(name="knn")
        
    def _initialize_model(self) -> KNeighborsClassifier:
        return KNeighborsClassifier()


class RandomForestModel(BaseModel):
    def __init__(self):
        super().__init__(name="random_forest")
        
    def _initialize_model(self) -> RandomForestClassifier:
        return RandomForestClassifier(random_state=RANDOM_SEED)


class MLPModel(BaseModel):
    def __init__(self):
        super().__init__(name="mlp")
        
    def _initialize_model(self) -> MLPClassifier:
        return MLPClassifier(random_state=RANDOM_SEED)

