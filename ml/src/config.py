"""
Configuration module for the AI Fake News Detection pipeline.
Centralizes all hardcoded values, paths, and hyperparameters to ensure reproducibility.
"""

import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
LOGS_DIR = BASE_DIR / "logs"

# Ensure output directories exist
for d in [PROCESSED_DATA_DIR, MODELS_DIR, OUTPUTS_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)
    
# Output subdirectories
METRICS_DIR = OUTPUTS_DIR / "metrics"
REPORTS_DIR = OUTPUTS_DIR / "reports"
FIGURES_DIR = OUTPUTS_DIR / "figures"
EXPERIMENTS_DIR = OUTPUTS_DIR / "experiments"

for d in [METRICS_DIR, REPORTS_DIR, FIGURES_DIR, EXPERIMENTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# File names
RAW_FAKE_DATA = RAW_DATA_DIR / "Fake.csv"
RAW_TRUE_DATA = RAW_DATA_DIR / "True.csv"
PROCESSED_DATA_FILE = PROCESSED_DATA_DIR / "cleaned_data.csv"
TRACKING_FILE = EXPERIMENTS_DIR / "tracking.csv"

# Column configuration
TEXT_COL = "text"
LABEL_COL = "label"

# Reproducibility
RANDOM_SEED = 42

# Feature Engineering configs
FEATURE_PARAMS = {
    "max_features": 5000,
    "ngram_range": (1, 2),
    "min_df": 5,
    "max_df": 0.8
}

# Hyperparameter search grids for Phase 5
PARAM_GRIDS = {
    "logistic_regression": {
        "C": [0.1, 1.0, 10.0],
        "max_iter": [500]
    },
    "knn": {},
    "random_forest": {
        "n_estimators": [50],
        "max_depth": [None, 10]
    },
    "mlp": {
        "hidden_layer_sizes": [(50,)],
        "alpha": [0.0001],
        "max_iter": [100]
    }
}

# --- Deployment Configuration ---
DEPLOYMENT_MODEL_NAME = "logistic_regression"
DEPLOYMENT_FEATURE_REP = "tfidf"

# New Directories
EXPERIMENTS_DIR = OUTPUTS_DIR / "experiments"
EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
TRACKING_FILE = EXPERIMENTS_DIR / "tracking.csv"
