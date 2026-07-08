import pytest
from src.config import (
    BASE_DIR, DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, 
    OUTPUTS_DIR, LOGS_DIR, METRICS_DIR, REPORTS_DIR, FIGURES_DIR, EXPERIMENTS_DIR,
    RAW_FAKE_DATA, RAW_TRUE_DATA, PROCESSED_DATA_FILE, TRACKING_FILE,
    TEXT_COL, LABEL_COL, RANDOM_SEED, FEATURE_PARAMS, PARAM_GRIDS
)

def test_directories_exist():
    """Verify that the required directories are created by config.py"""
    assert PROCESSED_DATA_DIR.exists(), "Processed data directory should exist"
    assert MODELS_DIR.exists(), "Models directory should exist"
    assert OUTPUTS_DIR.exists(), "Outputs directory should exist"
    assert LOGS_DIR.exists(), "Logs directory should exist"
    assert METRICS_DIR.exists(), "Metrics directory should exist"
    assert REPORTS_DIR.exists(), "Reports directory should exist"
    assert FIGURES_DIR.exists(), "Figures directory should exist"
    assert EXPERIMENTS_DIR.exists(), "Experiments directory should exist"

def test_config_constants():
    """Verify that configuration constants have expected values"""
    assert TEXT_COL == "text", "TEXT_COL should be 'text'"
    assert LABEL_COL == "label", "LABEL_COL should be 'label'"
    assert RANDOM_SEED == 42, "RANDOM_SEED should be 42"
    assert FEATURE_PARAMS["max_features"] == 5000, "max_features should be 5000"
    assert "logistic_regression" in PARAM_GRIDS, "logistic_regression should be in PARAM_GRIDS"
