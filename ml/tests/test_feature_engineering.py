import pytest
from unittest.mock import patch
import pandas as pd
import scipy.sparse as sp
from src.feature_engineering import BoWExtractor, TfidfExtractor

@pytest.fixture
def sample_data():
    return pd.Series([
        "this is the first document",
        "this document is the second document",
        "and this is the third one",
        "is this the first document"
    ])

@pytest.fixture(autouse=True)
def mock_feature_params():
    with patch("src.feature_engineering.FEATURE_PARAMS", {
        "max_features": 100,
        "ngram_range": (1, 1),
        "min_df": 1,
        "max_df": 1.0
    }):
        yield

def test_bow_extractor(sample_data):
    extractor = BoWExtractor()
    matrix, stats = extractor.fit_transform(sample_data)
    
    # Assertions
    assert isinstance(matrix, sp.csr_matrix), "Should return a CSR sparse matrix"
    assert matrix.shape[0] == 4, "Should have 4 rows"
    assert stats["vocabulary_size"] > 0, "Vocabulary size should be greater than 0"
    assert extractor.is_fitted, "Extractor should be marked as fitted"

def test_tfidf_extractor(sample_data):
    extractor = TfidfExtractor()
    matrix, stats = extractor.fit_transform(sample_data)
    
    # Assertions
    assert isinstance(matrix, sp.csr_matrix), "Should return a CSR sparse matrix"
    assert matrix.shape[0] == 4, "Should have 4 rows"
    assert stats["vocabulary_size"] > 0, "Vocabulary size should be greater than 0"
    assert extractor.is_fitted, "Extractor should be marked as fitted"
    
def test_transform_unfitted():
    extractor = BoWExtractor()
    with pytest.raises(ValueError, match="must be fitted before calling transform"):
        extractor.transform(pd.Series(["test"]))
