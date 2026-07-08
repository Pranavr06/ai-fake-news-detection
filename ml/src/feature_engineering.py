"""
Feature Engineering module for AI Fake News Detection pipeline.
Provides extensible classes for text vectorization (BoW, TF-IDF).
"""

import time
import sys
import joblib
from abc import ABC, abstractmethod
from typing import Tuple, Dict, Any
import scipy.sparse as sp
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from src.logger import get_logger
from src.config import FEATURE_PARAMS, MODELS_DIR

logger = get_logger(__name__)

class BaseTextExtractor(ABC):
    """Abstract base class for all text feature extractors."""
    
    def __init__(self, name: str):
        self.name = name
        self.vectorizer = None
        self.is_fitted = False
        
    @abstractmethod
    def _initialize_vectorizer(self) -> Any:
        """Initializes and returns the specific vectorizer."""
        pass
        
    def fit_transform(self, text_series: pd.Series) -> Tuple[sp.csr_matrix, Dict[str, Any]]:
        """Fits the vectorizer on the text and transforms it into a matrix."""
        logger.info(f"[{self.name}] Initializing vectorizer with params: {FEATURE_PARAMS}")
        self.vectorizer = self._initialize_vectorizer()
        
        logger.info(f"[{self.name}] Fitting and transforming text data...")
        start_time = time.time()
        
        # Fill any NaNs that might have slipped through
        clean_text = text_series.fillna("")
        
        feature_matrix = self.vectorizer.fit_transform(clean_text)
        transform_time = time.time() - start_time
        self.is_fitted = True
        
        stats = self._generate_stats(feature_matrix, transform_time)
        return feature_matrix, stats
        
    def transform(self, text_series: pd.Series) -> sp.csr_matrix:
        """Transforms new text using the fitted vectorizer."""
        if not self.is_fitted or self.vectorizer is None:
            raise ValueError("Vectorizer must be fitted before calling transform().")
            
        clean_text = text_series.fillna("")
        return self.vectorizer.transform(clean_text)
        
    def save(self) -> None:
        """Saves the fitted vectorizer to the models directory."""
        if not self.is_fitted:
            raise ValueError("Cannot save an unfitted vectorizer.")
            
        save_path = MODELS_DIR / f"{self.name}_vectorizer.joblib"
        joblib.dump(self.vectorizer, save_path)
        logger.info(f"[{self.name}] Vectorizer saved to {save_path}")
        
    def load(self) -> None:
        """Loads a fitted vectorizer from the models directory."""
        load_path = MODELS_DIR / f"{self.name}_vectorizer.joblib"
        if not load_path.exists():
            raise FileNotFoundError(f"Vectorizer file not found at {load_path}")
            
        self.vectorizer = joblib.load(load_path)
        self.is_fitted = True
        logger.info(f"[{self.name}] Vectorizer loaded from {load_path}")

    def _generate_stats(self, feature_matrix: sp.csr_matrix, transform_time: float) -> Dict[str, Any]:
        """Generates statistics about the extracted features."""
        vocab_size = len(self.vectorizer.vocabulary_)
        dimensions = feature_matrix.shape
        
        # Sparsity = 1 - (non-zero elements / total elements)
        total_elements = dimensions[0] * dimensions[1]
        non_zero_elements = feature_matrix.nnz
        sparsity = 1.0 - (non_zero_elements / total_elements) if total_elements > 0 else 0
        
        # Memory usage in MB (data + indices + indptr for CSR matrix)
        memory_usage_mb = (feature_matrix.data.nbytes + 
                           feature_matrix.indices.nbytes + 
                           feature_matrix.indptr.nbytes) / (1024 * 1024)
                           
        stats = {
            "extractor": self.name,
            "vocabulary_size": vocab_size,
            "dimensions": dimensions,
            "sparsity": round(sparsity, 6),
            "memory_usage_mb": round(memory_usage_mb, 2),
            "transform_time_seconds": round(transform_time, 2)
        }
        
        logger.info(f"[{self.name}] Feature Extraction Stats: {stats}")
        return stats


class BoWExtractor(BaseTextExtractor):
    """Bag of Words (CountVectorizer) feature extractor."""
    
    def __init__(self):
        super().__init__(name="bow")
        
    def _initialize_vectorizer(self) -> CountVectorizer:
        return CountVectorizer(
            max_features=FEATURE_PARAMS.get("max_features"),
            ngram_range=FEATURE_PARAMS.get("ngram_range", (1, 1)),
            min_df=FEATURE_PARAMS.get("min_df", 1),
            max_df=FEATURE_PARAMS.get("max_df", 1.0)
        )


class TfidfExtractor(BaseTextExtractor):
    """TF-IDF feature extractor."""
    
    def __init__(self):
        super().__init__(name="tfidf")
        
    def _initialize_vectorizer(self) -> TfidfVectorizer:
        return TfidfVectorizer(
            max_features=FEATURE_PARAMS.get("max_features"),
            ngram_range=FEATURE_PARAMS.get("ngram_range", (1, 1)),
            min_df=FEATURE_PARAMS.get("min_df", 1),
            max_df=FEATURE_PARAMS.get("max_df", 1.0)
        )
