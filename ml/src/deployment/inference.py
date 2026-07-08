import os
import joblib
import numpy as np
import logging
from src.config import MODELS_DIR, DEPLOYMENT_MODEL_NAME, DEPLOYMENT_FEATURE_REP
from src.preprocessing import clean_text

logger = logging.getLogger(__name__)

class InferenceEngine:
    def __init__(self):
        """Loads the configured model and vectorizer once into memory."""
        self.model_name = DEPLOYMENT_MODEL_NAME
        self.feature_rep = DEPLOYMENT_FEATURE_REP
        self.model = None
        self.vectorizer = None
        self.feature_names = None
        self.is_loaded = False
        self._load_assets()
        
    def _load_assets(self):
        try:
            model_path = MODELS_DIR / f"{self.model_name}_{self.feature_rep}_best.joblib"
            vectorizer_path = MODELS_DIR / f"{self.feature_rep}_vectorizer.joblib"
            
            logger.info(f"Loading Model: {model_path}")
            self.model = joblib.load(model_path)
            
            logger.info(f"Loading Vectorizer: {vectorizer_path}")
            self.vectorizer = joblib.load(vectorizer_path)
            
            self.feature_names = self.vectorizer.get_feature_names_out()
            self.is_loaded = True
        except Exception as e:
            logger.error(f"Failed to load ML assets: {e}")
            raise e

    def _extract_explainability(self, sparse_vector):
        """
        Calculates feature importance for the specific input.
        If using Logistic Regression, computes: text_tfidf_weight * model_coefficient
        """
        explanation = []
        if not hasattr(self.model, 'coef_'):
            return explanation # Cannot explain without linear coefficients
            
        coefs = self.model.coef_[0]
        
        # Get the non-zero elements of the sparse vector
        nonzero_indices = sparse_vector.nonzero()[1]
        
        feature_contributions = []
        for idx in nonzero_indices:
            term = self.feature_names[idx]
            tfidf_weight = sparse_vector[0, idx]
            lr_weight = coefs[idx]
            contribution = tfidf_weight * lr_weight
            feature_contributions.append((term, contribution))
            
        # Sort by absolute contribution to find the most influential words
        feature_contributions.sort(key=lambda x: abs(x[1]), reverse=True)
        
        # Return the top 5 most influential words
        for term, contrib in feature_contributions[:5]:
            explanation.append(f"'{term}' (influence: {contrib:.2f})")
            
        return explanation

    def predict_text(self, text: str):
        """Core prediction function exposed for deployment (Terminal, FastAPI, Next.js)."""
        if not self.is_loaded:
            raise RuntimeError("Inference engine is not loaded.")
            
        cleaned = clean_text(text)
        if not cleaned:
            return {"prediction": "UNKNOWN", "confidence": 0.0, "top_keywords": []}
            
        # Transform using the saved vectorizer
        vector = self.vectorizer.transform([cleaned])
        
        # Predict
        prediction_val = self.model.predict(vector)[0]
        prediction_label = "REAL NEWS" if prediction_val == 1 else "FAKE NEWS"
        
        # Confidence
        confidence = 0.0
        if hasattr(self.model, 'predict_proba'):
            probs = self.model.predict_proba(vector)[0]
            confidence = max(probs)
            
        # Explainability
        top_keywords = self._extract_explainability(vector)
        
        return {
            "prediction": prediction_label,
            "confidence": confidence,
            "top_keywords": top_keywords,
            "model_used": f"{self.model_name} ({self.feature_rep})"
        }
        

