import os
import sys
import numpy as np
import scipy.sparse as sp
import joblib
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.preprocessing import clean_text
from src.config import PROCESSED_DATA_DIR, MODELS_DIR

def verify_phase4_artifacts():
    print("=== Phase 4 Artifact Verification ===")
    
    # 1. Reload Vectorizers
    try:
        print("Loading vectorizers...")
        bow_vectorizer = joblib.load(MODELS_DIR / "bow_vectorizer.joblib")
        tfidf_vectorizer = joblib.load(MODELS_DIR / "tfidf_vectorizer.joblib")
        print("Vectorizers loaded successfully!")
    except Exception as e:
        print(f"Error loading vectorizers: {e}")
        return
        
    # 2. Reload Sparse Matrices
    try:
        print("Loading sparse matrices...")
        bow_matrix = sp.load_npz(PROCESSED_DATA_DIR / "bow_matrix.npz")
        tfidf_matrix = sp.load_npz(PROCESSED_DATA_DIR / "tfidf_matrix.npz")
        print(f"BoW Matrix loaded: {bow_matrix.shape}")
        print(f"TF-IDF Matrix loaded: {tfidf_matrix.shape}")
    except Exception as e:
        print(f"Error loading matrices: {e}")
        return
        
    # 3. Transform new unseen text
    print("\n--- Transforming Unseen Text ---")
    sample_text = "Breaking News: The stock market hits an all-time high as technology companies announce record-breaking quarterly profits!"
    print(f"Original Text: {sample_text}")
    
    cleaned_sample = clean_text(sample_text)
    print(f"Cleaned Text: {cleaned_sample}")
    
    try:
        # Wrap in list because sklearn expects iterable of strings
        sample_bow = bow_vectorizer.transform([cleaned_sample])
        sample_tfidf = tfidf_vectorizer.transform([cleaned_sample])
        print(f"Successfully transformed unseen text.")
        print(f"Sample BoW shape: {sample_bow.shape}")
        print(f"Sample TF-IDF shape: {sample_tfidf.shape}")
    except Exception as e:
        print(f"Error transforming unseen text: {e}")
        return

    # 4. Sample Verification (Top terms)
    print("\n--- Top Weighted Terms for Sample ---")
    
    # Get feature names
    feature_names = np.array(tfidf_vectorizer.get_feature_names_out())
    
    # Get tfidf row (it's a 1xN matrix)
    row = sample_tfidf.toarray()[0]
    
    # Get top 5 indices by weight
    top_indices = row.argsort()[-5:][::-1]
    
    print("Top TF-IDF terms in sample:")
    for idx in top_indices:
        if row[idx] > 0:
            print(f"  - {feature_names[idx]}: {row[idx]:.4f}")
            
    print("\nVerification Complete.")

if __name__ == "__main__":
    verify_phase4_artifacts()
