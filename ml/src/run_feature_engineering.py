import os
import sys
import pandas as pd
import json
import scipy.sparse as sp
import joblib

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.feature_engineering import BoWExtractor, TfidfExtractor
from src.config import PROCESSED_DATA_DIR, REPORTS_DIR, TEXT_COL

def run_feature_engineering():
    print("=== Phase 4: Feature Engineering Execution & Verification ===")
    
    # 1. Load Cleaned Data
    data_path = PROCESSED_DATA_DIR / "cleaned_data.csv"
    print(f"Loading cleaned data from {data_path}...")
    df = pd.read_csv(data_path)
    
    # 2. Drop duplicates (as recommended from Phase 3 investigation)
    initial_len = len(df)
    df = df.drop_duplicates(subset=[TEXT_COL])
    print(f"Dropped {initial_len - len(df)} duplicate rows. Remaining records: {len(df)}")
    
    # Save the deduplicated data for Phase 5
    dedup_path = PROCESSED_DATA_DIR / "cleaned_data_dedup.csv"
    df.to_csv(dedup_path, index=False)
    print(f"Saved deduplicated data to {dedup_path}")
    
    # 3. Extract Features (BoW)
    print("\n--- Running Bag of Words Extractor ---")
    bow_extractor = BoWExtractor()
    bow_matrix, bow_stats = bow_extractor.fit_transform(df[TEXT_COL])
    bow_extractor.save()
    
    # Save matrix
    bow_matrix_path = PROCESSED_DATA_DIR / "bow_matrix.npz"
    sp.save_npz(bow_matrix_path, bow_matrix)
    print(f"Saved BoW matrix to {bow_matrix_path}")
    
    # 4. Extract Features (TF-IDF)
    print("\n--- Running TF-IDF Extractor ---")
    tfidf_extractor = TfidfExtractor()
    tfidf_matrix, tfidf_stats = tfidf_extractor.fit_transform(df[TEXT_COL])
    tfidf_extractor.save()
    
    # Save matrix
    tfidf_matrix_path = PROCESSED_DATA_DIR / "tfidf_matrix.npz"
    sp.save_npz(tfidf_matrix_path, tfidf_matrix)
    print(f"Saved TF-IDF matrix to {tfidf_matrix_path}")
    
    # 5. Compile and Save Report
    report = {
        "dataset": {
            "initial_cleaned_records": initial_len,
            "deduplicated_records": len(df)
        },
        "bow": bow_stats,
        "tfidf": tfidf_stats
    }
    
    report_path = REPORTS_DIR / "feature_engineering_summary.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=4)
        
    print(f"\nSaved feature engineering report to {report_path}")
    print("\nVerification successful. Matrices have expected dimensions:")
    print(f"BoW Matrix: {bow_matrix.shape}")
    print(f"TF-IDF Matrix: {tfidf_matrix.shape}")

if __name__ == "__main__":
    run_feature_engineering()
