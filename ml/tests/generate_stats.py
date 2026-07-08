"""
Script to run the data loader and preprocessing on the real dataset,
generate detailed statistics, save them to a JSON file, and sample
records for manual inspection.
"""

import time
import os
import sys
import json
from collections import Counter
import pandas as pd

# Add the project root to sys.path so we can import src
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_loader import load_and_merge_data, save_processed_data
from src.preprocessing import preprocess_dataframe, clean_text
from src.config import TEXT_COL, LABEL_COL, REPORTS_DIR

def calculate_vocab_size(df: pd.DataFrame, text_col: str) -> int:
    vocab = set()
    for text in df[text_col].dropna():
        vocab.update(text.split())
    return len(vocab)

def calculate_avg_length(df: pd.DataFrame, text_col: str) -> float:
    lengths = df[text_col].dropna().apply(lambda x: len(str(x).split()))
    return float(lengths.mean()) if not lengths.empty else 0.0

def main():
    print("=== Starting Data Processing Pipeline & Verification ===")
    
    stats = {}
    
    start_time = time.time()
    
    # 1. Load and merge
    print("\n[1/4] Loading and merging datasets...")
    df = load_and_merge_data()
    
    initial_len = len(df)
    stats['total_articles'] = initial_len
    stats['total_fake_articles'] = int((df[LABEL_COL] == 0).sum())
    stats['total_real_articles'] = int((df[LABEL_COL] == 1).sum())
    
    stats['missing_values_before'] = int(df.isnull().sum().sum())
    stats['duplicate_rows_before'] = int(df.duplicated(subset=[TEXT_COL]).sum())
    
    stats['avg_article_length_before'] = calculate_avg_length(df, TEXT_COL)
    
    # Let's save a few samples to compare before and after
    print("\n[2/4] Sampling records for manual inspection (Before vs After)...")
    sample_df = df.sample(5, random_state=42).copy()
    
    print("\n--- Manual Inspection Samples ---")
    for idx, row in sample_df.iterrows():
        print(f"\n[Original] Label {row[LABEL_COL]}: {row[TEXT_COL][:200]}...")
        cleaned = clean_text(row[TEXT_COL])
        print(f"[Cleaned]  Label {row[LABEL_COL]}: {cleaned[:200]}...")
    
    # 2. Preprocess
    print("\n[3/4] Cleaning text data (This will take a few minutes)...")
    clean_start = time.time()
    
    # Drop na to avoid issues during cleaning
    df = df.dropna(subset=[TEXT_COL])
    
    df_clean = preprocess_dataframe(df, TEXT_COL)
    clean_end = time.time()
    
    stats['preprocessing_execution_time_seconds'] = round(clean_end - clean_start, 2)
    
    # Post-cleaning stats
    stats['total_articles_after_cleaning'] = len(df_clean)
    stats['records_skipped_or_dropped'] = initial_len - len(df_clean)
    
    stats['missing_values_after'] = int(df_clean.isnull().sum().sum())
    stats['duplicate_rows_after'] = int(df_clean.duplicated(subset=[TEXT_COL]).sum())
    stats['avg_article_length_after'] = calculate_avg_length(df_clean, TEXT_COL)
    
    print("Calculating vocabulary size...")
    stats['vocabulary_size_after'] = calculate_vocab_size(df_clean, TEXT_COL)
    
    # 3. Save processed data
    print("\n[4/4] Saving outputs...")
    save_processed_data(df_clean)
    
    # 4. Save JSON summary
    summary_path = REPORTS_DIR / "data_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(stats, f, indent=4)
        
    print(f"\nSummary statistics saved to {summary_path}")
    print("\n=== Statistics Overview ===")
    for k, v in stats.items():
        print(f"{k}: {v}")
    
if __name__ == "__main__":
    main()
