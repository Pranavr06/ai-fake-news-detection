import os
import sys
import pandas as pd
import json

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_loader import load_and_merge_data
from src.preprocessing import clean_text
from src.config import TEXT_COL, LABEL_COL, REPORTS_DIR

def verify_phase3():
    print("=== Phase 3 Additional Verification ===")
    
    # Load raw data
    print("Loading merged raw data...")
    df_raw = load_and_merge_data()
    
    # Apply cleaning manually to track exactly what happens
    print("Cleaning text to identify dropped and duplicated rows...")
    df_raw['cleaned_text'] = df_raw[TEXT_COL].apply(clean_text)
    
    # 1. Save dropped rows
    dropped_mask = df_raw['cleaned_text'] == ""
    df_dropped = df_raw[dropped_mask].copy()
    df_dropped['reason_for_removal'] = "Text became empty after removing punctuation, URLs, and stopwords."
    
    dropped_path = REPORTS_DIR / "dropped_rows.csv"
    df_dropped.to_csv(dropped_path, index=False)
    print(f"Saved {len(df_dropped)} dropped rows to {dropped_path}")
    
    # 2. Investigate duplicates
    # Find rows that are NOT duplicates in raw text, but ARE duplicates in cleaned text
    # We want to see examples where raw text was different.
    
    df_valid = df_raw[~dropped_mask].copy()
    
    # Get duplicates in raw
    raw_dups = df_valid.duplicated(subset=[TEXT_COL], keep=False)
    # Get duplicates in cleaned
    clean_dups = df_valid.duplicated(subset=['cleaned_text'], keep=False)
    
    # Newly created duplicates: Not a duplicate in raw, but is a duplicate in cleaned
    # Actually, if A and B are different in raw but same in cleaned, both become duplicates.
    new_dups_mask = (~raw_dups) & clean_dups
    new_dups = df_valid[new_dups_mask]
    
    print(f"\nFound {len(new_dups)} rows that became duplicates purely due to preprocessing.")
    
    # Let's get a few groups of identical cleaned texts to show exactly how they differed originally
    if not new_dups.empty:
        # Group by the cleaned text
        grouped = new_dups.groupby('cleaned_text')
        
        report_lines = []
        report_lines.append("=== Duplicate Rows Investigation Report ===\n")
        report_lines.append("The following examples show articles that were slightly different in the raw data ")
        report_lines.append("but became identical after preprocessing (e.g., due to punctuation, casing, or stopword removal).\n")
        
        count = 0
        for cleaned_text, group in grouped:
            if len(group) > 1 and count < 10:
                report_lines.append(f"--- Group {count + 1} ---")
                report_lines.append(f"CLEANED TEXT: {cleaned_text[:200]}...\n")
                
                for idx, row in group.iterrows():
                    report_lines.append(f"ORIGINAL {idx} (Label {row[LABEL_COL]}): {row[TEXT_COL][:200]}...")
                report_lines.append("\n")
                count += 1
            if count >= 10:
                break
                
        report_path = REPORTS_DIR / "duplicate_investigation.txt"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(report_lines))
        print(f"Saved duplicate investigation report to {report_path}")

if __name__ == "__main__":
    verify_phase3()
