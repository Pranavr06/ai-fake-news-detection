"""
Data loader module for AI Fake News Detection pipeline.
Handles the ingestion, merging, and initial formatting of the Kaggle dataset.
"""

import pandas as pd
from typing import Tuple
from src.config import RAW_FAKE_DATA, RAW_TRUE_DATA, PROCESSED_DATA_FILE, TEXT_COL, LABEL_COL, RANDOM_SEED
from src.logger import get_logger

logger = get_logger(__name__)

def load_and_merge_data() -> pd.DataFrame:
    """
    Loads Fake.csv and True.csv, assigns labels (0 for Fake, 1 for True),
    merges them, and returns the combined DataFrame.
    
    Returns:
        pd.DataFrame: Merged DataFrame with 'text' and 'label' columns.
    """
    logger.info("Loading raw data files...")
    try:
        fake_df = pd.read_csv(RAW_FAKE_DATA)
        true_df = pd.read_csv(RAW_TRUE_DATA)
    except FileNotFoundError as e:
        logger.error(f"Data files not found. Ensure Fake.csv and True.csv are in data/raw/: {e}")
        raise
        
    # Assign labels
    fake_df[LABEL_COL] = 0
    true_df[LABEL_COL] = 1
    
    # Combine title and text to make full use of the data
    if 'title' in fake_df.columns and 'text' in fake_df.columns:
        fake_df[TEXT_COL] = fake_df['title'] + " " + fake_df['text']
        true_df[TEXT_COL] = true_df['title'] + " " + true_df['text']
    
    logger.info("Merging datasets...")
    # Select only the relevant columns and merge
    merged_df = pd.concat([
        fake_df[[TEXT_COL, LABEL_COL]],
        true_df[[TEXT_COL, LABEL_COL]]
    ], ignore_index=True)
    
    # Shuffle the dataset to ensure random distribution
    merged_df = merged_df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    
    logger.info(f"Dataset merged successfully. Total records: {len(merged_df)}")
    return merged_df

def save_processed_data(df: pd.DataFrame) -> None:
    """
    Saves the processed DataFrame to the configured path.
    
    Args:
        df (pd.DataFrame): The DataFrame to save.
    """
    logger.info(f"Saving processed data to {PROCESSED_DATA_FILE}...")
    df.to_csv(PROCESSED_DATA_FILE, index=False)
    logger.info("Processed data saved.")

def load_processed_data() -> pd.DataFrame:
    """
    Loads the already processed dataset.
    
    Returns:
        pd.DataFrame: The processed DataFrame.
    """
    if not PROCESSED_DATA_FILE.exists():
        logger.warning(f"{PROCESSED_DATA_FILE} does not exist. Merging raw data first.")
        df = load_and_merge_data()
        save_processed_data(df)
        return df
        
    logger.info(f"Loading processed data from {PROCESSED_DATA_FILE}...")
    return pd.read_csv(PROCESSED_DATA_FILE)
