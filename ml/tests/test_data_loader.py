import pytest
import pandas as pd
from unittest.mock import patch
from src.data_loader import load_and_merge_data, save_processed_data, load_processed_data

@patch("src.data_loader.pd.read_csv")
def test_load_and_merge_data(mock_read_csv):
    # Mock dataframes for Fake and True news
    fake_df = pd.DataFrame({
        "title": ["Fake Title 1", "Fake Title 2"],
        "text": ["Fake text 1", "Fake text 2"],
        "subject": ["News", "News"],
        "date": ["2020", "2020"]
    })
    
    true_df = pd.DataFrame({
        "title": ["True Title 1"],
        "text": ["True text 1"],
        "subject": ["Politics"],
        "date": ["2021"]
    })
    
    # Return fake_df then true_df sequentially for the two pd.read_csv calls
    mock_read_csv.side_effect = [fake_df, true_df]
    
    merged_df = load_and_merge_data()
    
    # Assertions
    assert len(merged_df) == 3, "Merged dataframe should contain 3 rows"
    assert "text" in merged_df.columns, "Merged dataframe missing 'text' column"
    assert "label" in merged_df.columns, "Merged dataframe missing 'label' column"
    assert set(merged_df["label"].unique()) == {0, 1}, "Labels should be 0 and 1"
