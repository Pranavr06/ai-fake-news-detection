import pytest
import pandas as pd
from src.preprocessing import clean_text, preprocess_dataframe

def test_clean_text():
    raw_text = "<p>Hello, World! Check this link: http://example.com</p>"
    cleaned = clean_text(raw_text)
    
    # Expected behavior:
    # lowercased, tags removed, url removed, punctuation removed, stopwords removed, lemmatized
    # "hello world check this link" -> stop words ("this") removed -> "hello world check link"
    
    assert "hello" in cleaned
    assert "world" in cleaned
    assert "link" in cleaned
    assert "http" not in cleaned
    assert "<p>" not in cleaned

def test_preprocess_dataframe():
    df = pd.DataFrame({
        "text": [
            "This is a simple sentence.",
            "Another sentence with HTML <b>bold</b>.",
            "" # Empty string
        ],
        "label": [1, 0, 1]
    })
    
    cleaned_df = preprocess_dataframe(df, "text")
    
    assert len(cleaned_df) == 2, "Empty rows should be dropped"
    assert "simple" in cleaned_df.iloc[0]["text"]
    assert "another" in cleaned_df.iloc[1]["text"]
