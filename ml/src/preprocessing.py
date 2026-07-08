"""
Preprocessing module for AI Fake News Detection pipeline.
Handles text cleaning, tokenization, stopword removal, and lemmatization using NLTK.
"""

import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from src.logger import get_logger
import pandas as pd
from typing import Optional

logger = get_logger(__name__)

# Ensure NLTK resources are downloaded
try:
    nltk.data.find('corpora/stopwords')
    nltk.data.find('corpora/wordnet')
except LookupError:
    logger.info("Downloading required NLTK resources...")
    nltk.download('stopwords')
    nltk.download('wordnet')

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text: str) -> str:
    """
    Cleans the input text by:
    - Lowercasing
    - Removing HTML tags, URLs, and punctuation
    - Tokenizing (by splitting)
    - Removing stopwords
    - Lemmatizing
    
    Args:
        text (str): The raw input text.
        
    Returns:
        str: The cleaned text.
    """
    if not isinstance(text, str):
        return ""
        
    # Lowercase
    text = text.lower()
    
    # Remove HTML tags
    text = re.sub(r'<[^>]+>', ' ', text)
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove non-alphanumeric characters (punctuation, special chars)
    text = re.sub(r'[^\w\s]', ' ', text)
    
    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Tokenize and remove stop words & apply lemmatization
    words = text.split()
    cleaned_words = [
        lemmatizer.lemmatize(word) for word in words 
        if word not in stop_words
    ]
    
    return " ".join(cleaned_words)

def preprocess_dataframe(df: pd.DataFrame, text_col: str) -> pd.DataFrame:
    """
    Applies text cleaning to a specified column in the DataFrame.
    
    Args:
        df (pd.DataFrame): The DataFrame to process.
        text_col (str): The name of the column containing text.
        
    Returns:
        pd.DataFrame: A new DataFrame with the cleaned text.
    """
    logger.info(f"Starting text preprocessing on column '{text_col}'. This may take a while...")
    df_clean = df.copy()
    
    # Apply cleaning function
    df_clean[text_col] = df_clean[text_col].apply(clean_text)
    
    # Drop rows where text became empty after cleaning
    initial_len = len(df_clean)
    df_clean = df_clean[df_clean[text_col] != ""]
    
    dropped = initial_len - len(df_clean)
    if dropped > 0:
        logger.info(f"Dropped {dropped} rows that became empty after cleaning.")
        
    logger.info("Text preprocessing completed.")
    return df_clean
