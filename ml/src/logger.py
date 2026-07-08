"""
Logging module for the AI Fake News Detection pipeline.
Provides a configured logger that writes to both console and file.
"""

import logging
import sys
from pathlib import Path
from typing import Optional
from src.config import LOGS_DIR

def get_logger(name: str, log_file: Optional[str] = "pipeline.log", level: int = logging.INFO) -> logging.Logger:
    """
    Creates and returns a configured logger.
    
    Args:
        name: Name of the logger (typically __name__).
        log_file: The file to write logs to, inside the LOGS_DIR.
        level: Logging level (e.g., logging.INFO, logging.DEBUG).
        
    Returns:
        logging.Logger: A configured logger instance.
    """
    logger = logging.getLogger(name)
    
    # Avoid duplicate handlers if logger is already configured
    if logger.handlers:
        return logger
        
    logger.setLevel(level)
    
    formatter = logging.Formatter(
        fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    # Console Handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File Handler
    if log_file:
        file_path = LOGS_DIR / log_file
        file_handler = logging.FileHandler(file_path, encoding='utf-8')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        
    return logger
