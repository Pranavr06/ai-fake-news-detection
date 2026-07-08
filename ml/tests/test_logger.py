import pytest
import logging
from src.logger import get_logger
from src.config import LOGS_DIR

def test_get_logger():
    """Verify that get_logger returns a properly configured logger"""
    test_logger_name = "test_logger"
    logger = get_logger(test_logger_name, log_file="test.log", level=logging.DEBUG)
    
    assert logger.name == test_logger_name, "Logger name should match"
    assert logger.level == logging.DEBUG, "Logger level should be DEBUG"
    assert len(logger.handlers) >= 1, "Logger should have at least one handler"
    
    # Check if a file handler is attached
    has_file_handler = any(isinstance(h, logging.FileHandler) for h in logger.handlers)
    assert has_file_handler, "Logger should have a FileHandler attached"
    
    # Verify the file was created
    log_file_path = LOGS_DIR / "test.log"
    assert log_file_path.exists(), "Log file should be created"
    
    # Clean up handlers so it doesn't interfere with other tests
    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)
