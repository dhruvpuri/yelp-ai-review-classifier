"""
Logging configuration and setup utilities.
"""
import logging
import logging.handlers
import os
from pathlib import Path
from typing import Optional

from ..config.settings import config_manager


def setup_logging(
    log_level: Optional[str] = None,
    log_file: Optional[str] = None,
    enable_console: Optional[bool] = None
) -> logging.Logger:
    """
    Set up logging configuration for the application.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Path to log file
        enable_console: Whether to enable console logging
        
    Returns:
        Configured logger instance
    """
    # Use config defaults if not provided
    logging_config = config_manager.logging_config
    log_level = log_level or logging_config.log_level
    log_file = log_file or logging_config.log_file
    enable_console = enable_console if enable_console is not None else logging_config.enable_console_logging
    
    # Create log directory if it doesn't exist
    log_dir = os.path.dirname(log_file)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    
    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level.upper()))
    
    # Clear existing handlers
    root_logger.handlers.clear()
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # File handler with rotation
    if log_file:
        file_handler = logging.handlers.RotatingFileHandler(
            log_file,
            maxBytes=logging_config.max_log_size_mb * 1024 * 1024,
            backupCount=logging_config.backup_count,
            encoding='utf-8'
        )
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
    
    # Console handler
    if enable_console:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)
    
    # Get application logger
    logger = logging.getLogger('yelp_ai_system')
    logger.info(f"Logging initialized - Level: {log_level}, File: {log_file}")
    
    return logger


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance for a specific module.
    
    Args:
        name: Logger name (usually __name__)
        
    Returns:
        Logger instance
    """
    return logging.getLogger(f'yelp_ai_system.{name}')


def mask_sensitive_data(message: str, sensitive_keys: list = None) -> str:
    """
    Mask sensitive data in log messages.
    
    Args:
        message: Original message
        sensitive_keys: List of sensitive keys to mask
        
    Returns:
        Message with sensitive data masked
    """
    if sensitive_keys is None:
        sensitive_keys = ['api_key', 'password', 'token', 'secret', 'key']
    
    masked_message = message
    for key in sensitive_keys:
        if key.lower() in masked_message.lower():
            # Simple masking - replace with asterisks
            import re
            pattern = rf'({key}["\']?\s*[:=]\s*["\']?)([^"\'\s,}}]+)'
            masked_message = re.sub(pattern, r'\1***MASKED***', masked_message, flags=re.IGNORECASE)
    
    return masked_message