"""
Credential management and security utilities for the Yelp Review AI System.
Handles API credentials, environment variables, and secure logging.
"""

import os
import re
import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
import hashlib


@dataclass
class APICredentials:
    """Container for API credentials and configuration."""
    gemini_api_key: str
    rate_limit_rpm: int = 60
    max_retries: int = 3
    retry_delay_base: float = 1.0
    request_timeout: int = 30


class SecurityManager:
    """
    Manages API credentials, environment variables, and secure logging.
    Ensures sensitive data is never exposed in logs or error messages.
    """
    
    def __init__(self, env_file: str = ".env"):
        """
        Initialize SecurityManager with environment file.
        
        Args:
            env_file: Path to environment file (default: .env)
        """
        self.env_file = env_file
        self._sensitive_patterns = [
            r'AIza[0-9A-Za-z\-_]{35}',  # Google API key pattern
            r'sk-[a-zA-Z0-9]{48}',      # OpenAI API key pattern
            r'[A-Za-z0-9]{32,}',        # Generic long alphanumeric strings
        ]
        self._credentials: Optional[APICredentials] = None
        
    def load_api_credentials(self) -> APICredentials:
        """
        Load API credentials from environment variables.
        
        Returns:
            APICredentials object with loaded values
            
        Raises:
            ValueError: If required credentials are missing
            FileNotFoundError: If .env file doesn't exist
        """
        if not os.path.exists(self.env_file):
            raise FileNotFoundError(f"Environment file {self.env_file} not found")
            
        # Load environment variables from .env file
        self._load_env_file()
        
        # Get required API key
        api_key = os.getenv('GEMINI_API_KEY')
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in environment variables")
            
        # Load optional configuration with defaults
        credentials = APICredentials(
            gemini_api_key=api_key,
            rate_limit_rpm=int(os.getenv('RATE_LIMIT_RPM', '60')),
            max_retries=int(os.getenv('MAX_RETRIES', '3')),
            retry_delay_base=float(os.getenv('RETRY_DELAY_BASE', '1.0')),
            request_timeout=int(os.getenv('REQUEST_TIMEOUT', '30'))
        )
        
        self._credentials = credentials
        return credentials
        
    def _load_env_file(self) -> None:
        """Load environment variables from .env file."""
        with open(self.env_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    os.environ[key.strip()] = value.strip()
                    
    def validate_credentials(self, credentials: APICredentials) -> bool:
        """
        Validate API credentials format and basic structure.
        
        Args:
            credentials: APICredentials object to validate
            
        Returns:
            True if credentials appear valid, False otherwise
        """
        # Validate Gemini API key format
        if not credentials.gemini_api_key:
            return False
            
        # Check if it matches expected Google API key pattern
        if not re.match(r'AIza[0-9A-Za-z\-_]{35}', credentials.gemini_api_key):
            return False
            
        # Validate numeric parameters
        if credentials.rate_limit_rpm <= 0:
            return False
            
        if credentials.max_retries < 0:
            return False
            
        if credentials.retry_delay_base < 0:
            return False
            
        if credentials.request_timeout <= 0:
            return False
            
        return True
        
    def mask_sensitive_data(self, text: str) -> str:
        """
        Mask sensitive data in text for safe logging.
        
        Args:
            text: Text that may contain sensitive data
            
        Returns:
            Text with sensitive data masked
        """
        masked_text = text
        
        # Mask API keys and other sensitive patterns
        for pattern in self._sensitive_patterns:
            masked_text = re.sub(pattern, lambda m: self._mask_string(m.group(0)), masked_text)
            
        return masked_text
        
    def _mask_string(self, s: str) -> str:
        """
        Mask a string by showing only first 4 and last 2 characters.
        
        Args:
            s: String to mask
            
        Returns:
            Masked string
        """
        if len(s) <= 6:
            return '*' * len(s)
        return f"{s[:4]}{'*' * (len(s) - 6)}{s[-2:]}"
        
    def secure_log(self, message: str, level: int = logging.INFO) -> None:
        """
        Log message with sensitive data masked.
        
        Args:
            message: Message to log
            level: Logging level (default: INFO)
        """
        masked_message = self.mask_sensitive_data(message)
        logging.log(level, masked_message)
        
    def get_credential_hash(self) -> str:
        """
        Get a hash of the current credentials for validation purposes.
        Does not expose the actual credentials.
        
        Returns:
            SHA256 hash of credentials
        """
        if not self._credentials:
            return ""
            
        # Create hash from non-sensitive credential info
        hash_input = f"{len(self._credentials.gemini_api_key)}-{self._credentials.rate_limit_rpm}-{self._credentials.max_retries}"
        return hashlib.sha256(hash_input.encode()).hexdigest()[:16]


class SecureLogger:
    """
    Logger wrapper that automatically masks sensitive data.
    """
    
    def __init__(self, name: str, security_manager: SecurityManager):
        """
        Initialize SecureLogger.
        
        Args:
            name: Logger name
            security_manager: SecurityManager instance for masking
        """
        self.logger = logging.getLogger(name)
        self.security_manager = security_manager
        
    def info(self, message: str, *args, **kwargs) -> None:
        """Log info message with sensitive data masked."""
        masked_message = self.security_manager.mask_sensitive_data(message)
        self.logger.info(masked_message, *args, **kwargs)
        
    def warning(self, message: str, *args, **kwargs) -> None:
        """Log warning message with sensitive data masked."""
        masked_message = self.security_manager.mask_sensitive_data(message)
        self.logger.warning(masked_message, *args, **kwargs)
        
    def error(self, message: str, *args, **kwargs) -> None:
        """Log error message with sensitive data masked."""
        masked_message = self.security_manager.mask_sensitive_data(message)
        self.logger.error(masked_message, *args, **kwargs)
        
    def debug(self, message: str, *args, **kwargs) -> None:
        """Log debug message with sensitive data masked."""
        masked_message = self.security_manager.mask_sensitive_data(message)
        self.logger.debug(masked_message, *args, **kwargs)