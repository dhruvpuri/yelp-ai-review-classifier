"""
Configuration management for environment variables and experiment settings.
"""
import os
import json
import logging
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict
from pathlib import Path
from dotenv import load_dotenv

logger = logging.getLogger(__name__)


@dataclass
class ExperimentConfig:
    """Configuration for individual experiments."""
    dataset_name: str
    sample_size: int = 200  # Default subsample size
    prompt_type: str = "zero_shot"
    prompt_version: str = "v1.0"
    model_version: str = "qwen3-8b-optimized"
    model_parameters: Dict[str, Any] = None  # temperature, top_p, etc.
    model_info: Dict[str, Any] = None  # Full get_model_info() result
    dataset_hash: str = ""  # SHA256 hash for data provenance
    batch_size: int = 10
    max_concurrent_requests: int = 5
    random_seed: int = 42
    use_cache: bool = True  # Enable caching for development
    
    def __post_init__(self):
        """
        Initialize default values after dataclass creation.
        This runs automatically after __init__ to set up default model parameters
        and empty model info if they weren't provided.
        """
        # Set default model parameters if none provided
        # These control how the AI model behaves (creativity, response length, etc.)
        if self.model_parameters is None:
            self.model_parameters = {
                "temperature": 0.7,        # Controls randomness (0.0 = deterministic, 1.0 = very random)
                "top_p": 0.9,             # Controls diversity of word choices (nucleus sampling)
                "top_k": 40,              # Limits vocabulary to top K most likely words
                "max_output_tokens": 1024, # Maximum length of AI response
                "candidate_count": 1       # Number of response alternatives to generate
            }
        # Initialize empty model info dictionary if none provided
        # This will store metadata about the AI model (version, capabilities, etc.)
        if self.model_info is None:
            self.model_info = {}
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert experiment configuration to dictionary format.
        Used for saving configuration to database, JSON files, or logging.
        
        Returns:
            Dictionary containing all configuration fields and values
        """
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ExperimentConfig':
        """
        Create ExperimentConfig instance from dictionary data.
        Used for loading configuration from database or JSON files.
        
        Args:
            data: Dictionary containing configuration field names and values
            
        Returns:
            New ExperimentConfig instance with values from dictionary
        """
        return cls(**data)


@dataclass
class DatabaseConfig:
    """Database configuration for SQLite database settings."""
    db_path: str = "data/experiments.db"    # Path to SQLite database file
    enable_wal_mode: bool = True            # Write-Ahead Logging for better concurrency
    connection_timeout: int = 30            # Seconds to wait for database connection
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert database configuration to dictionary format.
        Used for serialization and logging purposes.
        
        Returns:
            Dictionary with database configuration settings
        """
        return asdict(self)


@dataclass
class APIConfig:
    """API configuration."""
    gemini_api_key: str = ""
    rate_limit_requests_per_minute: int = 60
    max_retries: int = 3
    retry_delay_base: float = 1.0
    request_timeout: int = 30
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert API configuration to dictionary format.
        Excludes sensitive API key for security when serializing to logs/files.
        
        Returns:
            Dictionary with API configuration (minus sensitive API key)
        """
        # Don't include API key in serialization for security
        data = asdict(self)
        data.pop('gemini_api_key', None)  # Remove API key to prevent accidental logging
        return data


@dataclass
class LoggingConfig:
    """Logging configuration for system-wide logging behavior."""
    log_level: str = "INFO"                           # Logging level (DEBUG, INFO, WARNING, ERROR)
    log_file: str = "logs/yelp_ai_system.log"        # Path to main log file
    max_log_size_mb: int = 10                        # Maximum size of log file before rotation
    backup_count: int = 5                            # Number of backup log files to keep
    enable_console_logging: bool = True              # Whether to also log to console/terminal
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert logging configuration to dictionary format.
        Used for serialization and configuration management.
        
        Returns:
            Dictionary with logging configuration settings
        """
        return asdict(self)


class ConfigManager:
    """Manages application configuration from environment variables and files."""
    
    def __init__(self, env_file: str = ".env"):
        """
        Initialize configuration manager and load all settings.
        This is the main entry point that sets up the entire configuration system.
        
        Args:
            env_file: Path to environment file containing configuration variables
        """
        self.env_file = env_file
        
        # Step 1: Load environment variables from .env file
        self._load_environment()
        
        # Step 2: Initialize all configuration sections from environment variables
        self.api_config = self._load_api_config()           # AI API settings
        self.database_config = self._load_database_config() # SQLite database settings
        self.logging_config = self._load_logging_config()   # Logging behavior settings
        
        # Step 3: Validate that critical settings are present and create directories
        self._validate_config()
    
    def _load_environment(self):
        """
        Load environment variables from .env file into the system.
        This makes variables like API keys available via os.getenv().
        If no .env file exists, the system will use default values.
        """
        if os.path.exists(self.env_file):
            # Load all KEY=value pairs from .env file into environment
            load_dotenv(self.env_file)
            logger.info(f"Loaded environment from {self.env_file}")
        else:
            # Not an error - system can run with defaults and system environment variables
            logger.warning(f"Environment file {self.env_file} not found")
    
    def _load_api_config(self) -> APIConfig:
        """
        Load AI API configuration from environment variables.
        These settings control how the system interacts with the AI API.
        
        Returns:
            APIConfig with settings for API key, rate limiting, retries, etc.
        """
        return APIConfig(
            # Your AI API key - REQUIRED for system to work
            gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
            # How many API requests per minute (default: 60 = 1 per second)
            rate_limit_requests_per_minute=int(os.getenv("RATE_LIMIT_RPM", "60")),
            # How many times to retry failed API calls (default: 3)
            max_retries=int(os.getenv("MAX_RETRIES", "3")),
            # Base delay between retries in seconds (uses exponential backoff)
            retry_delay_base=float(os.getenv("RETRY_DELAY_BASE", "1.0")),
            # Timeout for individual API requests in seconds
            request_timeout=int(os.getenv("REQUEST_TIMEOUT", "30"))
        )
    
    def _load_database_config(self) -> DatabaseConfig:
        """
        Load SQLite database configuration from environment variables.
        These settings control where and how the system stores experiment data.
        
        Returns:
            DatabaseConfig with database file path and connection settings
        """
        return DatabaseConfig(
            # Path to SQLite database file (stores all experiment data)
            db_path=os.getenv("DATABASE_PATH", "data/experiments.db"),
            # Enable WAL mode for better concurrent access (recommended: true)
            enable_wal_mode=os.getenv("DB_WAL_MODE", "true").lower() == "true",
            # How long to wait for database connection before timing out
            connection_timeout=int(os.getenv("DB_CONNECTION_TIMEOUT", "30"))
        )
    
    def _load_logging_config(self) -> LoggingConfig:
        """
        Load logging configuration from environment variables.
        These settings control how the system logs information for debugging and monitoring.
        
        Returns:
            LoggingConfig with log levels, file paths, and rotation settings
        """
        return LoggingConfig(
            # Logging level: DEBUG (verbose), INFO (normal), WARNING, ERROR (minimal)
            log_level=os.getenv("LOG_LEVEL", "INFO"),
            # Path to main log file where all system messages are written
            log_file=os.getenv("LOG_FILE", "logs/yelp_ai_system.log"),
            # Maximum size of log file in MB before it gets rotated
            max_log_size_mb=int(os.getenv("MAX_LOG_SIZE_MB", "10")),
            # Number of old log files to keep after rotation
            backup_count=int(os.getenv("LOG_BACKUP_COUNT", "5")),
            # Whether to also print log messages to console/terminal
            enable_console_logging=os.getenv("CONSOLE_LOGGING", "true").lower() == "true"
        )
    
    def _validate_config(self):
        """
        Validate that critical configuration settings are present and create necessary directories.
        This ensures the system can start up properly and prevents common configuration errors.
        """
        # Check if API key is configured - system won't work without it
        if not self.api_config.gemini_api_key:
            logger.warning("API key not set - API calls will fail")
        
        # Create necessary directories if they don't exist
        # Database directory (for storing experiment data)
        os.makedirs(os.path.dirname(self.database_config.db_path), exist_ok=True)
        # Logs directory (for storing system logs)
        os.makedirs(os.path.dirname(self.logging_config.log_file), exist_ok=True)
    
    def create_experiment_config(self, **kwargs) -> ExperimentConfig:
        """
        Create experiment configuration with defaults from environment variables.
        This is the main function used throughout the system to get experiment settings.
        You can override any setting by passing it as a keyword argument.
        
        Args:
            **kwargs: Override any default experiment settings (e.g., sample_size=100)
            
        Returns:
            ExperimentConfig instance with all settings needed to run an experiment
        """
        # Load default values from environment variables (from .env file)
        defaults = {
            # Which dataset to use (yelp_review_full, amazon_polarity, imdb)
            "dataset_name": "yelp_review_full",
            # How many reviews to process in each experiment
            "sample_size": int(os.getenv("DEFAULT_SAMPLE_SIZE", "200")),
            # How many API requests to send at once (for efficiency)
            "batch_size": int(os.getenv("DEFAULT_BATCH_SIZE", "10")),
            # Maximum number of simultaneous API requests
            "max_concurrent_requests": int(os.getenv("MAX_CONCURRENT_REQUESTS", "5")),
            # Random seed for reproducible results
            "random_seed": int(os.getenv("DEFAULT_RANDOM_SEED", "42")),
            # Whether to cache API responses (saves money during development)
            "use_cache": os.getenv("USE_CACHE", "true").lower() == "true",
            # Which AI model to use (qwen3-8b-optimized, etc.)
            "model_version": os.getenv("DEFAULT_MODEL_NAME", "qwen3-8b-optimized"),
            # AI model behavior parameters
            "model_parameters": {
                # Controls randomness: 0.0 = deterministic, 1.0 = very creative
                "temperature": float(os.getenv("DEFAULT_TEMPERATURE", "0.7")),
                # Controls word choice diversity (nucleus sampling)
                "top_p": float(os.getenv("DEFAULT_TOP_P", "0.9")),
                # Limits vocabulary to top K most likely words
                "top_k": int(os.getenv("DEFAULT_TOP_K", "40")),
                # Maximum length of AI response in tokens
                "max_output_tokens": int(os.getenv("DEFAULT_MAX_OUTPUT_TOKENS", "1024")),
                # Number of response alternatives to generate (usually 1)
                "candidate_count": 1
            }
        }
        
        # Override defaults with any provided keyword arguments
        # This allows calling: create_experiment_config(sample_size=100, temperature=0.3)
        defaults.update(kwargs)
        
        return ExperimentConfig(**defaults)
    
    def save_config_to_file(self, filepath: str):
        """
        Save current configuration to a JSON file for backup or sharing.
        Useful for documenting experiment settings or debugging configuration issues.
        Note: API key is excluded for security.
        
        Args:
            filepath: Path where to save the configuration JSON file
        """
        # Collect all configuration sections into one dictionary
        config_data = {
            "api_config": self.api_config.to_dict(),           # API settings (no API key)
            "database_config": self.database_config.to_dict(), # Database settings
            "logging_config": self.logging_config.to_dict()    # Logging settings
        }
        
        # Write configuration to JSON file with nice formatting
        with open(filepath, 'w') as f:
            json.dump(config_data, f, indent=2)
        
        logger.info(f"Configuration saved to {filepath}")
    
    def get_all_config(self) -> Dict[str, Any]:
        """
        Get all configuration as a single dictionary.
        Useful for logging current settings or passing configuration to other functions.
        
        Returns:
            Dictionary containing all configuration sections (API key excluded for security)
        """
        return {
            "api_config": self.api_config.to_dict(),           # API settings (no API key)
            "database_config": self.database_config.to_dict(), # Database settings  
            "logging_config": self.logging_config.to_dict()    # Logging settings
        }


# Global configuration manager instance
config_manager = ConfigManager()