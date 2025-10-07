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
    model_version: str = "gemini-pro"
    model_parameters: Dict[str, Any] = None  # temperature, top_p, etc.
    model_info: Dict[str, Any] = None  # Full get_model_info() result
    dataset_hash: str = ""  # SHA256 hash for data provenance
    batch_size: int = 10
    max_concurrent_requests: int = 5
    random_seed: int = 42
    use_cache: bool = True  # Enable caching for development
    
    def __post_init__(self):
        if self.model_parameters is None:
            self.model_parameters = {
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 40,
                "max_output_tokens": 1024,
                "candidate_count": 1
            }
        if self.model_info is None:
            self.model_info = {}
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ExperimentConfig':
        """Create from dictionary."""
        return cls(**data)


@dataclass
class DatabaseConfig:
    """Database configuration."""
    db_path: str = "data/experiments.db"
    enable_wal_mode: bool = True
    connection_timeout: int = 30
    
    def to_dict(self) -> Dict[str, Any]:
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
        # Don't include API key in serialization
        data = asdict(self)
        data.pop('gemini_api_key', None)
        return data


@dataclass
class LoggingConfig:
    """Logging configuration."""
    log_level: str = "INFO"
    log_file: str = "logs/yelp_ai_system.log"
    max_log_size_mb: int = 10
    backup_count: int = 5
    enable_console_logging: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ConfigManager:
    """Manages application configuration from environment variables and files."""
    
    def __init__(self, env_file: str = ".env"):
        """
        Initialize configuration manager.
        
        Args:
            env_file: Path to environment file
        """
        self.env_file = env_file
        self._load_environment()
        
        # Initialize configurations
        self.api_config = self._load_api_config()
        self.database_config = self._load_database_config()
        self.logging_config = self._load_logging_config()
        
        # Validate critical settings
        self._validate_config()
    
    def _load_environment(self):
        """Load environment variables from .env file."""
        if os.path.exists(self.env_file):
            load_dotenv(self.env_file)
            logger.info(f"Loaded environment from {self.env_file}")
        else:
            logger.warning(f"Environment file {self.env_file} not found")
    
    def _load_api_config(self) -> APIConfig:
        """Load API configuration from environment."""
        return APIConfig(
            gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
            rate_limit_requests_per_minute=int(os.getenv("RATE_LIMIT_RPM", "60")),
            max_retries=int(os.getenv("MAX_RETRIES", "3")),
            retry_delay_base=float(os.getenv("RETRY_DELAY_BASE", "1.0")),
            request_timeout=int(os.getenv("REQUEST_TIMEOUT", "30"))
        )
    
    def _load_database_config(self) -> DatabaseConfig:
        """Load database configuration from environment."""
        return DatabaseConfig(
            db_path=os.getenv("DATABASE_PATH", "data/experiments.db"),
            enable_wal_mode=os.getenv("DB_WAL_MODE", "true").lower() == "true",
            connection_timeout=int(os.getenv("DB_CONNECTION_TIMEOUT", "30"))
        )
    
    def _load_logging_config(self) -> LoggingConfig:
        """Load logging configuration from environment."""
        return LoggingConfig(
            log_level=os.getenv("LOG_LEVEL", "INFO"),
            log_file=os.getenv("LOG_FILE", "logs/yelp_ai_system.log"),
            max_log_size_mb=int(os.getenv("MAX_LOG_SIZE_MB", "10")),
            backup_count=int(os.getenv("LOG_BACKUP_COUNT", "5")),
            enable_console_logging=os.getenv("CONSOLE_LOGGING", "true").lower() == "true"
        )
    
    def _validate_config(self):
        """Validate critical configuration settings."""
        if not self.api_config.gemini_api_key:
            logger.warning("GEMINI_API_KEY not set - API calls will fail")
        
        # Ensure directories exist
        os.makedirs(os.path.dirname(self.database_config.db_path), exist_ok=True)
        os.makedirs(os.path.dirname(self.logging_config.log_file), exist_ok=True)
    
    def create_experiment_config(self, **kwargs) -> ExperimentConfig:
        """
        Create experiment configuration with defaults.
        
        Args:
            **kwargs: Override default experiment settings
            
        Returns:
            ExperimentConfig instance
        """
        defaults = {
            "dataset_name": "yelp_review_full",
            "sample_size": int(os.getenv("DEFAULT_SAMPLE_SIZE", "200")),
            "batch_size": int(os.getenv("DEFAULT_BATCH_SIZE", "10")),
            "max_concurrent_requests": int(os.getenv("MAX_CONCURRENT_REQUESTS", "5")),
            "random_seed": int(os.getenv("DEFAULT_RANDOM_SEED", "42")),
            "use_cache": os.getenv("USE_CACHE", "true").lower() == "true"
        }
        
        # Override with provided kwargs
        defaults.update(kwargs)
        
        return ExperimentConfig(**defaults)
    
    def save_config_to_file(self, filepath: str):
        """Save current configuration to JSON file."""
        config_data = {
            "api_config": self.api_config.to_dict(),
            "database_config": self.database_config.to_dict(),
            "logging_config": self.logging_config.to_dict()
        }
        
        with open(filepath, 'w') as f:
            json.dump(config_data, f, indent=2)
        
        logger.info(f"Configuration saved to {filepath}")
    
    def get_all_config(self) -> Dict[str, Any]:
        """Get all configuration as dictionary."""
        return {
            "api_config": self.api_config.to_dict(),
            "database_config": self.database_config.to_dict(),
            "logging_config": self.logging_config.to_dict()
        }


# Global configuration manager instance
config_manager = ConfigManager()