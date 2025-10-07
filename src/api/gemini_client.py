"""
Google Gemini API client with caching, rate limiting, and comprehensive tracking.
Implements full parameter tracking, model version auditing, and batch processing.
"""

import asyncio
import hashlib
import json
import logging
import time
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict
import google.generativeai as genai
from google.generativeai.types import GenerateContentResponse
from google.api_core import exceptions as google_exceptions

from ..security.credential_manager import SecurityManager, APICredentials
from ..database.db_manager import db_manager


@dataclass
class ModelParameters:
    """Container for all Gemini model parameters."""
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 40
    max_output_tokens: int = 2048
    candidate_count: int = 1
    stop_sequences: Optional[List[str]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)
    
    def to_cache_key(self) -> str:
        """Generate cache key from parameters."""
        params_str = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(params_str.encode()).hexdigest()[:16]


@dataclass
class APIResponse:
    """Container for API response with metadata."""
    raw_response: str
    processing_time: float
    model_version: str
    model_parameters: ModelParameters
    prompt_hash: str
    timestamp: datetime
    from_cache: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for storage."""
        return {
            'raw_response': self.raw_response,
            'processing_time': self.processing_time,
            'model_version': self.model_version,
            'model_parameters': self.model_parameters.to_dict(),
            'prompt_hash': self.prompt_hash,
            'timestamp': self.timestamp.isoformat(),
            'from_cache': self.from_cache
        }


class RateLimiter:
    """Rate limiter with exponential backoff for API calls."""
    
    def __init__(self, requests_per_minute: int = 60, max_retries: int = 3):
        """
        Initialize rate limiter.
        
        Args:
            requests_per_minute: Maximum requests per minute
            max_retries: Maximum retry attempts
        """
        self.requests_per_minute = requests_per_minute
        self.max_retries = max_retries
        self.min_interval = 60.0 / requests_per_minute  # seconds between requests
        self.last_request_time = 0.0
        self.request_count = 0
        
    async def wait_if_needed(self) -> None:
        """Wait if necessary to respect rate limits."""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        
        if time_since_last < self.min_interval:
            wait_time = self.min_interval - time_since_last
            await asyncio.sleep(wait_time)
        
        self.last_request_time = time.time()
        self.request_count += 1
    
    def get_backoff_delay(self, attempt: int) -> float:
        """Calculate exponential backoff delay."""
        base_delay = 1.0
        max_delay = 60.0
        delay = min(base_delay * (2 ** attempt), max_delay)
        return delay


class GeminiClient:
    """
    Google Gemini API client with comprehensive tracking and caching.
    
    Features:
    - Full parameter tracking and model info storage
    - API response caching with prompt hash + model parameters
    - Rate limiting and error handling with exponential backoff
    - Model version tracking and audit trail
    - Batch processing with configurable sizes and concurrent requests
    """
    
    def __init__(self, 
                 credentials: APICredentials,
                 model_name: str = "gemini-flash-latest",
                 model_parameters: Optional[ModelParameters] = None,
                 enable_cache: bool = True):
        """
        Initialize Gemini client.
        
        Args:
            credentials: API credentials and configuration
            model_name: Gemini model name to use
            model_parameters: Model parameters (uses defaults if None)
            enable_cache: Whether to enable response caching
        """
        self.credentials = credentials
        self.model_name = model_name
        self.model_parameters = model_parameters or ModelParameters()
        self.enable_cache = enable_cache
        
        # Initialize API client with safety settings
        genai.configure(api_key=credentials.gemini_api_key)
        
        # Configure safety settings to avoid blocked responses
        safety_settings = [
            {
                "category": "HARM_CATEGORY_HARASSMENT",
                "threshold": "BLOCK_ONLY_HIGH"
            },
            {
                "category": "HARM_CATEGORY_HATE_SPEECH", 
                "threshold": "BLOCK_ONLY_HIGH"
            },
            {
                "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                "threshold": "BLOCK_ONLY_HIGH"
            },
            {
                "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
                "threshold": "BLOCK_ONLY_HIGH"
            }
        ]
        
        self.model = genai.GenerativeModel(model_name, safety_settings=safety_settings)
        
        # Initialize rate limiter
        self.rate_limiter = RateLimiter(
            requests_per_minute=credentials.rate_limit_rpm,
            max_retries=credentials.max_retries
        )
        
        # Initialize logging
        self.security_manager = SecurityManager()
        self.logger = logging.getLogger(__name__)
        
        # Cache statistics
        self.cache_hits = 0
        self.cache_misses = 0
        self.total_requests = 0
        
        # Store model info on initialization
        self._store_model_version_info()
        
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get comprehensive model information.
        
        Returns:
            Dictionary with model information
        """
        try:
            # Get model info from API
            model_info = {
                'model_name': self.model_name,
                'display_name': getattr(self.model, 'display_name', self.model_name),
                'description': getattr(self.model, 'description', 'Gemini Pro model'),
                'version': getattr(self.model, 'version', 'latest'),
                'input_token_limit': getattr(self.model, 'input_token_limit', 30720),
                'output_token_limit': getattr(self.model, 'output_token_limit', 2048),
                'supported_generation_methods': ['generateContent'],
                'temperature_range': {'min': 0.0, 'max': 1.0},
                'top_p_range': {'min': 0.0, 'max': 1.0},
                'top_k_range': {'min': 1, 'max': 40},
                'retrieved_at': datetime.now().isoformat()
            }
            
            return model_info
            
        except Exception as e:
            self.logger.warning(f"Could not retrieve full model info: {e}")
            # Return basic info if API call fails
            return {
                'model_name': self.model_name,
                'version': 'unknown',
                'retrieved_at': datetime.now().isoformat(),
                'error': str(e)
            }
    
    def get_current_parameters(self) -> Dict[str, Any]:
        """
        Get all current model parameters.
        
        Returns:
            Dictionary with all model parameters
        """
        return self.model_parameters.to_dict()
    
    def set_parameters(self, **params) -> None:
        """
        Set model parameters.
        
        Args:
            **params: Parameter values to update
        """
        # Update parameters
        for key, value in params.items():
            if hasattr(self.model_parameters, key):
                setattr(self.model_parameters, key, value)
            else:
                self.logger.warning(f"Unknown parameter: {key}")
        
        self.logger.info(f"Updated model parameters: {params}")
    
    def _store_model_version_info(self) -> None:
        """Store model version information in database."""
        try:
            model_info = self.get_model_info()
            model_version = model_info.get('version', 'unknown')
            
            # Check if this version already exists
            existing = db_manager.execute_query(
                "SELECT id FROM model_versions WHERE model_version = ?",
                (model_version,)
            )
            
            if existing:
                # Update last_used timestamp
                db_manager.execute_update(
                    "UPDATE model_versions SET last_used = CURRENT_TIMESTAMP WHERE model_version = ?",
                    (model_version,)
                )
            else:
                # Insert new version
                db_manager.execute_insert(
                    "INSERT INTO model_versions (model_version, model_info) VALUES (?, ?)",
                    (model_version, json.dumps(model_info))
                )
            
            self.logger.info(f"Stored model version info: {model_version}")
            
        except Exception as e:
            self.logger.error(f"Failed to store model version info: {e}")
    
    def _compute_prompt_hash(self, prompt: str) -> str:
        """Compute SHA256 hash of prompt for caching."""
        return hashlib.sha256(prompt.encode('utf-8')).hexdigest()
    
    def _get_cache_key(self, prompt: str) -> str:
        """Generate cache key from prompt and model parameters."""
        prompt_hash = self._compute_prompt_hash(prompt)
        params_hash = self.model_parameters.to_cache_key()
        model_version = self.get_model_info().get('version', 'unknown')
        
        cache_key_data = f"{prompt_hash}-{params_hash}-{model_version}"
        return hashlib.sha256(cache_key_data.encode()).hexdigest()
    
    def get_cached_response(self, prompt: str) -> Optional[APIResponse]:
        """
        Get cached response for prompt if available.
        
        Args:
            prompt: Input prompt
            
        Returns:
            Cached APIResponse or None if not found
        """
        if not self.enable_cache:
            return None
        
        try:
            prompt_hash = self._compute_prompt_hash(prompt)
            model_version = self.get_model_info().get('version', 'unknown')
            params_json = json.dumps(self.model_parameters.to_dict(), sort_keys=True)
            
            # Query cache
            cached = db_manager.execute_query(
                """SELECT response_text, timestamp, hit_count 
                   FROM api_cache 
                   WHERE prompt_hash = ? AND model_version = ? AND model_parameters = ?""",
                (prompt_hash, model_version, params_json)
            )
            
            if cached:
                row = cached[0]
                
                # Update hit count
                db_manager.execute_update(
                    "UPDATE api_cache SET hit_count = hit_count + 1 WHERE prompt_hash = ?",
                    (prompt_hash,)
                )
                
                # Create APIResponse from cached data
                response = APIResponse(
                    raw_response=row['response_text'],
                    processing_time=0.0,  # Cached response
                    model_version=model_version,
                    model_parameters=self.model_parameters,
                    prompt_hash=prompt_hash,
                    timestamp=datetime.fromisoformat(row['timestamp']),
                    from_cache=True
                )
                
                self.cache_hits += 1
                return response
            
            return None
            
        except Exception as e:
            self.logger.error(f"Error retrieving cached response: {e}")
            return None
    
    def cache_response(self, prompt: str, response: APIResponse) -> None:
        """
        Cache API response.
        
        Args:
            prompt: Input prompt
            response: API response to cache
        """
        if not self.enable_cache:
            return
        
        try:
            prompt_hash = self._compute_prompt_hash(prompt)
            model_version = response.model_version
            params_json = json.dumps(response.model_parameters.to_dict(), sort_keys=True)
            
            # Insert into cache (or update if exists)
            db_manager.execute_query(
                """INSERT OR REPLACE INTO api_cache 
                   (prompt_hash, model_version, model_parameters, response_text, timestamp, hit_count)
                   VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP, 1)""",
                (prompt_hash, model_version, params_json, response.raw_response)
            )
            
        except Exception as e:
            self.logger.error(f"Error caching response: {e}")
    
    async def generate_response(self, 
                              prompt: str, 
                              use_cache: bool = True,
                              **kwargs) -> APIResponse:
        """
        Generate response from Gemini API with caching and rate limiting.
        
        Args:
            prompt: Input prompt
            use_cache: Whether to use cached responses
            **kwargs: Additional generation parameters
            
        Returns:
            APIResponse with generated content and metadata
        """
        self.total_requests += 1
        
        # Check cache first
        if use_cache and self.enable_cache:
            cached_response = self.get_cached_response(prompt)
            if cached_response:
                self.logger.debug(f"Cache hit for prompt hash: {cached_response.prompt_hash[:8]}...")
                return cached_response
        
        self.cache_misses += 1
        
        # Apply rate limiting
        await self.rate_limiter.wait_if_needed()
        
        # Merge parameters
        generation_config = self.model_parameters.to_dict()
        generation_config.update(kwargs)
        
        # Remove None values and unsupported parameters
        generation_config = {k: v for k, v in generation_config.items() 
                           if v is not None and k != 'stop_sequences'}
        
        # Retry logic with exponential backoff
        last_exception = None
        for attempt in range(self.credentials.max_retries + 1):
            try:
                start_time = time.time()
                
                # Make API call
                response = self.model.generate_content(
                    prompt,
                    generation_config=genai.types.GenerationConfig(**generation_config)
                )
                
                processing_time = time.time() - start_time
                
                # Extract response text safely
                try:
                    response_text = response.text if hasattr(response, 'text') and response.text else ""
                except Exception as text_error:
                    # Handle cases where response.text fails (blocked responses, etc.)
                    self.logger.warning(f"Could not extract response text: {text_error}")
                    
                    # Try to get finish reason for debugging
                    finish_reason = "unknown"
                    if hasattr(response, 'candidates') and response.candidates:
                        candidate = response.candidates[0]
                        if hasattr(candidate, 'finish_reason'):
                            finish_reason = str(candidate.finish_reason)
                    
                    response_text = f"[BLOCKED_RESPONSE: finish_reason={finish_reason}]"
                    self.logger.warning(f"Response blocked with finish_reason: {finish_reason}")
                
                # Create APIResponse
                api_response = APIResponse(
                    raw_response=response_text,
                    processing_time=processing_time,
                    model_version=self.get_model_info().get('version', 'unknown'),
                    model_parameters=self.model_parameters,
                    prompt_hash=self._compute_prompt_hash(prompt),
                    timestamp=datetime.now(),
                    from_cache=False
                )
                
                # Cache the response
                if use_cache:
                    self.cache_response(prompt, api_response)
                
                self.logger.debug(f"Generated response in {processing_time:.2f}s")
                return api_response
                
            except google_exceptions.ResourceExhausted as e:
                last_exception = e
                if attempt < self.credentials.max_retries:
                    delay = self.rate_limiter.get_backoff_delay(attempt)
                    self.logger.warning(f"Rate limit hit, retrying in {delay}s (attempt {attempt + 1})")
                    await asyncio.sleep(delay)
                else:
                    self.logger.error(f"Rate limit exceeded after {self.credentials.max_retries} retries")
                    raise
                    
            except google_exceptions.InvalidArgument as e:
                self.logger.error(f"Invalid request parameters: {e}")
                raise
                
            except Exception as e:
                last_exception = e
                if attempt < self.credentials.max_retries:
                    delay = self.rate_limiter.get_backoff_delay(attempt)
                    self.logger.warning(f"API error, retrying in {delay}s: {e}")
                    await asyncio.sleep(delay)
                else:
                    self.logger.error(f"API call failed after {self.credentials.max_retries} retries: {e}")
                    raise
        
        # Should not reach here, but just in case
        raise last_exception or Exception("Unknown error in API call")
    
    async def batch_generate(self, 
                           prompts: List[str], 
                           batch_size: int = 10,
                           max_concurrent: int = 5,
                           use_cache: bool = True) -> List[APIResponse]:
        """
        Generate responses for multiple prompts with batching and concurrency control.
        
        Args:
            prompts: List of input prompts
            batch_size: Number of prompts to process in each batch
            max_concurrent: Maximum concurrent requests
            use_cache: Whether to use cached responses
            
        Returns:
            List of APIResponse objects
        """
        self.logger.info(f"Starting batch generation for {len(prompts)} prompts")
        
        # Create semaphore to limit concurrent requests
        semaphore = asyncio.Semaphore(max_concurrent)
        
        async def generate_with_semaphore(prompt: str) -> APIResponse:
            async with semaphore:
                return await self.generate_response(prompt, use_cache=use_cache)
        
        # Process in batches
        all_responses = []
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i:i + batch_size]
            self.logger.info(f"Processing batch {i // batch_size + 1}/{(len(prompts) - 1) // batch_size + 1}")
            
            # Create tasks for this batch
            tasks = [generate_with_semaphore(prompt) for prompt in batch]
            
            # Execute batch
            batch_responses = await asyncio.gather(*tasks, return_exceptions=True)
            
            # Handle exceptions
            for j, response in enumerate(batch_responses):
                if isinstance(response, Exception):
                    self.logger.error(f"Error processing prompt {i + j}: {response}")
                    # Create error response
                    error_response = APIResponse(
                        raw_response=f"ERROR: {str(response)}",
                        processing_time=0.0,
                        model_version="error",
                        model_parameters=self.model_parameters,
                        prompt_hash=self._compute_prompt_hash(batch[j]),
                        timestamp=datetime.now(),
                        from_cache=False
                    )
                    all_responses.append(error_response)
                else:
                    all_responses.append(response)
        
        self.logger.info(f"Completed batch generation. Cache hits: {self.cache_hits}, misses: {self.cache_misses}")
        return all_responses
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """
        Get cache performance statistics.
        
        Returns:
            Dictionary with cache statistics
        """
        total_cache_requests = self.cache_hits + self.cache_misses
        hit_rate = (self.cache_hits / total_cache_requests * 100) if total_cache_requests > 0 else 0
        
        return {
            'cache_hits': self.cache_hits,
            'cache_misses': self.cache_misses,
            'hit_rate_percent': round(hit_rate, 2),
            'total_requests': self.total_requests,
            'cache_enabled': self.enable_cache
        }
    
    def clear_cache(self) -> int:
        """
        Clear all cached responses.
        
        Returns:
            Number of cache entries cleared
        """
        try:
            result = db_manager.execute_update("DELETE FROM api_cache")
            self.logger.info(f"Cleared {result} cache entries")
            
            # Reset cache statistics
            self.cache_hits = 0
            self.cache_misses = 0
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error clearing cache: {e}")
            return 0


# Convenience function for creating client
def create_gemini_client(model_name: str = "gemini-flash-latest",
                        enable_cache: bool = True,
                        **model_params) -> GeminiClient:
    """
    Create and configure Gemini client with credentials from environment.
    
    Args:
        model_name: Gemini model name
        enable_cache: Whether to enable response caching
        **model_params: Model parameters to override defaults
        
    Returns:
        Configured GeminiClient instance
    """
    # Load credentials
    security_manager = SecurityManager()
    credentials = security_manager.load_api_credentials()
    
    # Create model parameters
    model_parameters = ModelParameters(**model_params)
    
    # Create and return client
    return GeminiClient(
        credentials=credentials,
        model_name=model_name,
        model_parameters=model_parameters,
        enable_cache=enable_cache
    )