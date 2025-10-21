"""
Qwen3-8B API client as a drop-in replacement for Gemini.
Maintains the same interface as GeminiClient while using optimized Qwen3-8B locally.
"""

import asyncio
import hashlib
import json
import logging
import time
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict
import openai

from ..security.credential_manager import SecurityManager, APICredentials
from ..database.db_manager import db_manager


@dataclass
class ModelParameters:
    """Container for Qwen3 model parameters (compatible with Gemini interface)."""
    temperature: float = 0.0  # Deterministic for best results
    top_p: float = 0.95
    top_k: int = 40  # Not used by OpenAI API but kept for compatibility
    max_output_tokens: int = 512  # Optimized for focused responses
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
    """Container for API response with metadata (compatible with Gemini interface)."""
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
    """Rate limiter for local API calls (minimal since it's local)."""
    
    def __init__(self, requests_per_minute: int = 300, max_retries: int = 3):
        """Initialize rate limiter with higher limits for local API."""
        self.requests_per_minute = requests_per_minute
        self.max_retries = max_retries
        self.min_interval = 60.0 / requests_per_minute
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
        base_delay = 0.5  # Shorter delays for local API
        max_delay = 10.0
        delay = min(base_delay * (2 ** attempt), max_delay)
        return delay


class Qwen3Client:
    """
    Qwen3-8B client that replaces GeminiClient with identical interface.
    
    Features:
    - Drop-in replacement for GeminiClient
    - Same caching and tracking capabilities
    - Optimized prompts for Qwen3-8B
    - Perfect JSON compliance
    - Local execution (no API costs)
    """
    
    def __init__(self, 
                 credentials: Optional[APICredentials] = None,
                 model_name: str = "qwen/qwen3-8b",
                 model_parameters: Optional[ModelParameters] = None,
                 enable_cache: bool = True,
                 base_url: str = None):
        """
        Initialize Qwen3 client.
        
        Args:
            credentials: API credentials (kept for compatibility, not used)
            model_name: Qwen3 model name
            model_parameters: Model parameters (uses optimized defaults)
            enable_cache: Whether to enable response caching
            base_url: LM Studio server URL (if None, reads from QWEN3_BASE_URL env var)
        """
        import os
        
        # Get base URL from environment if not provided
        if base_url is None:
            base_url = os.getenv("QWEN3_BASE_URL", "http://192.168.0.109:1234")
            
        self.credentials = credentials
        self.model_name = model_name
        self.model_parameters = model_parameters or ModelParameters()
        self.enable_cache = enable_cache
        self.base_url = base_url
        
        # Initialize OpenAI client for LM Studio
        self.client = openai.OpenAI(
            base_url=f"{base_url}/v1",
            api_key="lm-studio"  # LM Studio doesn't require real API key
        )
        
        # Initialize rate limiter
        self.rate_limiter = RateLimiter(
            requests_per_minute=300,  # Higher limit for local API
            max_retries=3
        )
        
        # Initialize logging
        self.logger = logging.getLogger(__name__)
        
        # Cache statistics
        self.cache_hits = 0
        self.cache_misses = 0
        self.total_requests = 0
        
        # Store model info on initialization
        self._store_model_version_info()
        
        self.logger.info(f"Qwen3 client initialized: {base_url} -> {model_name}")
        
    def get_model_info(self) -> Dict[str, Any]:
        """Get comprehensive model information."""
        return {
            'model_name': self.model_name,
            'display_name': 'Qwen3-8B Optimized',
            'description': 'Qwen3-8B model optimized for Yelp review classification',
            'version': 'qwen3-8b-optimized',
            'input_token_limit': 32768,
            'output_token_limit': 2048,
            'supported_generation_methods': ['generateContent'],
            'temperature_range': {'min': 0.0, 'max': 1.0},
            'top_p_range': {'min': 0.0, 'max': 1.0},
            'top_k_range': {'min': 1, 'max': 100},
            'retrieved_at': datetime.now().isoformat(),
            'local_deployment': True,
            'cost_per_request': 0.0
        }
    
    def get_current_parameters(self) -> Dict[str, Any]:
        """Get all current model parameters."""
        return self.model_parameters.to_dict()
    
    def set_parameters(self, **params) -> None:
        """Set model parameters."""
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
            model_version = model_info.get('version', 'qwen3-8b-optimized')
            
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
        model_version = self.get_model_info().get('version', 'qwen3-8b-optimized')
        
        cache_key_data = f"{prompt_hash}-{params_hash}-{model_version}"
        return hashlib.sha256(cache_key_data.encode()).hexdigest()
    
    def get_cached_response(self, prompt: str) -> Optional[APIResponse]:
        """Get cached response for prompt if available."""
        if not self.enable_cache:
            return None
        
        try:
            prompt_hash = self._compute_prompt_hash(prompt)
            model_version = self.get_model_info().get('version', 'qwen3-8b-optimized')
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
        """Cache API response."""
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
    
    def _optimize_prompt_for_qwen3(self, prompt: str) -> Tuple[str, str]:
        """
        Optimize prompt for Qwen3-8B and extract system message.
        
        Returns:
            Tuple of (optimized_prompt, system_message)
        """
        # System message for Qwen3
        system_message = """You are a Yelp review classifier. Do not use <think> tags. Do not show reasoning process.
Respond with ONLY valid JSON in the exact format requested. No explanations, no markdown, no additional text - just pure JSON.
Follow the format precisely and directly."""
        
        # Add /no_think to disable thinking mode
        if not prompt.strip().endswith('/no_think'):
            prompt = prompt.strip() + '\n\n/no_think'
        
        return prompt, system_message
    
    async def generate_response(self, 
                              prompt: str, 
                              use_cache: bool = True,
                              **kwargs) -> APIResponse:
        """
        Generate response from Qwen3 API with caching and optimization.
        
        Args:
            prompt: Input prompt
            use_cache: Whether to check cache first and store response
            **kwargs: Additional model parameters
            
        Returns:
            APIResponse containing the response and metadata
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
        
        # Optimize prompt for Qwen3
        optimized_prompt, system_message = self._optimize_prompt_for_qwen3(prompt)
        
        # Merge parameters with optimized defaults
        generation_config = self.model_parameters.to_dict()
        generation_config.update(kwargs)
        
        # Remove unsupported parameters and use OpenAI format
        openai_params = {
            'temperature': generation_config.get('temperature', 0.0),
            'top_p': generation_config.get('top_p', 0.95),
            'max_tokens': generation_config.get('max_output_tokens', 512)
        }
        
        # Retry logic with exponential backoff
        last_exception = None
        for attempt in range(self.rate_limiter.max_retries + 1):
            try:
                start_time = time.time()
                
                # Prepare messages
                messages = [
                    {"role": "system", "content": system_message},
                    {"role": "user", "content": optimized_prompt}
                ]
                
                # Make API call
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    **openai_params
                )
                
                processing_time = time.time() - start_time
                
                # Extract response text
                response_text = response.choices[0].message.content.strip()
                
                # Create APIResponse
                api_response = APIResponse(
                    raw_response=response_text,
                    processing_time=processing_time,
                    model_version=self.get_model_info().get('version', 'qwen3-8b-optimized'),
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
                
            except Exception as e:
                last_exception = e
                if attempt < self.rate_limiter.max_retries:
                    delay = self.rate_limiter.get_backoff_delay(attempt)
                    self.logger.warning(f"API error, retrying in {delay}s: {e}")
                    await asyncio.sleep(delay)
                else:
                    self.logger.error(f"API call failed after {self.rate_limiter.max_retries} retries: {e}")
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
        """Get cache performance statistics."""
        total_cache_requests = self.cache_hits + self.cache_misses
        hit_rate = (self.cache_hits / total_cache_requests * 100) if total_cache_requests > 0 else 0
        
        return {
            'cache_hits': self.cache_hits,
            'cache_misses': self.cache_misses,
            'hit_rate_percent': round(hit_rate, 2),
            'total_requests': self.total_requests,
            'cache_enabled': self.enable_cache,
            'model_type': 'Qwen3-8B Local'
        }
    
    def clear_cache(self) -> int:
        """Clear all cached responses."""
        try:
            result = db_manager.execute_update("DELETE FROM api_cache WHERE model_version LIKE '%qwen3%'")
            self.logger.info(f"Cleared {result} Qwen3 cache entries")
            
            # Reset cache statistics
            self.cache_hits = 0
            self.cache_misses = 0
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error clearing cache: {e}")
            return 0


# Convenience function for creating client (replaces create_gemini_client)
def create_qwen3_client(model_name: str = "qwen/qwen3-8b",
                       enable_cache: bool = True,
                       base_url: str = None,
                       **model_params) -> Qwen3Client:
    """
    Create and configure Qwen3 client as Gemini replacement.
    
    Args:
        model_name: Qwen3 model name
        enable_cache: Whether to enable response caching
        base_url: LM Studio server URL (if None, reads from QWEN3_BASE_URL env var)
        **model_params: Model parameters to override defaults
        
    Returns:
        Configured Qwen3Client instance
    """
    import os
    
    # Get base URL from environment if not provided
    if base_url is None:
        base_url = os.getenv("QWEN3_BASE_URL", "http://192.168.0.109:1234")
    
    # Create model parameters with optimized defaults
    model_parameters = ModelParameters(**model_params)
    
    # Create and return client
    return Qwen3Client(
        model_name=model_name,
        model_parameters=model_parameters,
        enable_cache=enable_cache,
        base_url=base_url
    )


# Alias for backward compatibility
create_gemini_client = create_qwen3_client