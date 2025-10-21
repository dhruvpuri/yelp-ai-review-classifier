"""
Gemini Client - Now powered by Qwen3-8B

This module maintains the original GeminiClient interface while using
Qwen3-8B as the backend. This allows seamless integration without
changing any existing code.
"""

import logging
from typing import Dict, List, Optional, Any
from datetime import datetime

# Import the Qwen3 client as the backend
from .qwen3_client import (
    Qwen3Client, 
    ModelParameters, 
    APIResponse,
    create_qwen3_client
)
from ..security.credential_manager import SecurityManager, APICredentials

logger = logging.getLogger(__name__)


class GeminiClient:
    """
    GeminiClient interface powered by Qwen3-8B.
    
    This class maintains the exact same interface as the original GeminiClient
    but uses Qwen3-8B as the backend for superior performance and zero cost.
    
    All existing code will work without modification.
    """
    
    def __init__(self, 
                 credentials: Optional[APICredentials] = None,
                 model_name: str = "qwen/qwen3-8b",
                 model_parameters: Optional[Dict[str, Any]] = None,
                 enable_cache: bool = True,
                 base_url: str = None):
        """
        Initialize GeminiClient (now powered by Qwen3).
        
        Args:
            credentials: API credentials (kept for compatibility)
            model_name: Model name (defaults to Qwen3-8B)
            model_parameters: Model parameters
            enable_cache: Whether to enable caching
            base_url: LM Studio server URL (if None, reads from QWEN3_BASE_URL env var)
        """
        import os
        
        # Get base URL from environment if not provided
        if base_url is None:
            base_url = os.getenv("QWEN3_BASE_URL", "http://192.168.0.109:1234")
        # Convert model parameters to Qwen3 format
        if model_parameters:
            qwen3_params = ModelParameters(
                temperature=model_parameters.get('temperature', 0.0),
                top_p=model_parameters.get('top_p', 0.95),
                top_k=model_parameters.get('top_k', 40),
                max_output_tokens=model_parameters.get('max_output_tokens', 512),
                candidate_count=model_parameters.get('candidate_count', 1),
                stop_sequences=model_parameters.get('stop_sequences')
            )
        else:
            qwen3_params = ModelParameters()
        
        # Initialize Qwen3 client as backend
        self._qwen3_client = Qwen3Client(
            credentials=credentials,
            model_name=model_name,
            model_parameters=qwen3_params,
            enable_cache=enable_cache,
            base_url=base_url
        )
        
        logger.info("GeminiClient initialized (powered by Qwen3-8B)")
    
    # Delegate all methods to Qwen3 client
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        info = self._qwen3_client.get_model_info()
        # Update display name to show it's replacing Gemini
        info['display_name'] = 'Qwen3-8B (Gemini Replacement)'
        info['description'] = 'Qwen3-8B model replacing Gemini with superior performance'
        return info
    
    def get_current_parameters(self) -> Dict[str, Any]:
        """Get current model parameters."""
        return self._qwen3_client.get_current_parameters()
    
    def set_parameters(self, **params) -> None:
        """Set model parameters."""
        self._qwen3_client.set_parameters(**params)
    
    def get_cached_response(self, prompt: str) -> Optional[APIResponse]:
        """Get cached response."""
        return self._qwen3_client.get_cached_response(prompt)
    
    def cache_response(self, prompt: str, response: APIResponse) -> None:
        """Cache response."""
        self._qwen3_client.cache_response(prompt, response)
    
    async def generate_response(self, 
                              prompt: str, 
                              use_cache: bool = True,
                              **kwargs) -> APIResponse:
        """Generate response."""
        return await self._qwen3_client.generate_response(prompt, use_cache, **kwargs)
    
    async def batch_generate(self, 
                           prompts: List[str], 
                           batch_size: int = 10,
                           max_concurrent: int = 5,
                           use_cache: bool = True) -> List[APIResponse]:
        """Generate batch responses."""
        return await self._qwen3_client.batch_generate(
            prompts, batch_size, max_concurrent, use_cache
        )
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        stats = self._qwen3_client.get_cache_stats()
        stats['backend'] = 'Qwen3-8B (Gemini Replacement)'
        return stats
    
    def clear_cache(self) -> int:
        """Clear cache."""
        return self._qwen3_client.clear_cache()
    
    # Additional properties for compatibility
    @property
    def model_parameters(self) -> ModelParameters:
        """Get model parameters object."""
        return self._qwen3_client.model_parameters
    
    @property
    def cache_hits(self) -> int:
        """Get cache hits count."""
        return self._qwen3_client.cache_hits
    
    @property
    def cache_misses(self) -> int:
        """Get cache misses count."""
        return self._qwen3_client.cache_misses
    
    @property
    def total_requests(self) -> int:
        """Get total requests count."""
        return self._qwen3_client.total_requests


def create_gemini_client(model_name: str = "qwen/qwen3-8b",
                        enable_cache: bool = True,
                        base_url: str = None,
                        **model_params) -> GeminiClient:
    """
    Create GeminiClient (now powered by Qwen3-8B).
    
    This function maintains the same interface as before but creates
    a Qwen3-powered client instead of using Google's Gemini API.
    
    Args:
        model_name: Model name (defaults to Qwen3-8B)
        enable_cache: Whether to enable caching
        base_url: LM Studio server URL (if None, reads from QWEN3_BASE_URL env var)
        **model_params: Model parameters
        
    Returns:
        GeminiClient instance powered by Qwen3-8B
    """
    import os
    
    # Get base URL from environment if not provided
    if base_url is None:
        base_url = os.getenv("QWEN3_BASE_URL", "http://192.168.0.109:1234")
    
    logger.info("Creating GeminiClient (powered by Qwen3-8B)")
    
    return GeminiClient(
        model_name=model_name,
        model_parameters=model_params,
        enable_cache=enable_cache,
        base_url=base_url
    )


# Legacy compatibility - these functions now create Qwen3 clients
def initialize_gemini_client(**kwargs) -> GeminiClient:
    """Initialize Gemini client (legacy compatibility)."""
    return create_gemini_client(**kwargs)


def get_default_model_parameters() -> Dict[str, Any]:
    """Get default model parameters optimized for Qwen3."""
    return {
        'temperature': 0.0,  # Deterministic for best results
        'top_p': 0.95,
        'top_k': 40,
        'max_output_tokens': 512,  # Optimized for focused responses
        'candidate_count': 1
    }


# Module-level logger message
logger.info("Gemini Client module loaded - now powered by Qwen3-8B for superior performance and zero cost!")