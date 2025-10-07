# Model Switching Guide

This document explains how to switch between different AI models in the Yelp Review AI System.

## Overview

The system is designed with **model-agnostic architecture**, making it relatively easy to switch between different AI providers and models. The core evaluation, experiment logic, and data management components remain unchanged when switching models.

## Easy Switches (Minimal Changes)

### Google Models (Gemini Family)
**Effort Level:** ⭐ Trivial

For switching between Gemini variants, you only need to change the `model_name` parameter:

```python
# Current
client = create_gemini_client(model_name="gemini-flash-latest")

# Switch to other Gemini models
client = create_gemini_client(model_name="gemini-pro")
client = create_gemini_client(model_name="gemini-1.5-pro") 
client = create_gemini_client(model_name="gemini-1.5-flash")
```

**What stays the same:**
- Same API authentication
- Same response format
- Same rate limiting
- Same safety settings

## Moderate Changes Required

### OpenAI Models (GPT-4, GPT-3.5)
**Effort Level:** ⭐⭐ Easy

**Steps required:**

1. **Create new API client** (`src/api/openai_client.py`):
```python
import openai
from .gemini_client import APIResponse, ModelParameters  # Reuse interfaces

class OpenAIClient:
    def __init__(self, credentials, model_name="gpt-4", model_parameters=None, enable_cache=True):
        self.model_name = model_name
        self.model_parameters = model_parameters or ModelParameters()
        self.enable_cache = enable_cache
        openai.api_key = credentials.openai_api_key
    
    async def generate_response(self, prompt: str, **kwargs) -> APIResponse:
        # OpenAI API call implementation
        response = await openai.ChatCompletion.acreate(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.model_parameters.temperature,
            max_tokens=self.model_parameters.max_output_tokens
        )
        
        return APIResponse(
            raw_response=response.choices[0].message.content,
            processing_time=0.0,  # Calculate actual time
            model_version=self.model_name,
            model_parameters=self.model_parameters,
            prompt_hash=self._compute_prompt_hash(prompt),
            timestamp=datetime.now(),
            from_cache=False
        )
    
    # Implement other required methods: batch_generate, get_cache_stats, etc.
```

2. **Update credentials** in `.env` file:
```bash
# Existing Gemini
GEMINI_API_KEY=your_gemini_key

# Add OpenAI
OPENAI_API_KEY=your_openai_key
```

3. **Update security manager** (`src/security/credential_manager.py`):
```python
@dataclass
class APICredentials:
    gemini_api_key: str
    openai_api_key: str = ""  # Add this field
    # ... other fields
```

4. **Create factory function** for easy switching:
```python
# src/api/model_factory.py
def create_client(provider="gemini", model_name=None, **kwargs):
    if provider == "gemini":
        return create_gemini_client(model_name or "gemini-flash-latest", **kwargs)
    elif provider == "openai":
        return create_openai_client(model_name or "gpt-4", **kwargs)
    else:
        raise ValueError(f"Unsupported provider: {provider}")
```

5. **Update demo scripts**:
```python
# In demo_classification_experiments_conservative.py
from src.api.model_factory import create_client

# Easy switching
client = create_client(provider="openai", model_name="gpt-4")
# OR
client = create_client(provider="gemini", model_name="gemini-pro")
```

### Anthropic Claude, Cohere, etc.
**Effort Level:** ⭐⭐⭐ Moderate

**Additional considerations:**
- Different API authentication methods
- May prefer different prompt formats
- Response parsing might need adjustments
- Different rate limiting requirements

## What Stays the Same (Model-Agnostic Components)

The following components work with **any model** without changes:

### ✅ Core System Components
- **Prompt Templates** (`src/prompts/prompt_templates.py`) - Universal prompt formats
- **Response Parser** (`src/prompts/response_parser.py`) - JSON parsing is universal
- **Evaluation Engine** (`src/evaluation/`) - Model-independent metrics
- **Data Management** (`src/data/`) - No model dependencies
- **Database Storage** (`src/database/`) - All metadata tracking
- **Caching System** - Works with any model responses
- **Experiment Controller** - Just needs different client interface

### ✅ Experiment Types
- Zero-shot classification
- Few-shot classification  
- Chain-of-thought reasoning
- Multi-objective business assistant

### ✅ Evaluation Metrics
- Accuracy, F1-score, confusion matrix
- JSON compliance rates
- Reasoning consistency analysis
- LLM-as-judge evaluation
- Error analysis and categorization

## Implementation Examples

### Quick Gemini Model Switch
```python
# Change from flash to pro model
def create_conservative_gemini_client():
    client = create_gemini_client(
        model_name="gemini-1.5-pro",  # Changed from "gemini-flash-latest"
        enable_cache=True,
        temperature=0.7,
        top_p=0.8,
        top_k=40,
        max_output_tokens=1024
    )
    return client
```

### OpenAI Integration Example
```python
# After implementing OpenAI client
async def run_openai_experiment():
    # Create OpenAI client
    client = create_client(
        provider="openai",
        model_name="gpt-4",
        temperature=0.7,
        max_tokens=1024
    )
    
    # Everything else stays exactly the same!
    controller = ClassificationExperimentController(client)
    
    config = controller.create_experiment_config(
        experiment_name="openai_zero_shot",
        prompt_type="zero_shot",
        sample_size=10
    )
    
    result = await controller.run_experiment(config)
    return result
```

## Model Switch Comparison Table

| Model Switch | API Changes | Credential Changes | Prompt Changes | Parser Changes | Effort Level |
|--------------|-------------|-------------------|----------------|----------------|--------------|
| **Gemini variants** | None | None | None | None | ⭐ Trivial |
| **OpenAI GPT** | New client | Add API key | None | None | ⭐⭐ Easy |
| **Anthropic Claude** | New client | Add API key | Minor tweaks | Minor tweaks | ⭐⭐⭐ Moderate |
| **Cohere** | New client | Add API key | Format changes | Format changes | ⭐⭐⭐ Moderate |
| **Local models** | New client | None | Major changes | Major changes | ⭐⭐⭐⭐ More work |

## Best Practices for Model Switching

### 1. **Interface Consistency**
Ensure new API clients implement the same interface as `GeminiClient`:
- `generate_response()` method
- `batch_generate()` method  
- `get_cache_stats()` method
- Same `APIResponse` return format

### 2. **Configuration Management**
Use environment variables for model selection:
```bash
# .env
DEFAULT_MODEL_PROVIDER=gemini
DEFAULT_MODEL_NAME=gemini-flash-latest

# Switch to OpenAI
DEFAULT_MODEL_PROVIDER=openai
DEFAULT_MODEL_NAME=gpt-4
```

### 3. **Testing Strategy**
When switching models:
1. Run `test_api_connection.py` equivalent for new model
2. Test with minimal samples first (1-3 reviews)
3. Verify JSON compliance rates
4. Check evaluation metrics consistency
5. Validate caching and provenance tracking

### 4. **Rate Limiting**
Different models have different rate limits:
- **Gemini**: 60 RPM (free tier), 1000+ RPM (paid)
- **OpenAI**: 3 RPM (free), 3500+ RPM (paid)
- **Claude**: Varies by tier

Adjust `RateLimiter` settings accordingly.

## Future Model Integration Checklist

When adding a new model provider:

- [ ] Create new API client class (`src/api/{provider}_client.py`)
- [ ] Add credentials to `APICredentials` dataclass
- [ ] Update `.env.example` with new API key format
- [ ] Add provider to model factory function
- [ ] Test with minimal samples
- [ ] Update this documentation
- [ ] Add provider-specific rate limiting settings
- [ ] Test all experiment types (zero-shot, few-shot, chain-of-thought, multi-objective)
- [ ] Verify caching and provenance tracking work correctly

## Troubleshooting Common Issues

### JSON Parsing Errors
Some models format JSON differently:
- **Gemini**: Uses markdown code blocks ` ```json ... ``` `
- **OpenAI**: Usually returns plain JSON
- **Claude**: May use different formatting

Update `ResponseParser.extract_json_from_response()` if needed.

### Rate Limiting
If you get rate limit errors:
1. Reduce `requests_per_minute` in `RateLimiter`
2. Increase `batch_size` wait times
3. Add longer delays between experiments

### Authentication Issues
Ensure API keys are correctly set:
```python
# Test API connectivity
from src.security.credential_manager import SecurityManager
security_manager = SecurityManager()
credentials = security_manager.load_api_credentials()
print(f"Gemini key: {credentials.gemini_api_key[:10]}...")
```

## Conclusion

The Yelp Review AI System's modular architecture makes model switching straightforward. The separation between API clients, prompt templates, evaluation logic, and data management ensures that most of your work remains unchanged when switching models.

For most use cases, you'll only need to:
1. Create a new API client following the existing interface
2. Add new credentials
3. Test with minimal samples

The entire evaluation framework, experiment types, and analysis capabilities transfer seamlessly to any new model.