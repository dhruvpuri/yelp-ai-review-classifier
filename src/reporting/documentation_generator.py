"""
Documentation Generator for Yelp Review AI System

This module generates comprehensive code documentation, usage examples,
and API documentation for reproducibility.
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional
import inspect
import ast

from ..config.settings import config_manager


class DocumentationGenerator:
    """Generate comprehensive documentation and usage examples"""
    
    def __init__(self):
        self.output_dir = Path("docs")
        self.output_dir.mkdir(exist_ok=True)
        self.src_dir = Path("src")
        
    def generate_complete_documentation(self) -> Dict[str, str]:
        """Generate all documentation files"""
        print("Generating complete documentation package...")
        
        docs = {}
        docs['api_docs'] = self.generate_api_documentation()
        docs['usage_guide'] = self.generate_usage_guide()
        docs['examples'] = self.generate_code_examples()
        docs['troubleshooting'] = self.generate_troubleshooting_guide()
        
        return docs
    
    def generate_api_documentation(self) -> str:
        """Generate API documentation"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        doc_path = self.output_dir / f"api_documentation_{timestamp}.md"
        
        content = self._create_api_docs_content()
        
        with open(doc_path, 'w', encoding='utf-8') as f:
            f.write(content)
            
        print(f"API documentation saved to: {doc_path}")
        return str(doc_path)    

    def _create_api_docs_content(self) -> str:
        """Create API documentation content"""
        return """# API Documentation

## Core Components

### GeminiClient
Main API client for Google Gemini integration.

```python
from src.api.gemini_client import GeminiClient

client = GeminiClient()
response = await client.generate_response(prompt, model_config)
```

### DataManager
Handles dataset loading and preprocessing.

```python
from src.data.data_manager import DataManager

data_manager = DataManager()
reviews = data_manager.load_yelp_data(sample_size=100)
```

### PromptEngine
Creates and manages prompt templates.

```python
from src.prompts.prompt_engine import PromptEngine

engine = PromptEngine()
prompt = engine.create_zero_shot_prompt(review_text)
```

### EvaluationEngine
Computes metrics and analyzes results.

```python
from src.evaluation.evaluation_engine import EvaluationEngine

evaluator = EvaluationEngine()
metrics = evaluator.calculate_metrics(predictions, ground_truth)
```

## Configuration Management

### Settings
```python
from src.config.settings import config_manager

# Access configuration
api_key = config_manager.api_config.gemini_api_key
sample_size = config_manager.experiment_config.default_sample_size
```

## Database Operations

### Experiment Tracking
```python
from src.database.db_manager import db_manager

# Save experiment
experiment_id = db_manager.save_experiment(config, results)

# Load results
results = db_manager.load_experiment_results(experiment_id)
```
"""
    
    def generate_usage_guide(self) -> str:
        """Generate comprehensive usage guide"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        guide_path = self.output_dir / f"usage_guide_{timestamp}.md"
        
        content = self._create_usage_guide_content()
        
        with open(guide_path, 'w', encoding='utf-8') as f:
            f.write(content)
            
        print(f"Usage guide saved to: {guide_path}")
        return str(guide_path)  
  
    def _create_usage_guide_content(self) -> str:
        """Create usage guide content"""
        return """# Usage Guide

## Quick Start

### 1. Environment Setup
```bash
# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.template .env
# Edit .env with your API key
```

### 2. Basic Classification
```python
from src.main import YelpReviewAI

# Initialize system
ai_system = YelpReviewAI()

# Classify single review
result = ai_system.classify_review("Great food and service!")
print(f"Rating: {result['stars']}")
```

### 3. Run Experiments
```python
from src.experiments.experiment_orchestrator import ExperimentOrchestrator

orchestrator = ExperimentOrchestrator()

# Run zero-shot experiment
results = orchestrator.run_zero_shot_experiment(sample_size=50)

# Run comprehensive comparison
comparison = orchestrator.run_comprehensive_comparison()
```

## Advanced Usage

### Custom Prompts
```python
from src.prompts.prompt_engine import PromptEngine

engine = PromptEngine()

# Create custom prompt
custom_prompt = engine.create_custom_prompt(
    template="Rate this review: {review}",
    examples=["example1", "example2"]
)
```

### Batch Processing
```python
from src.data.data_manager import DataManager

data_manager = DataManager()
reviews = data_manager.load_batch(batch_size=100)

results = []
for review in reviews:
    result = ai_system.classify_review(review['text'])
    results.append(result)
```

### Report Generation
```python
from src.reporting.report_generator import ReportGenerator

generator = ReportGenerator()
report_path = generator.generate_comprehensive_report(experiment_results)
```
"""
    
    def generate_code_examples(self) -> str:
        """Generate code examples documentation"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        examples_path = self.output_dir / f"code_examples_{timestamp}.md"
        
        content = self._create_examples_content()
        
        with open(examples_path, 'w', encoding='utf-8') as f:
            f.write(content)
            
        print(f"Code examples saved to: {examples_path}")
        return str(examples_path)