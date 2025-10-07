# Reproducibility and Usage Documentation

**Generated**: October 7, 2025  
**Project**: Yelp Review AI System  
**Purpose**: Complete reproducibility and usage guide

---

## Quick Start Guide

### 1. Environment Setup
```bash
# Clone and setup
git clone [repository-url]
cd yelp-review-ai-system
pip install -r requirements.txt

# Configure environment
cp .env.template .env
# Edit .env with your Google Gemini API key
```

### 2. Verify Installation
```python
from src.config.settings import config_manager
from src.database.db_manager import db_manager

print("✅ Configuration loaded successfully")
print(f"✅ Database initialized at: {config_manager.database_config.db_path}")
```

### 3. Run Basic Classification
```python
from src.main import YelpReviewAI

# Initialize system
ai_system = YelpReviewAI()

# Classify single review
result = ai_system.classify_review("Great food and excellent service!")
print(f"Rating: {result['stars']} stars")
print(f"Explanation: {result['explanation']}")
```

---

## Complete Experiment Reproduction

### Reproduce All Experiments
```python
from src.experiments.experiment_orchestrator import ExperimentOrchestrator

# Initialize orchestrator
orchestrator = ExperimentOrchestrator()

# Run comprehensive comparison (reproduces all main results)
results = orchestrator.run_comprehensive_comparison(
    sample_size=200,
    random_seed=42,
    cache_enabled=True
)

print(f"Experiments completed: {len(results)}")
```

### Reproduce Specific Experiments

#### Zero-Shot Classification
```python
# Run zero-shot experiment
zero_shot_results = orchestrator.run_zero_shot_experiment(
    sample_size=50,
    prompt_type="zero_shot_simple"
)
```

#### Chain-of-Thought Reasoning
```python
# Run chain-of-thought experiment
cot_results = orchestrator.run_chain_of_thought_experiment(
    sample_size=50,
    reasoning_depth="detailed"
)
```

#### Multi-Objective Business Assistant
```python
# Run multi-objective experiment (note: currently has issues)
multi_results = orchestrator.run_multi_objective_experiment(
    sample_size=20,  # Smaller sample due to complexity
    include_business_response=True
)
```

---

## Advanced Usage Examples

### Custom Prompt Development
```python
from src.prompts.prompt_engine import PromptEngine

engine = PromptEngine()

# Create custom zero-shot prompt
custom_prompt = engine.create_zero_shot_prompt(
    review_text="The food was amazing but service was slow",
    include_reasoning=True,
    output_format="detailed_json"
)

# Create few-shot prompt with custom examples
few_shot_prompt = engine.create_few_shot_prompt(
    review_text="Mixed experience overall",
    examples=[
        {"review": "Great food!", "stars": 5, "explanation": "Very positive"},
        {"review": "Terrible service", "stars": 1, "explanation": "Very negative"},
        {"review": "It was okay", "stars": 3, "explanation": "Neutral sentiment"}
    ]
)
```

### Batch Processing
```python
from src.data.data_manager import DataManager

# Load batch of reviews
data_manager = DataManager()
reviews_batch = data_manager.load_yelp_data(sample_size=100)

# Process batch
results = []
for review in reviews_batch:
    result = ai_system.classify_review(review['text'])
    results.append({
        'review_id': review['id'],
        'predicted_stars': result['stars'],
        'actual_stars': review['stars'],
        'explanation': result['explanation']
    })

# Calculate batch accuracy
accuracy = sum(1 for r in results if r['predicted_stars'] == r['actual_stars']) / len(results)
print(f"Batch accuracy: {accuracy:.3f}")
```

### Adversarial Testing
```python
from src.evaluation.adversarial_tester import AdversarialTester

# Initialize adversarial tester
tester = AdversarialTester()

# Generate adversarial examples
original_review = "The food was excellent and service was great!"
adversarial_examples = tester.generate_adversarial_examples(
    original_review,
    perturbation_types=['typos', 'sarcasm', 'negation'],
    num_examples=5
)

# Test robustness
for example in adversarial_examples:
    original_result = ai_system.classify_review(example['original'])
    perturbed_result = ai_system.classify_review(example['perturbed'])
    
    print(f"Original: {original_result['stars']} stars")
    print(f"Perturbed: {perturbed_result['stars']} stars")
    print(f"Robust: {original_result['stars'] == perturbed_result['stars']}")
```

---

## Report Generation

### Generate Comprehensive Reports
```python
from src.reporting.report_generator import ReportGenerator

generator = ReportGenerator()

# Generate experiment summary report
summary_report = generator.generate_experiment_summary(
    experiment_ids=[1, 2, 3, 4, 5],
    include_visualizations=True
)

# Generate comparative analysis
comparison_report = generator.generate_comparative_analysis(
    experiments=['zero_shot', 'few_shot', 'chain_of_thought'],
    metrics=['accuracy', 'f1_score', 'json_compliance']
)

print(f"Reports saved to: {generator.output_directory}")
```

### Generate Final Comprehensive Report
```python
from src.reporting.final_report_generator import FinalReportGenerator

final_generator = FinalReportGenerator()

# Generate complete final report
final_report_path = final_generator.generate_final_report()
print(f"Final report: {final_report_path}")

# Generate visualization analysis
viz_report_path = final_generator.generate_visualization_report()
print(f"Visualization report: {viz_report_path}")
```

---

## Configuration Management

### Environment Variables
```bash
# Required configuration
GEMINI_API_KEY=your_actual_api_key_here

# Optional configuration with defaults
DEFAULT_SAMPLE_SIZE=200
USE_CACHE=true
LOG_LEVEL=INFO
DATABASE_PATH=data/experiments.db
BATCH_SIZE=10
MAX_CONCURRENT_REQUESTS=5
```

### Programmatic Configuration
```python
from src.config.settings import config_manager

# Access configuration
api_config = config_manager.api_config
experiment_config = config_manager.experiment_config
database_config = config_manager.database_config

# Modify configuration (for testing)
config_manager.experiment_config.default_sample_size = 50
config_manager.api_config.use_cache = False
```

---

## Database Operations

### Query Experiment Results
```python
from src.database.db_manager import db_manager

# Get all experiments
experiments = db_manager.get_all_experiments()

# Get specific experiment results
experiment_id = 1
results = db_manager.get_experiment_results(experiment_id)

# Get performance metrics
metrics = db_manager.calculate_experiment_metrics(experiment_id)
print(f"Accuracy: {metrics['accuracy']:.3f}")
print(f"F1 Score: {metrics['macro_f1']:.3f}")
```

### Export Data
```python
# Export to JSON
json_data = db_manager.export_experiment_to_json(experiment_id)

# Export to CSV
csv_path = db_manager.export_experiment_to_csv(experiment_id, "results.csv")

# Export all experiments
all_data = db_manager.export_all_experiments()
```

---

## Testing and Validation

### Run Test Suite
```bash
# Run all tests
pytest tests/ -v

# Run specific test categories
pytest tests/test_api/ -v
pytest tests/test_prompts/ -v
pytest tests/test_evaluation/ -v
pytest tests/test_database/ -v
```

### Validation Scripts
```bash
# Validate complete workflow
python test_orchestration_validation.py

# Test report generation
python test_report_generator.py

# Validate adversarial robustness
python demo_adversarial_experiments.py

# Test domain shift analysis
python demo_domain_shift_quick.py
```

### Manual Validation
```python
# Validate metrics calculation
from src.evaluation.evaluation_engine import EvaluationEngine

evaluator = EvaluationEngine()

# Test with known data
predictions = [5, 4, 3, 2, 1]
ground_truth = [5, 4, 3, 2, 1]

accuracy = evaluator.calculate_accuracy(predictions, ground_truth)
assert accuracy == 1.0, "Perfect predictions should have 100% accuracy"

f1_score = evaluator.calculate_macro_f1(predictions, ground_truth)
print(f"Macro F1: {f1_score:.3f}")
```

---

## Troubleshooting

### Common Issues

#### API Key Problems
```python
# Verify API key configuration
import os
from src.api.gemini_client import GeminiClient

api_key = os.getenv('GEMINI_API_KEY')
if not api_key:
    print("❌ GEMINI_API_KEY not set in environment")
else:
    print("✅ API key configured")
    
# Test API connection
client = GeminiClient()
try:
    test_response = client.test_connection()
    print("✅ API connection successful")
except Exception as e:
    print(f"❌ API connection failed: {e}")
```

#### Database Issues
```python
# Check database status
from src.database.db_manager import db_manager

try:
    db_manager.verify_database_integrity()
    print("✅ Database integrity verified")
except Exception as e:
    print(f"❌ Database issue: {e}")
    
    # Reinitialize database if needed
    db_manager.initialize_database(force_recreate=True)
    print("✅ Database reinitialized")
```

#### Memory Issues
```python
# For memory-constrained environments
config_manager.experiment_config.default_sample_size = 50
config_manager.experiment_config.batch_size = 5
config_manager.api_config.max_concurrent_requests = 2

print("✅ Configuration adjusted for low-memory environment")
```

### Debug Information
```python
# Enable debug logging
import logging
logging.basicConfig(level=logging.DEBUG)

# Check system status
from src.main import YelpReviewAI

ai_system = YelpReviewAI()
status = ai_system.get_system_status()

print("System Status:")
for component, status in status.items():
    print(f"  {component}: {'✅' if status else '❌'}")
```

---

## Performance Optimization

### Caching Strategies
```python
# Enable aggressive caching for development
config_manager.api_config.use_cache = True
config_manager.api_config.cache_ttl_hours = 24

# Clear cache if needed
from src.api.gemini_client import GeminiClient
client = GeminiClient()
client.clear_cache()
```

### Batch Processing Optimization
```python
# Optimize for throughput
config_manager.experiment_config.batch_size = 20
config_manager.api_config.max_concurrent_requests = 10

# Optimize for rate limits
config_manager.experiment_config.batch_size = 5
config_manager.api_config.max_concurrent_requests = 2
config_manager.api_config.request_delay_seconds = 1.0
```

---

## Integration Examples

### Web API Integration
```python
from flask import Flask, request, jsonify
from src.main import YelpReviewAI

app = Flask(__name__)
ai_system = YelpReviewAI()

@app.route('/classify', methods=['POST'])
def classify_review():
    data = request.get_json()
    review_text = data.get('review_text', '')
    
    try:
        result = ai_system.classify_review(review_text)
        return jsonify({
            'success': True,
            'stars': result['stars'],
            'explanation': result['explanation']
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

if __name__ == '__main__':
    app.run(debug=True)
```

### Batch Processing Service
```python
import asyncio
from concurrent.futures import ThreadPoolExecutor
from src.main import YelpReviewAI

class BatchProcessor:
    def __init__(self, max_workers=5):
        self.ai_system = YelpReviewAI()
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
    
    async def process_batch(self, reviews):
        loop = asyncio.get_event_loop()
        
        tasks = [
            loop.run_in_executor(
                self.executor, 
                self.ai_system.classify_review, 
                review['text']
            )
            for review in reviews
        ]
        
        results = await asyncio.gather(*tasks)
        return results

# Usage
async def main():
    processor = BatchProcessor()
    reviews = [{'text': 'Great food!'}, {'text': 'Terrible service'}]
    results = await processor.process_batch(reviews)
    print(f"Processed {len(results)} reviews")

# Run with: asyncio.run(main())
```

---

## File Locations and Structure

### Key Files
- **Main Entry Point**: `src/main.py`
- **Configuration**: `src/config/settings.py`
- **API Client**: `src/api/gemini_client.py`
- **Experiment Orchestrator**: `src/experiments/experiment_orchestrator.py`
- **Report Generator**: `src/reporting/report_generator.py`
- **Database Manager**: `src/database/db_manager.py`

### Output Locations
- **Experiment Results**: `outputs/`
- **Generated Reports**: `outputs/`
- **Application Logs**: `logs/`
- **Database**: `data/experiments.db`
- **Documentation**: `docs/`

### Configuration Files
- **Environment Variables**: `.env`
- **Requirements**: `requirements.txt`
- **Test Configuration**: `pytest.ini`

---

**Documentation Complete**: October 7, 2025  
**Status**: Ready for production use  
**Next Steps**: Convert markdown files to Word format as needed