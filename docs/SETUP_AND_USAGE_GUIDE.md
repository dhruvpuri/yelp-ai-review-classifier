# Yelp Review AI System - Setup and Usage Guide

## Quick Start

### 1. Environment Setup

```bash
# Clone or extract the project
cd yelp-review-ai-system

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.template .env
# Edit .env and add your GEMINI_API_KEY
```

### 2. Verify Installation

```bash
# Test system setup
python run_system.py --validate-setup

# Run comprehensive validation
python test_system_validation.py
```

### 3. Run Your First Experiment

```bash
# Small test experiment
python run_system.py --run-orchestrated --experiment-types zero_shot --sample-size 10

# Full experiment suite
python demo_orchestrated_experiments.py
```

## Detailed Setup Instructions

### Prerequisites

- **Python 3.8+** (tested with Python 3.10.6)
- **Google Gemini API Key** (subscription version recommended)
- **Internet connection** for dataset downloads
- **~2GB disk space** for datasets and outputs

### Step-by-Step Installation

1. **Install Python Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure API Access**
   ```bash
   # Copy template
   cp .env.template .env
   
   # Edit .env file and add:
   GEMINI_API_KEY=your_api_key_here
   ```

3. **Initialize Database**
   ```bash
   # Database is automatically initialized on first run
   python run_system.py --validate-setup
   ```

4. **Verify Setup**
   ```bash
   # Run validation suite
   python test_system_validation.py
   ```

## Usage Examples

### Basic Experiments

#### Zero-Shot Classification
```bash
python demo_classification_experiments_conservative.py
```

#### Few-Shot with Examples
```bash
python run_system.py --run-orchestrated --experiment-types few_shot --sample-size 50
```

#### Chain-of-Thought Reasoning
```bash
python run_system.py --run-orchestrated --experiment-types chain_of_thought --sample-size 30
```

### Advanced Experiments

#### Multi-Objective Business Assistant
```bash
python run_system.py --run-orchestrated --experiment-types multi_objective --sample-size 25
```

#### Domain Shift Testing
```bash
python demo_domain_shift_quick.py
```

#### Adversarial Robustness
```bash
python demo_adversarial_experiments.py
```

#### Comprehensive Suite
```bash
python demo_orchestrated_experiments.py
```

### Report Generation

#### Generate Final Report
```bash
python demo_final_report_generation.py
```

#### Custom Reporting
```bash
python demo_comprehensive_reporting.py
```

## Configuration Options

### Environment Variables (.env)

```bash
# Required
GEMINI_API_KEY=your_api_key_here

# Optional
DATABASE_PATH=data/experiments.db
LOG_LEVEL=INFO
CACHE_ENABLED=true
DEFAULT_SAMPLE_SIZE=200
MAX_CONCURRENT_REQUESTS=5
```

### Command Line Options

```bash
python run_system.py --help

Options:
  --validate-setup          Validate system configuration
  --run-orchestrated        Run orchestrated experiments
  --experiment-types LIST   Comma-separated experiment types
  --sample-size INT         Number of samples per experiment
  --full-sample-size INT    Full dataset sample size
  --experiment-name STR     Custom experiment name
  --output-directory STR    Output directory path
  --log-level LEVEL         Logging level (DEBUG, INFO, WARNING, ERROR)
```

### Experiment Types

- `zero_shot` - Direct classification without examples
- `few_shot` - Classification with example demonstrations
- `chain_of_thought` - Explicit reasoning before classification
- `multi_objective` - Business assistant with multiple outputs
- `domain_shift` - Cross-domain evaluation
- `adversarial` - Robustness testing with perturbed inputs
- `comprehensive` - Full experimental suite

## File Structure

```
yelp-review-ai-system/
├── src/                    # Source code
│   ├── api/               # Google Gemini integration
│   ├── config/            # Configuration management
│   ├── data/              # Dataset handling
│   ├── database/          # Database operations
│   ├── evaluation/        # Metrics and analysis
│   ├── experiments/       # Experiment orchestration
│   ├── prompts/           # Prompt templates
│   ├── reporting/         # Report generation
│   ├── security/          # Security management
│   └── utils/             # Utilities
├── data/                  # Database and cache files
├── data_cache/            # Dataset cache
├── outputs/               # Experiment results and reports
├── logs/                  # System logs
├── demo_*.py              # Demo scripts
├── test_*.py              # Test scripts
├── run_system.py          # Main entry point
├── requirements.txt       # Dependencies
├── .env.template          # Environment template
└── README.md              # Project documentation
```

## Output Files

### Experiment Results
- `outputs/experiment_results_*.json` - Raw experiment data
- `outputs/metrics_summary_*.csv` - Performance metrics
- `outputs/error_analysis_*.json` - Error categorization

### Reports
- `outputs/FINAL_COMPREHENSIVE_REPORT.md` - Complete analysis
- `outputs/REPRODUCIBILITY_GUIDE.md` - Reproduction instructions
- `outputs/SYSTEM_VALIDATION_REPORT.md` - Validation results

### Logs
- `logs/yelp_ai_system.log` - System operation logs
- `logs/experiments.log` - Experiment execution logs
- `logs/api_calls.log` - API interaction logs

## Troubleshooting

### Common Issues

#### 1. Import Errors
```bash
# Use the standalone runner
python run_system.py --validate-setup

# Or run individual demo scripts
python demo_classification_experiments_conservative.py
```

#### 2. API Key Issues
```bash
# Verify API key is set
python -c "import os; print('API Key:', 'SET' if os.getenv('GEMINI_API_KEY') else 'NOT SET')"

# Test API connectivity
python run_system.py --validate-setup
```

#### 3. Database Issues
```bash
# Reset database
rm data/experiments.db
python run_system.py --validate-setup
```

#### 4. Memory Issues
```bash
# Use smaller sample sizes
python run_system.py --run-orchestrated --sample-size 10

# Clear cache
rm -rf data_cache/*
```

### Performance Optimization

#### For Development
- Enable caching: `CACHE_ENABLED=true`
- Use small samples: `--sample-size 20`
- Single experiment type: `--experiment-types zero_shot`

#### For Production
- Disable caching: `CACHE_ENABLED=false`
- Full samples: `--sample-size 200`
- Monitor rate limits: Check logs for API throttling

## Best Practices

### Experiment Design
1. **Start Small**: Begin with 10-20 samples for testing
2. **Incremental Scaling**: Gradually increase sample sizes
3. **Monitor Resources**: Watch API usage and rate limits
4. **Save Frequently**: Results are automatically saved

### Data Management
1. **Cache Datasets**: First run downloads and caches datasets
2. **Backup Results**: Copy outputs directory regularly
3. **Version Control**: Track experiment configurations
4. **Clean Logs**: Rotate log files periodically

### API Usage
1. **Rate Limiting**: System automatically handles rate limits
2. **Error Handling**: Retries with exponential backoff
3. **Cost Management**: Monitor API usage in Google Cloud Console
4. **Batch Processing**: Use appropriate batch sizes

## Support and Maintenance

### Regular Maintenance
- Monitor disk space (datasets can be large)
- Rotate log files monthly
- Update dependencies quarterly
- Backup experiment database

### Monitoring
- Check `logs/yelp_ai_system.log` for system health
- Monitor API usage in Google Cloud Console
- Review experiment success rates in outputs

### Updates
- Update requirements.txt for security patches
- Monitor Google Gemini API changes
- Update dataset cache periodically

## Advanced Usage

### Custom Experiments
```python
# Create custom experiment configuration
from src.config.settings import config_manager

config = config_manager.create_experiment_config()
config.sample_size = 100
config.model_parameters['temperature'] = 0.7

# Run with custom config
# (See demo scripts for examples)
```

### Batch Processing
```python
# Process multiple datasets
datasets = ['yelp_review_full', 'amazon_polarity', 'imdb']
for dataset in datasets:
    # Run experiments for each dataset
    # (See domain shift demo for example)
```

### Custom Reporting
```python
# Generate custom reports
from src.reporting.report_generator import ReportGenerator

generator = ReportGenerator()
report = generator.generate_custom_report(experiment_results)
```

---

**Last Updated**: October 7, 2025  
**Version**: 1.0  
**Support**: See project documentation and demo scripts