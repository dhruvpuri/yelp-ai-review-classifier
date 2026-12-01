# Yelp AI Review Classifier

An advanced AI system for classifying Yelp reviews featuring **custom fine-tuned models**, advanced prompt engineering, and comprehensive domain shift analysis. Showcases both **fine-tuning expertise** and **local LLM deployment** with zero operational costs.

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

## 🎯 Project Overview

This project demonstrates advanced AI/ML engineering skills through **custom model fine-tuning** and comprehensive evaluation:

### 🔥 **Core Achievement: Custom Fine-Tuned Model**
- **Fine-tuned DistilBERT** with LoRA on 2,000 Yelp reviews (evaluated on 500)
- **Implemented from scratch** using Google Colab with GPU acceleration
- **Domain shift check** on 1,000 Amazon and 1,000 IMDB reviews, scored by the 5-class Yelp model

### 🚀 **Advanced Prompt Engineering**
- **Multiple LLM strategies**: Zero-shot, few-shot, chain-of-thought, multi-objective
- **Local Qwen3-8B deployment** for zero-cost inference
- **Production architecture** with comprehensive testing and monitoring

## ✅ System Status

**AI Backend**: ✅ Qwen3-8B (Superior Performance, Zero Cost)  
**Validation Status**: ✅ Small smoke runs completed with 100% JSON compliance (see Prompt Engineering Performance)  
**Implementation**: ✅ All tasks completed + Qwen3 Integration  
**Documentation**: ✅ Comprehensive guides and reports  
**Project State**: ✅ Clean and optimized

## Project Structure

```
yelp-ai-review-classifier/
├── src/                    # Core source code
│   ├── api/               # Qwen3-8B API client (Gemini-compatible interface)
│   ├── config/            # Configuration management
│   ├── data/              # Data loading and preprocessing
│   ├── database/          # SQLite database management
│   ├── evaluation/        # Metrics and evaluation
│   ├── experiments/       # Experiment orchestration
│   ├── prompts/           # Prompt engineering
│   ├── reporting/         # Report generation
│   ├── security/          # Security and credentials
│   └── utils/             # Utility functions

├── tests/                  # Test suite

├── data/                   # Database files
├── outputs/                # Generated reports and results
├── run_system.py           # Main entry point
├── requirements.txt        # Python dependencies
├── setup.py               # Package setup
└── .env.template          # Environment configuration template
```



## 🚀 Quick Start

### Prerequisites
- **Python 3.8+**
- **LM Studio** with Qwen3-8B model
- **4GB+ RAM** for local model inference

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/dhruvpuri/yelp-ai-review-classifier.git
cd yelp-ai-review-classifier
```

2. **Install dependencies**
```bash
# Install as a package (recommended)
pip install -e .

# Or install dependencies manually
pip install -r requirements.txt
```

3. **Set up LM Studio**
```bash
# Download and install LM Studio from https://lmstudio.ai/
# Load Qwen3-8B model in LM Studio
# Start server on http://localhost:1234
```

4. **Configure environment**
```bash
cp .env.template .env
# Edit .env file with your configuration
```

### Quick Test

```bash
# Validate installation
python tests/validate_system.py

# Run quick demo
python quick_start.py

# Or run a full experiment
python run_system.py --run-orchestrated --experiment-types zero_shot --sample-size 10
```

### 🔥 **Fine-Tuning Implementation**

The custom fine-tuned model is implemented in:
```bash
# Main fine-tuning implementation (Google Colab)
Fine Tuning Using Google Colab.py

# Jupyter notebook version
Fine Tuning Using Google Colab.ipynb
```

**Key Implementation Details:**
- **Model**: DistilBERT with LoRA (Low-Rank Adaptation)
- **Dataset**: 2,000 Yelp reviews for training and 500 for evaluation (5-star classification)
- **Training**: 3 epochs on Google Colab T4 GPU
- **Settings**: learning rate 2e-5, batch size 16, weight decay 0.01, LoRA rank 16
- **Evaluation**: Cross-domain testing on 1,000 Amazon and 1,000 IMDB reviews

### Usage Examples

```bash
# Run prompt engineering experiments
python run_system.py --run-orchestrated \
  --experiment-types zero_shot,few_shot,chain_of_thought \
  --sample-size 50

# Quick demo
python quick_start.py

# Custom experiment
python run_system.py --run-orchestrated \
  --experiment-name "my_experiment" \
  --sample-size 100 \
  --experiment-types zero_shot
```

## 📖 API Reference

### Command Line Interface

```bash
# Get help
python run_system.py --help

# System validation
python run_system.py --validate-setup

# Run experiments
python run_system.py --run-orchestrated \
  --experiment-types zero_shot,few_shot,chain_of_thought \
  --sample-size 50 \
  --experiment-name "my_experiment"
```

### Python API

```python
from src.experiments.experiment_orchestrator import run_orchestrated_experiments

# Run experiments programmatically
result = await run_orchestrated_experiments(
    experiment_name="my_experiment",
    experiment_types=["zero_shot", "few_shot"],
    sample_size=50
)

zero_shot = result.experiment_results["zero_shot"]
print(f"Accuracy: {zero_shot.evaluation_result.metrics['accuracy']}")
```

## 🚀 Qwen3-8B Integration

### **Superior Performance with Zero Cost**
This system has been upgraded to use **Qwen3-8B** as the backend AI model, providing:

- **💰 Zero Cost**: No API fees - runs entirely locally
- **🔒 Complete Privacy**: All data processing happens on your machine
- **🔄 Drop-in Compatibility**: All existing code works without modification

## 🔧 Key Features

### 🔥 **Custom Model Fine-Tuning**
- **DistilBERT + LoRA**: Efficient fine-tuning on 2,000 Yelp reviews
- **Google Colab Implementation**: Complete training pipeline with GPU optimization
- **Domain Shift Analysis**: Systematic evaluation across Yelp, Amazon, IMDB
- **Cross-domain scores**: Amazon and IMDB results, with the label-handling caveat noted below

### 🚀 **Advanced Prompt Engineering**
- **Multiple Strategies**: Zero-shot, few-shot, chain-of-thought, multi-objective
- **Local LLM Integration**: Qwen3-8B deployment with zero API costs
- **Business Intelligence**: Actionable insights beyond simple classification

### 📊 **Comprehensive Evaluation**
- **Multi-Domain Testing**: Cross-domain robustness analysis
- **Performance Metrics**: Accuracy, Macro-F1, JSON compliance tracking
- **Error Analysis**: Detailed failure mode investigation
- **Reproducibility**: Fixed seeds and complete experiment logging

## Configuration

Key environment variables (see `.env.template`):

- `QWEN3_BASE_URL`: LM Studio server URL (default: `http://localhost:1234`)
- `DEFAULT_SAMPLE_SIZE`: Reviews per experiment (default: 200)
- `USE_CACHE`: Enable response caching for development
- `LOG_LEVEL`: Logging verbosity (INFO, DEBUG, etc.)



## Database Schema

The system uses SQLite for experiment tracking with tables for:
- Experiments and configurations
- Prompt templates and executions
- API response caching
- Model version tracking
- Results and metrics
- Data provenance

## Security

- API keys stored in environment variables
- Secure logging that masks sensitive data
- No credentials committed to version control
- Input validation and error handling

## Development

### Running Tests

```bash
# System validation
python tests/validate_system.py

# Comprehensive validation
python tests/validate_system.py


```

### Code Formatting

```bash
black src/ tests/
flake8 src/ tests/
```


**Cleanup Policy**: Build artifacts are automatically excluded via `.gitignore` and periodically removed to maintain a clean repository.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Qwen Team** for the excellent Qwen3-8B model
- **LM Studio** for the user-friendly local inference platform
- **HuggingFace** for the datasets and transformers library
- **OpenAI** for inspiration from their API design

## 📞 Contact

- **GitHub**: [@dhruvpuri](https://github.com/dhruvpuri)
- **Email**: dhruvpuri00766@gmail.com

---

**Built with ❤️ for the AI community**


## � Key  Results & Achievements

### 🔥 **Fine-Tuning Results (Main Achievement)**
- **Custom DistilBERT Model**: Fine-tuned on 2,000 Yelp reviews using LoRA, evaluated on 500
- **Training Setup**: Google Colab with T4 GPU, 3 epochs
- **Base Performance**: 43.4% accuracy, 0.350 Macro-F1 on Yelp dataset

### 📊 **Domain Shift Check**
Results from the Colab notebook (`Fine Tuning Using Google Colab.ipynb`), one run each:

| Dataset | Domain | Classes | Eval samples | Accuracy | Macro-F1 |
|---------|--------|---------|--------------|----------|----------|
| **Yelp** | Restaurants | 5 | 500 | 43.4% | 0.350 |
| **Amazon** (polarity) | Products | 2 | 1,000 | 45.1% | 0.172 |
| **IMDB** | Movies | 2 | 1,000 | 49.3% | 0.214 |

Amazon polarity and IMDB have two classes (0 and 1), while the model predicts five. The script passes those labels to the model unchanged, so labels 0 and 1 are scored against the model's 1-star and 2-star classes. The Amazon and IMDB numbers are not comparable with the Yelp number.

### 🚀 **Prompt Engineering Performance**
These are small smoke runs against the local Qwen3-8B server, not a benchmark. Values come from the tracked `outputs/<strategy>_report.json` files.

| Strategy | Reviews | Accuracy | JSON compliance |
|----------|---------|----------|-----------------|
| Zero-shot | 5 | 0.6 | 1.0 |
| Few-shot | 5 | 0.8 | 1.0 |
| Chain-of-thought | 5 | 0.8 | 1.0 |
| Multi-objective | 20 | none reported | 1.0 |

The multi-objective report scores responses with an LLM judge instead of star accuracy. The model cost per request is recorded as 0.0 in all four reports.

## 🎓 Technical Skills Demonstrated

### 🔥 **Model Fine-Tuning (Core Expertise)**
- **Custom Model Training**: DistilBERT fine-tuning with LoRA adaptation
- **GPU Optimization**: Efficient training on Google Colab T4 GPUs
- **Domain Adaptation**: Cross-domain evaluation and robustness analysis

### 🚀 **Advanced Prompt Engineering**
- **Multi-Strategy Implementation**: Zero-shot, few-shot, chain-of-thought, multi-objective
- **Local LLM Deployment**: Qwen3-8B integration with zero operational costs
- **JSON Compliance**: 100% in the four tracked smoke runs (5 to 20 reviews each)

### 🏗️ **Production-Ready Architecture**
- **Modular Design**: separate packages for API client, data, database, evaluation, experiments, prompts and reporting
- **Async Programming**: Concurrent API calls and non-blocking operations
- **Database Design**: SQLite schema with complete audit trails
- **System Validation**: `tests/validate_system.py` checks setup, database and core functions; the tracked `outputs/SYSTEM_VALIDATION_REPORT.md` records 46 of 46 checks passing

## 📚 Documentation

### Documentation
- **README.md** - This file (complete project documentation)



