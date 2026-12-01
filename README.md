# Yelp Review Classifier

This repository measures how well different models predict the 1 to 5 star rating of a Yelp review. It compares a DistilBERT model fine-tuned with LoRA, a fully fine-tuned ModernBERT-base, and a local 35B language model prompted zero-shot, all scored on the same held-out reviews. It also tests how the two fine-tuned models carry over to Amazon product reviews with the same five star classes. A separate part of the repository holds a prompt-engineering system built around a local Qwen3-8B server; it is described further down.

The starting point was a small run (2,000 training reviews, learning rate 2e-5) that scored 43.4% accuracy. A 2x2 study of learning rate and training-set size shows that run was undertrained. Fine-tuned encoders reach 0.5976 to 0.6385 accuracy on 10,000 held-out Yelp reviews, and the zero-shot 35B model scores 0.6620 on a 1,000-review subset of the same reviews.

Every number below comes from a file under `results/`, named in the section that uses it.

## Main results

Source: `results/main/summary.csv` (one row per run and set) and `results/main/summary_by_model.csv` (mean, minimum and maximum over seeds). Accuracy, macro-F1 and off-by-one accuracy (prediction within one star of the true rating) are shown. Ranges in brackets are the lowest and highest value across seeds. "Seeds" is the number of training seeds averaged.

Yelp test subset, 10,000 reviews (2,000 per star, drawn from the official test split):

| Model | Seeds | Accuracy | Macro-F1 | Off-by-one accuracy |
|---|---|---|---|---|
| DistilBERT + LoRA, lr 2e-4, 10,000 training reviews | 1 | 0.5976 | 0.5955 | 0.9534 |
| ModernBERT-base, full fine-tune, 10,000 training reviews | 3 | 0.6385 (0.6340 to 0.6464) | 0.6346 (0.6250 to 0.6416) | 0.9710 (0.9667 to 0.9741) |

Yelp test subset, 1,000 reviews (200 per star, a subset of the 10,000). This is the only set the prompted model was scored on:

| Model | Seeds | Accuracy | Macro-F1 | Off-by-one accuracy |
|---|---|---|---|---|
| DistilBERT + LoRA, lr 2e-4 | 1 | 0.5860 | 0.5849 | 0.9550 |
| ModernBERT-base | 3 | 0.6127 (0.6020 to 0.6190) | 0.6088 (0.5931 to 0.6206) | 0.9700 (0.9670 to 0.9720) |
| Qwen3.6-35B-A3B (4-bit), zero-shot prompt | 1 | 0.6620 | 0.6568 | 0.9800 |

The DistilBERT row is the seed-43 run of the best 10,000-review cell in the study below, chosen for the lowest validation loss. The three seeds of that cell are within 0.0006 of each other on the validation set, so the single seed is representative of the cell on validation (`results/lora_lr_ablation/summary.csv`); only that one seed was scored on the test subsets.

Cost per model, from the same files (`results/main/modernbert_base_seed42.json`, `seed43`, `seed44`, `distilbert_lora_n10000_lr2e-4_seed43.json`, `prompted_zeroshot.json`):

| Model | Parameters | Checkpoint size | Time per review |
|---|---|---|---|
| DistilBERT + LoRA | 67,846,666 (889,349 trainable) | 4.1 MB (adapter and classifier head) | 10.46 ms, batches of 32, fp32 |
| ModernBERT-base | 149,608,709 | 574.2 MB | 5.92 to 6.10 ms across the three seeds, batches of 32, bf16 |
| Qwen3.6-35B-A3B Q4 | about 35 billion, going by the model name | 21,613 MB file | median 2,164 ms, one request at a time |

These timings are not like for like. The encoders ran in batches of 32 on the GPU. The language model ran one request at a time through llama-server, with default memory mapping, while the machine had 10.1 GB of free RAM. The server's own counters in `results/main/prompted_zeroshot.json` give a median prefill speed of 74.18 tokens per second and a median decode speed of 17.50 tokens per second. See the prompted baseline section for details.

Confusion matrices for each model and set are in `results/main/confusion_*.png`.

## Learning rate and training-set size

The original run trained DistilBERT with LoRA on 2,000 reviews at learning rate 2e-5 and scored 43.4% accuracy (macro-F1 0.350) on a 500-review evaluation subset. The recorded output is in `legacy/Fine Tuning Using Google Colab.ipynb`. The explanation at the time was that the learning rate was too low for LoRA. That was a guess, so the study below tests it.

Design: 2 learning rates (2e-5 and 2e-4) by 2 training-set sizes (2,000 and 10,000 reviews), three training seeds each (42, 43, 44), twelve runs. Everything else follows the original script: DistilBERT base uncased, LoRA rank 16, alpha 32, dropout 0.1 on `q_lin` and `v_lin`, batch size 16, 3 epochs, weight decay 0.01, the Trainer defaults (AdamW, linear decay, no warmup), full precision. The trainable parameters are 889,349 of 67,846,666, which includes the classifier head and matches the count printed in the original notebook. The 2,000-review training set is the original one (`shuffle(seed=42)`). The 10,000-review set is stratified, 2,000 per star. Both are disjoint from a fixed 5,000-review validation set drawn from the train split.

Validation set, 5,000 reviews, mean over 3 seeds (lowest to highest in brackets). Source: `results/lora_lr_ablation/summary.csv` and the `run_*.json` files in the same folder.

| Training reviews | lr 2e-5 | lr 2e-4 |
|---|---|---|
| 2,000 | accuracy 0.4253 (0.4200 to 0.4284), macro-F1 0.3445 | accuracy 0.5607 (0.5572 to 0.5652), macro-F1 0.5572 |
| 10,000 | accuracy 0.5533 (0.5496 to 0.5566), macro-F1 0.5486 | accuracy 0.6022 (0.6018 to 0.6024), macro-F1 0.6000 |

What the table shows:

* The original setting (2,000 reviews, lr 2e-5) reaches 0.4253 on validation. Raising the learning rate alone lifts it to 0.5607, a gain of 0.1354. Using 10,000 reviews alone lifts it to 0.5533, a gain of 0.1280. Each change recovers about 13 points, and the two overlap: using both gives 0.6022, which is 0.0415 above the learning-rate change alone and 0.0489 above the data change alone, well under the sum of the two gains.
* Every gap between cells is larger than the spread across seeds within a cell.
* Only two learning rates were tested. In this setup 2e-4 beats 2e-5; nothing here shows it is the best value.

Reproduction of the original number. Cell A (2,000 reviews, lr 2e-5) scored a mean of 0.4447 accuracy (0.4340 to 0.4560) and 0.3570 macro-F1 (0.3456 to 0.3735) over three seeds on the original 500-review evaluation subset, against 0.434 and 0.350 in the notebook. One seed matches the old accuracy exactly. A 500-review subset has a standard error of about 2.2 points, so the difference is within noise. Two settings differ from the Colab run: library versions (the notebook does not record them) and padding, which is dynamic per batch here and to the maximum length in the original.

What the loss curves show. The table gives training loss and validation loss at the end of each epoch, as means over three seeds (`results/lora_lr_ablation/run_*.json`, step-level logs in `steps_*.csv`).

| Cell | Training loss, epochs 1 / 2 / 3 | Validation loss, epochs 1 / 2 / 3 |
|---|---|---|
| 2,000 reviews, lr 2e-5 | 1.598 / 1.555 / 1.500 | 1.579 / 1.526 / 1.488 |
| 2,000 reviews, lr 2e-4 | 1.277 / 0.988 / 0.920 | 1.049 / 1.010 / 1.007 |
| 10,000 reviews, lr 2e-5 | 1.324 / 1.061 / 1.035 | 1.076 / 1.027 / 1.017 |
| 10,000 reviews, lr 2e-4 | 1.080 / 0.943 / 0.893 | 0.963 / 0.928 / 0.910 |

* 2,000 reviews at 2e-5: training loss is still falling at the end and has moved only from about 1.61 to 1.50. Validation loss falls each epoch and the two losses are close. The model has not finished learning.
* 2,000 reviews at 2e-4: training loss keeps falling while validation loss is nearly flat in epoch 3 (1.010, then 1.007), and the gap between them is about 0.09. This cell shows the first sign of overfitting.
* 10,000 reviews at 2e-5: both losses fall slowly and stay close. It converges more slowly than the 2e-4 cell.
* 10,000 reviews at 2e-4: both losses are still falling at epoch 3 and the gap is about 0.02. More epochs would probably help; this was not run.

![Validation loss per epoch for the four cells, thin lines are single seeds](results/lora_lr_ablation/val_loss_per_epoch.png)

![Training loss per logged step for the four cells, thin lines are single seeds](results/lora_lr_ablation/train_loss_per_step.png)

Wall-clock time per run on an RTX 4060 Laptop GPU (8 GB), from the `timing` field of each run file: 2,000-review runs took 4.7 to 5.0 minutes of training, 10,000-review runs 13.8 to 14.9 minutes. Peak allocated GPU memory was 2,401 to 2,403 MiB.

ModernBERT-base. The ModernBERT runs use a full fine-tune of `answerdotai/ModernBERT-base` on the same 10,000 reviews: learning rate 5e-5, linear schedule with 10% warmup, batch size 32, 3 epochs, maximum length 256 tokens, bf16 mixed precision, weight decay 0.01, seeds 42, 43 and 44. The model card gives no learning-rate recommendation, so 5e-5 is a common default for a base-size encoder and was not tuned. Mean training loss per epoch is 1.085, 0.684, 0.301 and mean validation loss is 0.848, 0.834, 1.170 (`results/main/run_ModernBERT-base_seed*.json`). Validation loss rises in epoch 3 in all three seeds, so the model overfits after epoch 2. The checkpoint scored in the main table is the epoch with the lowest validation loss, which was epoch 2 in every seed. Training took 10.7, 10.6 and 10.5 minutes (10.70, 10.56 and 10.54 in the files) with a peak allocated GPU memory of 6,911 MiB.

## Domain shift to Amazon reviews

The two fine-tuned models were trained on Yelp only and scored on a fixed 5,000-review subset of the Amazon Review Full test split, 1,000 reviews per star. The set is the Zhang et al. data as re-uploaded on the Hugging Face hub as `yassiracharki/Amazon_Reviews_for_Sentiment_Analysis_fine_grained_5_classes`. Its card lists five classes (scores 1 to 5), 650,000 test reviews with 130,000 per score, and an Apache-2.0 license tag for the upload. Only the review text was used, not the title. The selected row numbers are in `results/main/amazon_subset_indices.json`.

Source: `results/main/summary_by_model.csv`.

| Model | Seeds | Accuracy | Macro-F1 | Off-by-one accuracy |
|---|---|---|---|---|
| DistilBERT + LoRA, lr 2e-4 | 1 | 0.4920 | 0.4731 | 0.8840 |
| ModernBERT-base | 3 | 0.5587 (0.5534 to 0.5616) | 0.5502 (0.5478 to 0.5543) | 0.9267 (0.9232 to 0.9312) |

Against the 10,000-review Yelp subset, mean accuracy falls from 0.6385 to 0.5587 for ModernBERT and from 0.5976 to 0.4920 for DistilBERT + LoRA. The prompted model was not scored on Amazon.

## Prompted local baseline

A 35B mixture-of-experts model (Qwen3.6-35B-A3B, Q4_K_M quantisation, a 21,613 MB file) was run through llama-server and asked for a star rating in a zero-shot prompt, one request per review, on the same 1,000-review Yelp subset the encoders were scored on. Settings: temperature 0, at most 8 reply tokens, thinking switched off, context 4,096 tokens, each review cut to its first 2,000 characters. The first digit 1 to 5 in the reply is the prediction, and a reply without one would count as wrong. All 1,000 replies were parsed (0 unparseable) and none contained reasoning text. The exact prompt, the server flags and every prediction are in `results/main/prompted_zeroshot.json`.

Result: accuracy 0.6620, macro-F1 0.6568, off-by-one accuracy 0.9800. On the same 1,000 reviews this is higher than ModernBERT-base (mean 0.6127) and DistilBERT + LoRA (0.5860), and the model needs no training. It is also far slower per review: a median of 2,164 ms per request, against 5.92 to 6.10 ms for ModernBERT and 10.46 ms for DistilBERT + LoRA, with the caveats in the main results section. The server reported median speeds of 74.18 prefill tokens per second and 17.50 decode tokens per second. Those figures were measured with default memory mapping and 10.1 GB of free RAM, so they are not the speed the machine would reach with more memory free.

A 5-shot variant (one training review per star in the prompt) was started but not completed, so no 5-shot result is reported. The code path is still in `experiments/prompted_baseline.py`.

## Reproduce

Hardware used for every run here: an RTX 4060 Laptop GPU with 8 GB of memory. Wall-clock times quoted above come from this machine.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dhruvpuri/yelp-ai-review-classifier/blob/main/notebooks/reproduce_colab.ipynb)

The notebook `notebooks/reproduce_colab.ipynb` runs the ModernBERT training and evaluation steps below with seed 42.

```bash
pip install -r requirements.txt

# Fixed split indices are in results/splits.json; they are rebuilt from fixed seeds by yelp_data.py.

# ModernBERT-base, one seed (10.5 to 10.7 minutes of training on the 4060)
python train.py --seed 42 --output-dir runs
python evaluate.py score --name modernbert_base_seed42 --model-dir runs/models/ModernBERT-base_seed42

# DistilBERT + LoRA study: one run, then the summary table and plots
python experiments/lora_lr_ablation.py run --train-size 10000 --lr 2e-4 --seed 43 --output-dir runs
python experiments/lora_lr_ablation.py aggregate
python evaluate.py score --name distilbert_lora_n10000_lr2e-4_seed43 --model-dir runs/models/n10000_lr0.0002_seed43

# Tables over everything in results/main/
python evaluate.py summarize

# Prompted baseline: start llama-server first, then run the script
llama-server -m <model.gguf> --host 127.0.0.1 --port 8080 -c 4096 -np 1 -fa on -t 8 -tb 20
python experiments/prompted_baseline.py --model-file <model.gguf> --server-flags "<the flags above>" --modes zeroshot

# Tests (no GPU or network needed)
python -m pytest tests
```

`--train-size` is 2000 or 10000, `--lr` is 2e-5 or 2e-4, and `--seed` is 42, 43 or 44 for the study. The dataset downloads from the Hugging Face hub on first use; set `HF_HOME` to put the cache somewhere other than the default.

## Data and splits

The Yelp data is `Yelp/yelp_review_full` (650,000 training and 50,000 test reviews, labels 0 to 4 meaning 1 to 5 stars). `yelp_data.py` builds the following subsets from fixed seeds, and `results/splits.json` stores the selected row indices:

| Split | Source | Size |
|---|---|---|
| `original_2000` | first 2,000 of `train.shuffle(seed=42)`, the original run's training set | 2,000 |
| `val_5000` | random reviews from the train split, disjoint from `original_2000` and from `train_10000` | 5,000 |
| `train_10000` | stratified sample of the train split, 2,000 per star, disjoint from `val_5000` | 10,000 |
| `test_10000` | stratified sample of the official test split, 2,000 per star | 10,000 |
| `test_1000` | stratified subset of `test_10000`, 200 per star | 1,000 |
| `eval_500` | first 500 of `test.shuffle(seed=42)`, the original run's evaluation set | 500 |

`tests/test_splits.py` checks the sizes, the absence of duplicates and the disjointness of these sets.

## Limitations

* One dataset for training and testing, Yelp, plus one transfer check on Amazon.
* The training set is 10,000 of the 650,000 available reviews, and training stopped at 3 epochs.
* There was no hyperparameter search beyond the 2x2 grid. Only two learning rates were tried.
* The LoRA model has one seed on the test subsets, and the prompted model has one run.
* The 1,000-review subset has a standard error of about 1.5 points for an accuracy near 0.6, so small differences on it are not reliable. The 10,000-review subset is the better comparison for the encoders.
* The zero-shot model may have seen Yelp reviews during its pretraining. That was not tested.
* The Amazon set is a third-party re-upload of the Zhang et al. data, and only review text was used.
* 5-shot prompting was started but not completed.
* ModernBERT overfits after epoch 2. The scored checkpoint is the best epoch by validation loss, and that selection used the validation set, not the test sets.
* The timing comparison between the encoders and the language model is not like for like, as described above.
* These results make no claim to be state of the art.

## Repository layout

```
yelp-ai-review-classifier/
├── train.py                 # ModernBERT fine-tune
├── evaluate.py              # scores a saved model on the test subsets, writes results/main
├── yelp_data.py             # fixed splits
├── yelp_metrics.py          # reply parser and metric helpers
├── experiments/
│   ├── lora_lr_ablation.py  # the 2x2 DistilBERT + LoRA study
│   └── prompted_baseline.py # zero-shot and few-shot prompting through llama-server
├── results/
│   ├── splits.json
│   ├── lora_lr_ablation/    # 12 run files, step logs, summary, plots
│   └── main/                # encoder and prompted-model results, summaries, confusion matrices
├── notebooks/reproduce_colab.ipynb
├── tests/                   # pytest tests, plus validate_system.py for the prompt system
├── legacy/                  # the original small run
├── src/                     # prompt-engineering system (below)
├── outputs/                 # reports from the prompt-engineering system
├── data/
├── run_system.py
├── quick_start.py
├── requirements.txt
├── setup.py
└── .env.template
```

## Legacy: the original small run

`legacy/Fine Tuning Using Google Colab.py` and `legacy/Fine Tuning Using Google Colab.ipynb` hold the first run: DistilBERT with LoRA, 2,000 training reviews, 500 evaluation reviews, learning rate 2e-5, batch size 16, weight decay 0.01, LoRA rank 16, 3 epochs on a Colab T4. It scored 43.4% accuracy and 0.350 macro-F1 on the 500 Yelp reviews. The notebook also scored the Yelp model on Amazon polarity and IMDB reviews, one run each:

| Dataset | Domain | Classes | Eval samples | Accuracy | Macro-F1 |
|---------|--------|---------|--------------|----------|----------|
| Yelp | Restaurants | 5 | 500 | 43.4% | 0.350 |
| Amazon (polarity) | Products | 2 | 1,000 | 45.1% | 0.172 |
| IMDB | Movies | 2 | 1,000 | 49.3% | 0.214 |

Amazon polarity and IMDB have two classes (0 and 1), while the model predicts five. The script passes those labels to the model unchanged, so labels 0 and 1 are scored against the model's 1-star and 2-star classes. The Amazon and IMDB numbers are not comparable with the Yelp number, which is why the study above uses a five-class Amazon set instead.

---

# Prompt-engineering system

The rest of this file describes the earlier part of the repository: a system that rates reviews with prompts against a local Qwen3-8B model served by LM Studio, with experiment tracking in SQLite. It is separate from the fine-tuning study above.

## Smoke runs

These are small runs against the local Qwen3-8B server, not a benchmark. Values come from the tracked `outputs/<strategy>_report.json` files.

| Strategy | Reviews | Accuracy | JSON compliance |
|----------|---------|----------|-----------------|
| Zero-shot | 5 | 0.6 | 1.0 |
| Few-shot | 5 | 0.8 | 1.0 |
| Chain-of-thought | 5 | 0.8 | 1.0 |
| Multi-objective | 20 | none reported | 1.0 |

The multi-objective report scores responses with an LLM judge instead of star accuracy. The model cost per request is recorded as 0.0 in all four reports. The files `outputs/domain_shift_analysis.json` and `outputs/domain_shift_results.csv` come from runs of 3 reviews per domain, too small to compare with the results above.

## Features

* Prompt strategies: zero-shot, few-shot, chain-of-thought and multi-objective.
* Local inference through LM Studio, with no API fees.
* Metrics: accuracy, macro-F1 and JSON compliance, with experiment logging and fixed seeds.
* Modular packages for the API client, data, database, evaluation, experiments, prompts and reporting.
* `tests/validate_system.py` checks setup, the database and core functions; the tracked `outputs/SYSTEM_VALIDATION_REPORT.md` records 46 of 46 checks passing.

## Installation

Prerequisites: Python 3.8 or newer for the prompt-engineering system (the fine-tuning scripts above were run on Python 3.12), LM Studio with the Qwen3-8B model, and at least 4 GB of RAM for local inference.

```bash
git clone https://github.com/dhruvpuri/yelp-ai-review-classifier.git
cd yelp-ai-review-classifier

# Install as a package (recommended)
pip install -e .

# Or install dependencies manually
pip install -r requirements.txt

# Load Qwen3-8B in LM Studio and start its server on http://localhost:1234

cp .env.template .env
# Edit .env with your configuration
```

## Quick test

```bash
# Validate installation
python tests/validate_system.py

# Run quick demo
python quick_start.py

# Or run a full experiment
python run_system.py --run-orchestrated --experiment-types zero_shot --sample-size 10
```

## Usage examples

```bash
# Run prompt engineering experiments
python run_system.py --run-orchestrated \
  --experiment-types zero_shot,few_shot,chain_of_thought \
  --sample-size 50

# Custom experiment
python run_system.py --run-orchestrated \
  --experiment-name "my_experiment" \
  --sample-size 100 \
  --experiment-types zero_shot

# Help and setup validation
python run_system.py --help
python run_system.py --validate-setup
```

Python API:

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

## Configuration

Key environment variables (see `.env.template`):

* `QWEN3_BASE_URL`: LM Studio server URL (default: `http://localhost:1234`)
* `DEFAULT_SAMPLE_SIZE`: reviews per experiment (default: 200)
* `USE_CACHE`: enable response caching for development
* `LOG_LEVEL`: logging verbosity (INFO, DEBUG, etc.)

## Source layout

```
src/
├── api/          # Qwen3-8B API client (Gemini-compatible interface)
├── config/       # configuration management
├── data/         # data loading and preprocessing
├── database/     # SQLite database management
├── evaluation/   # metrics and evaluation
├── experiments/  # experiment orchestration
├── prompts/      # prompt engineering
├── reporting/    # report generation
├── security/     # security and credentials
└── utils/        # utility functions
```

## Database schema

The system uses SQLite for experiment tracking, with tables for experiments and configurations, prompt templates and executions, API response caching, model version tracking, results and metrics, and data provenance.

## Security

* Keys are read from environment variables.
* Logging masks sensitive data.
* No credentials are committed.
* Inputs are validated.

## Development

```bash
# Prompt-engineering system validation
python tests/validate_system.py

# Fine-tuning study tests
python -m pytest tests

# Formatting
black src/ tests/
flake8 src/ tests/
```

Build artifacts are excluded through `.gitignore`.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file.

## Acknowledgments

Qwen Team for the Qwen models, LM Studio for the local inference platform, and Hugging Face for the datasets and transformers libraries.

## Contact

* GitHub: [@dhruvpuri](https://github.com/dhruvpuri)
* Email: dhruvpuri00766@gmail.com
