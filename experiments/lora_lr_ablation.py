"""LoRA learning-rate x training-set-size ablation for DistilBERT on yelp_review_full.

Mirrors the setup of "legacy/Fine Tuning Using Google Colab.py": distilbert-base-uncased,
truncation at the tokenizer max length (512), LoRA r=16 / alpha=32 /
dropout=0.1 on q_lin and v_lin with task type SEQ_CLS, batch size 16, 3 epochs, weight decay
0.01, Trainer defaults for everything else (AdamW, linear decay, no warmup, fp32).

Differences from the original:
  * padding is dynamic per batch instead of padding="max_length" (same outputs up to float noise,
    much faster);
  * the learning rate and training-set size are arguments;
  * the per-epoch evaluation and best-checkpoint selection use a fixed 5,000-review validation
    set drawn from the train split (excluded from every training subset), not the 500-review
    eval subset, which is scored once at the end;
  * the training seed is set before the model is built, so the LoRA init and classifier head
    change with the seed;
  * accuracy and macro-F1 come from scikit-learn (same definitions as evaluate's metrics).

Usage:
  python experiments/lora_lr_ablation.py run --train-size 2000 --lr 2e-5 --seed 42 \
      --output-dir <scratch dir for checkpoints>
  python experiments/lora_lr_ablation.py aggregate
"""
import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import yelp_data  # noqa: E402

MODEL_NAME = "distilbert/distilbert-base-uncased"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results" / "lora_lr_ablation"
GRID_SIZES = {2000: "original_2000", 10000: "train_10000"}


def run_stem(train_size: int, lr: float, seed: int) -> str:
    return f"n{train_size}_lr{lr:g}_seed{seed}"


def run(args):
    import platform

    import datasets as hf_datasets
    import peft
    import sklearn
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model
    from sklearn.metrics import accuracy_score, f1_score
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, Trainer,
                              TrainingArguments, set_seed)
    from transformers import DataCollatorWithPadding

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    stem = run_stem(args.train_size, args.lr, args.seed)
    json_path = results_dir / f"run_{stem}.json"
    if json_path.exists() and not args.force:
        print(f"skip {stem}: result exists")
        return

    assert torch.cuda.is_available(), "CUDA is required; refusing to run on CPU"
    log_every = args.log_every or (25 if args.train_size <= 2000 else 50)

    splits = yelp_data.load_splits()
    raw_train, raw_val, raw_eval = splits[GRID_SIZES[args.train_size]], splits["val_5000"], splits["eval_500"]
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def prepare(examples):
        out = tokenizer(examples["text"], truncation=True)
        out["labels"] = examples["label"]
        return out

    def tok(ds):
        return ds.map(prepare, batched=True, remove_columns=ds.column_names)

    train_ds, val_ds, eval_ds = tok(raw_train), tok(raw_val), tok(raw_eval)

    set_seed(args.seed)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=5)
    lora_config = LoraConfig(r=16, lora_alpha=32, target_modules=["q_lin", "v_lin"],
                             lora_dropout=0.1, bias="none", task_type="SEQ_CLS")
    model = get_peft_model(model, lora_config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    trainable_groups = sorted({n.split(".")[-3] if "lora_" in n else ".".join(n.split(".")[-3:-1])
                               for n, p in model.named_parameters() if p.requires_grad})
    model.to("cuda")
    print(f"[{stem}] device={next(model.parameters()).device} trainable={trainable:,}/{total:,} "
          f"train={len(train_ds)} val={len(val_ds)} eval={len(eval_ds)}", flush=True)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {"accuracy": accuracy_score(labels, preds),
                "f1": f1_score(labels, preds, average="macro")}

    step_losses: list[float] = []

    class LoggingTrainer(Trainer):
        """Records the loss of every optimizer step for exact per-epoch means."""

        def training_step(self, *a, **kw):
            loss = super().training_step(*a, **kw)
            step_losses.append(float(loss.detach()))
            return loss

    out_dir = Path(args.output_dir) / stem
    targs = TrainingArguments(
        output_dir=str(out_dir),
        learning_rate=args.lr,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=3,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        save_total_limit=1,
        logging_steps=log_every,
        seed=args.seed,
        report_to="none",
        disable_tqdm=True,
        push_to_hub=False,
    )
    trainer = LoggingTrainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
                             processing_class=tokenizer, data_collator=DataCollatorWithPadding(tokenizer),
                             compute_metrics=compute_metrics)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.train()
    train_minutes = (time.time() - t0) / 60

    steps_per_epoch = -(-len(train_ds) // 16)
    history = trainer.state.log_history
    epochs = []
    for e in range(1, 4):
        chunk = step_losses[(e - 1) * steps_per_epoch: e * steps_per_epoch]
        ev = next(h for h in history if "eval_loss" in h and round(h["epoch"]) == e)
        epochs.append({"epoch": e, "train_loss_mean": float(np.mean(chunk)),
                       "val_loss": ev["eval_loss"], "val_accuracy": ev["eval_accuracy"],
                       "val_f1": ev["eval_f1"]})
    step_rows = [{"step": h["step"], "epoch": h["epoch"], "loss": h["loss"]}
                 for h in history if "loss" in h]

    # The lowest-validation-loss checkpoint is loaded at this point.
    final_val = trainer.evaluate(eval_dataset=val_ds, metric_key_prefix="val")
    final_eval = trainer.evaluate(eval_dataset=eval_ds, metric_key_prefix="eval500")
    total_minutes = (time.time() - t0) / 60
    best_epoch = min(epochs, key=lambda r: r["val_loss"])["epoch"]

    result = {
        "config": {"train_size": args.train_size, "learning_rate": args.lr, "seed": args.seed,
                   "model": MODEL_NAME, "batch_size": 16, "epochs": 3, "weight_decay": 0.01,
                   "lora": {"r": 16, "alpha": 32, "dropout": 0.1,
                            "target_modules": ["q_lin", "v_lin"], "task_type": "SEQ_CLS"},
                   "lr_scheduler": str(targs.lr_scheduler_type), "warmup_steps": targs.warmup_steps,
                   "optimizer": str(targs.optim),
                   "max_grad_norm": targs.max_grad_norm, "fp16": targs.fp16, "bf16": targs.bf16,
                   "max_length": tokenizer.model_max_length, "padding": "dynamic per batch", "log_every_steps": log_every,
                   "val_size": yelp_data.VAL_SIZE, "val_seed": yelp_data.VAL_SEED, "eval_size": len(eval_ds),
                   "best_model_metric": "validation loss (5,000-review set)"},
        "trainable_params": trainable, "total_params": total,
        "trainable_param_groups": trainable_groups,
        "per_epoch": epochs,
        "best_epoch": best_epoch,
        "final_train_loss_last_epoch": epochs[-1]["train_loss_mean"],
        "best_model_val": {"loss": final_val["val_loss"], "accuracy": final_val["val_accuracy"],
                           "f1": final_val["val_f1"]},
        "best_model_eval500": {"loss": final_eval["eval500_loss"],
                               "accuracy": final_eval["eval500_accuracy"],
                               "f1": final_eval["eval500_f1"]},
        "timing": {"train_minutes": train_minutes, "train_plus_final_eval_minutes": total_minutes},
        "peak_gpu_memory_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_gpu_memory_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "cuda": torch.version.cuda, "transformers": transformers.__version__,
                     "peft": peft.__version__, "datasets": hf_datasets.__version__,
                     "scikit-learn": sklearn.__version__,
                     "gpu": torch.cuda.get_device_name(0)},
    }
    json_path.write_text(json.dumps(result, indent=2))
    with open(results_dir / f"steps_{stem}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["step", "epoch", "loss"])
        w.writeheader()
        w.writerows(step_rows)
    # Keep the best model (adapter + trained head) outside git for later evaluation.
    trainer.save_model(str(Path(args.output_dir) / "models" / stem))
    shutil.rmtree(out_dir, ignore_errors=True)
    print(f"[{stem}] done in {total_minutes:.1f} min  val acc={result['best_model_val']['accuracy']:.4f} "
          f"eval500 acc={result['best_model_eval500']['accuracy']:.4f} "
          f"f1={result['best_model_eval500']['f1']:.4f}", flush=True)


def aggregate(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results_dir = Path(args.results_dir)
    runs = [json.loads(p.read_text()) for p in sorted(results_dir.glob("run_*.json"))]
    runs.sort(key=lambda r: (r["config"]["train_size"], r["config"]["learning_rate"], r["config"]["seed"]))
    fields = ["train_size", "learning_rate", "seed", "best_epoch", "final_train_loss", "val_loss",
              "val_accuracy", "val_f1", "eval500_loss", "eval500_accuracy", "eval500_f1",
              "train_minutes", "peak_mem_allocated_mib", "trainable_params"]
    with open(results_dir / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields)
        for r in runs:
            c, v, e = r["config"], r["best_model_val"], r["best_model_eval500"]
            w.writerow([c["train_size"], c["learning_rate"], c["seed"], r["best_epoch"],
                        round(r["final_train_loss_last_epoch"], 4), round(v["loss"], 4),
                        round(v["accuracy"], 4), round(v["f1"], 4), round(e["loss"], 4),
                        round(e["accuracy"], 4), round(e["f1"], 4),
                        round(r["timing"]["train_minutes"], 2),
                        round(r["peak_gpu_memory_allocated_mib"], 1), r["trainable_params"]])

    cells = sorted({(r["config"]["train_size"], r["config"]["learning_rate"]) for r in runs})
    colors = dict(zip(cells, plt.cm.tab10.colors))

    def draw(ax, getter, xlabel, ylabel, title):
        for cell in cells:
            series = [getter(r) for r in runs
                      if (r["config"]["train_size"], r["config"]["learning_rate"]) == cell]
            for x, y in series:
                ax.plot(x, y, color=colors[cell], alpha=0.35, lw=0.8)
            label = f"n={cell[0]}, lr={cell[1]:g} ({len(series)} seeds)"
            if len(series) > 1 and all(len(s[0]) == len(series[0][0]) for s in series):
                ax.plot(series[0][0], np.mean([s[1] for s in series], axis=0), color=colors[cell],
                        lw=2, label=label)
            else:
                ax.plot([], [], color=colors[cell], lw=2, label=label)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    draw(ax, lambda r: ([e["epoch"] for e in r["per_epoch"]], [e["val_loss"] for e in r["per_epoch"]]),
         "epoch", "validation loss (5,000 reviews)", "Validation loss per epoch")
    ax.set_xticks([1, 2, 3])
    fig.tight_layout()
    fig.savefig(results_dir / "val_loss_per_epoch.png", dpi=130)
    plt.close(fig)

    def step_series(r):
        c = r["config"]
        stem = run_stem(c["train_size"], c["learning_rate"], c["seed"])
        with open(results_dir / f"steps_{stem}.csv") as f:
            rows = list(csv.DictReader(f))
        return [float(x["epoch"]) for x in rows], [float(x["loss"]) for x in rows]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    draw(ax, step_series, "epoch (step / steps per epoch)",
         "training loss (mean over logging window)", "Training loss per logged step")
    fig.tight_layout()
    fig.savefig(results_dir / "train_loss_per_step.png", dpi=130)
    plt.close(fig)
    print(f"wrote summary.csv and plots for {len(runs)} runs")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--train-size", type=int, required=True)
    r.add_argument("--lr", type=float, required=True)
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--output-dir", required=True, help="scratch dir for checkpoints and saved models")
    r.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    r.add_argument("--log-every", type=int, default=0, help="default: 25 for 2k runs, 50 otherwise")
    r.add_argument("--force", action="store_true")
    r.set_defaults(fn=run)
    a = sub.add_parser("aggregate")
    a.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    a.set_defaults(fn=aggregate)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
