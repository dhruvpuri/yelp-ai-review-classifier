"""Full fine-tune of an encoder (default ModernBERT-base) on the 10,000-review Yelp subset.

Per-epoch train/validation loss, accuracy and macro-F1 on the 5,000-review validation set are
written to results/main/run_<name>_seed<seed>.json; step-level training loss goes to a CSV next
to it. The best epoch (lowest validation loss) is kept and saved to <output-dir>/models/.
Test-set scoring is done by evaluate.py.

  python train.py --seed 42 --output-dir <scratch dir>
"""
import argparse
import csv
import json
import platform
import shutil
import time
from pathlib import Path

import numpy as np

import yelp_data

REPO_ROOT = Path(__file__).resolve().parent


def run_name(model: str, seed: int) -> str:
    return f"{model.split('/')[-1]}_seed{seed}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="answerdotai/ModernBERT-base")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--output-dir", required=True, help="scratch dir for checkpoints and saved models")
    p.add_argument("--results-dir", default=str(REPO_ROOT / "results" / "main"))
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    import datasets as hf_datasets
    import sklearn
    import torch
    import transformers
    from sklearn.metrics import accuracy_score, f1_score
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)

    name = run_name(args.model, args.seed)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / f"run_{name}.json"
    if json_path.exists() and not args.force:
        print(f"skip {name}: result exists")
        return
    assert torch.cuda.is_available(), "CUDA is required"

    splits = yelp_data.load_splits()
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    def prepare(examples):
        out = tokenizer(examples["text"], truncation=True, max_length=args.max_length)
        out["labels"] = examples["label"]
        return out

    def tok(ds):
        return ds.map(prepare, batched=True, remove_columns=ds.column_names)

    train_ds, val_ds = tok(splits["train_10000"]), tok(splits["val_5000"])

    set_seed(args.seed)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=yelp_data.NUM_LABELS)
    model.to("cuda")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{name}] device={next(model.parameters()).device} params={n_params:,} "
          f"train={len(train_ds)} val={len(val_ds)}", flush=True)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {"accuracy": accuracy_score(labels, preds), "f1": f1_score(labels, preds, average="macro")}

    step_losses: list[float] = []

    class LoggingTrainer(Trainer):
        """Records the loss of every optimizer step for exact per-epoch means."""

        def training_step(self, *a, **kw):
            loss = super().training_step(*a, **kw)
            step_losses.append(float(loss.detach()))
            return loss

    out_dir = Path(args.output_dir) / name
    targs = TrainingArguments(
        output_dir=str(out_dir),
        learning_rate=args.lr,
        lr_scheduler_type="linear",
        warmup_steps=args.warmup_ratio,  # a float below 1 is a fraction of total steps
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=64,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        bf16=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        save_total_limit=1,
        logging_steps=args.log_every,
        seed=args.seed,
        report_to="none",
        disable_tqdm=True,
    )
    trainer = LoggingTrainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
                             processing_class=tokenizer, data_collator=DataCollatorWithPadding(tokenizer),
                             compute_metrics=compute_metrics)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.train()
    minutes = (time.time() - t0) / 60

    steps_per_epoch = -(-len(train_ds) // args.batch_size)
    history = trainer.state.log_history
    epochs = []
    for e in range(1, args.epochs + 1):
        chunk = step_losses[(e - 1) * steps_per_epoch: e * steps_per_epoch]
        ev = next(h for h in history if "eval_loss" in h and round(h["epoch"]) == e)
        epochs.append({"epoch": e, "train_loss_mean": float(np.mean(chunk)), "val_loss": ev["eval_loss"],
                       "val_accuracy": ev["eval_accuracy"], "val_f1": ev["eval_f1"]})
    step_rows = [{"step": h["step"], "epoch": h["epoch"], "loss": h["loss"]} for h in history if "loss" in h]

    model_dir = Path(args.output_dir) / "models" / name
    trainer.save_model(str(model_dir))
    result = {
        "config": {"model": args.model, "seed": args.seed, "learning_rate": args.lr,
                   "batch_size": args.batch_size, "epochs": args.epochs, "max_length": args.max_length,
                   "weight_decay": 0.01, "lr_scheduler": "linear", "warmup_ratio": args.warmup_ratio,
                   "precision": "bf16 mixed", "optimizer": str(targs.optim),
                   "max_grad_norm": targs.max_grad_norm, "padding": "dynamic (per batch)",
                   "train_size": len(train_ds), "val_size": len(val_ds),
                   "best_model_metric": "validation loss"},
        "params": n_params,
        "per_epoch": epochs,
        "best_epoch": min(epochs, key=lambda r: r["val_loss"])["epoch"],
        "final_train_loss_last_epoch": epochs[-1]["train_loss_mean"],
        "train_minutes": minutes,
        "peak_gpu_memory_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_gpu_memory_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "model_dir_name": name,
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "cuda": torch.version.cuda, "transformers": transformers.__version__,
                     "datasets": hf_datasets.__version__, "scikit-learn": sklearn.__version__,
                     "gpu": torch.cuda.get_device_name(0)},
    }
    json_path.write_text(json.dumps(result, indent=2))
    with open(results_dir / f"steps_{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["step", "epoch", "loss"])
        w.writeheader()
        w.writerows(step_rows)
    shutil.rmtree(out_dir, ignore_errors=True)
    print(f"[{name}] done in {minutes:.1f} min, best epoch {result['best_epoch']}, "
          f"peak {result['peak_gpu_memory_allocated_mib']:.0f} MiB", flush=True)


if __name__ == "__main__":
    main()
