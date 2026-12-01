"""Score a trained model on the held-out Yelp test subsets and the Amazon 5-star subset.

  python evaluate.py score --name modernbert_seed42 --model-dir <saved model dir>
  python evaluate.py summarize

`score` handles two kinds of saved model: a full fine-tune (a plain checkpoint, scored with
bf16 autocast, truncated at 256 tokens, as trained) and a LoRA adapter (detected by
adapter_config.json; scored in fp32, truncated at 512 tokens, as trained). For each test set it
reports accuracy, macro-F1, off-by-one accuracy (prediction within one star) and the 5x5
confusion matrix. Speed is milliseconds per review at batch size 32, measured on the 1,000-review
subset after a warm-up. Results go to results/main/<name>.json and a confusion-matrix PNG.
"""
import argparse
import csv
import json
import re
import time
from pathlib import Path

import numpy as np

import yelp_data
from yelp_metrics import metrics_from_predictions

REPO_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = REPO_ROOT / "results" / "main"
AMAZON_REPO = "yassiracharki/Amazon_Reviews_for_Sentiment_Analysis_fine_grained_5_classes"
AMAZON_SIZE = 5000
AMAZON_SEED = 21
SPEED_BATCH = 32
SPEED_WARMUP_BATCHES = 3


def amazon_subset(results_dir: Path):
    """Fixed stratified 5,000-review subset (1,000 per star) of the Amazon Review Full test split."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(AMAZON_REPO, "test.csv", repo_type="dataset")
    df = pd.read_csv(path, header=0, names=["label", "title", "text"])
    df["label"] = df["label"].astype(int) - 1
    df = df.dropna(subset=["text"]).reset_index(drop=True)
    idx = yelp_data.stratified(df["label"].to_numpy(), np.arange(len(df)), AMAZON_SIZE, AMAZON_SEED)
    (results_dir / "amazon_subset_indices.json").write_text(
        json.dumps({"source": AMAZON_REPO, "file": "test.csv", "seed": AMAZON_SEED,
                    "indices": idx.tolist()}))
    sub = df.iloc[idx]
    return sub["text"].astype(str).tolist(), sub["label"].tolist()


def dir_size_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 2**20


def score(args):
    import torch
    from peft import PeftConfig, PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    assert torch.cuda.is_available(), "CUDA is required"
    model_dir = Path(args.model_dir)
    is_lora = (model_dir / "adapter_config.json").exists()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    if is_lora:
        base_name = PeftConfig.from_pretrained(str(model_dir)).base_model_name_or_path
        base = AutoModelForSequenceClassification.from_pretrained(base_name, num_labels=yelp_data.NUM_LABELS)
        model = PeftModel.from_pretrained(base, str(model_dir))
        pad, max_len, amp = "longest", 512, False
    else:
        model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
        pad, max_len, amp = "longest", 256, True
    model.to("cuda").eval()
    params = sum(p.numel() for p in model.parameters())

    def predict(texts: list[str], time_it: bool = False):
        preds, elapsed = [], 0.0
        for i in range(0, len(texts), SPEED_BATCH):
            enc = tokenizer(texts[i:i + SPEED_BATCH], padding=pad, truncation=True, max_length=max_len,
                            return_tensors="pt").to("cuda")
            torch.cuda.synchronize()
            t = time.perf_counter()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                logits = model(**enc).logits
            torch.cuda.synchronize()
            elapsed += time.perf_counter() - t
            preds.append(logits.argmax(-1).cpu().numpy())
        return np.concatenate(preds), elapsed

    splits = yelp_data.load_splits()
    sets = {"yelp_test_10000": splits["test_10000"], "yelp_test_1000": splits["test_1000"]}
    texts_labels = {k: (v["text"], np.array(v["label"])) for k, v in sets.items()}
    if not args.skip_amazon:
        a_texts, a_labels = amazon_subset(RESULTS_DIR)
        texts_labels["amazon_test_5000"] = (a_texts, np.array(a_labels))

    # Warm-up (cudnn / allocator) before any timed pass.
    predict(texts_labels["yelp_test_1000"][0][:SPEED_BATCH * SPEED_WARMUP_BATCHES])
    out = {"name": args.name, "model_dir": model_dir.name, "kind": "lora" if is_lora else "full",
           "params": params, "checkpoint_size_mb": dir_size_mb(model_dir),
           "inference": {"padding": pad, "max_length": max_len, "autocast_bf16": amp,
                         "batch_size": SPEED_BATCH}, "sets": {}}
    for key, (texts, labels) in texts_labels.items():
        preds, seconds = predict(texts)
        out["sets"][key] = metrics_from_predictions(preds, labels)
        if key == "yelp_test_1000":
            # The timed pass is a second run so the first (scored) pass absorbs any lazy init.
            _, seconds = predict(texts)
            out["ms_per_review_batch32"] = 1000 * seconds / len(texts)
    out["peak_gpu_memory_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"{args.name}.json").write_text(json.dumps(out, indent=2))
    plot_confusions(args.name, out)
    for k, v in out["sets"].items():
        print(f"[{args.name}] {k}: acc={v['accuracy']:.4f} f1={v['macro_f1']:.4f} off1={v['off_by_one_accuracy']:.4f}")
    print(f"[{args.name}] {out['ms_per_review_batch32']:.2f} ms/review, {params:,} params, "
          f"{out['checkpoint_size_mb']:.1f} MB")


def plot_confusions(name: str, result: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(result["sets"])
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4), squeeze=False)
    for ax, (key, m) in zip(axes[0], result["sets"].items()):
        cm = np.array(m["confusion_matrix"])
        ax.imshow(cm / cm.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] / cm[i].sum() > 0.5 else "black")
        ax.set_xticks(range(5), range(1, 6))
        ax.set_yticks(range(5), range(1, 6))
        ax.set_xlabel("predicted stars")
        ax.set_ylabel("true stars")
        ax.set_title(f"{key}\nacc {m['accuracy']:.3f}  F1 {m['macro_f1']:.3f}", fontsize=9)
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"confusion_{name}.png", dpi=120)
    plt.close(fig)


def model_group(name: str) -> str:
    """Model name without its trailing _seed<N>, so seeds of one model share a group."""
    return re.sub(r"_seed\d+$", "", name)


def summarize(_args):
    rows, per_group = [], {}
    for p in sorted(RESULTS_DIR.glob("*.json")):
        d = json.loads(p.read_text())
        if "sets" not in d:
            continue
        for key, m in d["sets"].items():
            rows.append([d["name"], d["kind"], key, m["n"], round(m["accuracy"], 4), round(m["macro_f1"], 4),
                         round(m["off_by_one_accuracy"], 4), round(d["ms_per_review_batch32"], 2),
                         d["params"], d["checkpoint_size_mb"] and round(d["checkpoint_size_mb"], 1)])
            per_group.setdefault((model_group(d["name"]), d["kind"], key), []).append(m)
    with open(RESULTS_DIR / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "kind", "eval_set", "n", "accuracy", "macro_f1", "off_by_one_accuracy",
                    "ms_per_review (batch 32; prompted: sequential)", "params", "checkpoint_mb"])
        w.writerows(rows)
    metrics = ("accuracy", "macro_f1", "off_by_one_accuracy")
    with open(RESULTS_DIR / "summary_by_model.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "kind", "eval_set", "n_seeds"]
                   + [f"{m}_{stat}" for m in metrics for stat in ("mean", "min", "max")])
        for (group, kind, key), ms in per_group.items():
            vals = [[m[k] for m in ms] for k in metrics]
            w.writerow([group, kind, key, len(ms)]
                       + [round(f(v), 4) for v in vals for f in (np.mean, min, max)])
    print(f"wrote summary.csv ({len(rows)} rows) and summary_by_model.csv ({len(per_group)} rows)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--name", required=True)
    s.add_argument("--model-dir", required=True)
    s.add_argument("--skip-amazon", action="store_true")
    s.set_defaults(fn=score)
    m = sub.add_parser("summarize")
    m.set_defaults(fn=summarize)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
