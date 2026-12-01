"""Fixed, reproducible data splits for yelp_review_full, shared by the experiments and by
train.py / evaluate.py.

Splits (all indices refer to the official `train` / `test` splits of yelp_review_full):
  original_2000  first 2,000 of `train.shuffle(seed=42)`: the subset of the original small run
  val_5000       random 5,000 train reviews, disjoint from original_2000 and from every
                 training subset
  train_10000    stratified 10,000 train reviews (2,000 per star), disjoint from val_5000
  test_10000     stratified 10,000 test reviews (2,000 per star)
  test_1000      stratified 1,000 of test_10000 (200 per star)
  eval_500       first 500 of `test.shuffle(seed=42)`: the original small run's eval subset
"""
import json
from pathlib import Path

import numpy as np
from datasets import load_dataset

DATA_SEED = 42
ORIGINAL_TRAIN_SIZE = 2000
ORIGINAL_EVAL_SIZE = 500
VAL_SIZE = 5000
VAL_SEED = 1234
TRAIN_SEED = 7
TEST_SEED = 11
TEST_SMALL_SEED = 12
NUM_LABELS = 5
DATASET_ID = "Yelp/yelp_review_full"  # canonical hub id of yelp_review_full


def label_to_stars(label: int) -> int:
    """Dataset label 0-4 to a 1-5 star rating."""
    return label + 1


def stars_to_label(stars: int) -> int:
    """Star rating 1-5 to the dataset label 0-4."""
    return stars - 1


def stratified(labels: np.ndarray, pool: np.ndarray, size: int, seed: int) -> np.ndarray:
    """`size` indices from `pool`, equal count per class, shuffled."""
    rng = np.random.default_rng(seed)
    parts = [rng.choice(pool[labels[pool] == c], size=size // NUM_LABELS, replace=False)
             for c in range(NUM_LABELS)]
    idx = np.concatenate(parts)
    rng.shuffle(idx)
    return idx


def compute_split_indices(train_split, test_split) -> dict[str, np.ndarray]:
    n_train = len(train_split)
    perm = np.random.default_rng(DATA_SEED).permutation(n_train)
    # Guard: the rebuilt permutation must equal what datasets.shuffle produces.
    check = train_split.shuffle(seed=DATA_SEED).select(range(8))
    assert check["text"] == train_split.select(perm[:8].tolist())["text"], "permutation mismatch"
    original = perm[:ORIGINAL_TRAIN_SIZE]

    train_labels = np.array(train_split["label"])
    candidates = np.setdiff1d(np.arange(n_train), original)
    val = np.sort(np.random.default_rng(VAL_SEED).choice(candidates, size=VAL_SIZE, replace=False))
    pool = np.setdiff1d(np.arange(n_train), val)
    train_10k = stratified(train_labels, pool, 10000, TRAIN_SEED)

    test_labels = np.array(test_split["label"])
    test_10k = stratified(test_labels, np.arange(len(test_split)), 10000, TEST_SEED)
    # The 1,000-review subset is stratified within test_10k.
    sub = stratified(test_labels[test_10k], np.arange(len(test_10k)), 1000, TEST_SMALL_SEED)
    test_1k = test_10k[sub]

    eval_500 = np.random.default_rng(DATA_SEED).permutation(len(test_split))[:ORIGINAL_EVAL_SIZE]
    check = test_split.shuffle(seed=DATA_SEED).select(range(8))
    assert check["text"] == test_split.select(eval_500[:8].tolist())["text"], "test permutation mismatch"

    assert not set(train_10k.tolist()) & set(val.tolist()), "train/val overlap"
    assert not set(original.tolist()) & set(val.tolist()), "original/val overlap"
    return {"original_2000": original, "val_5000": val, "train_10000": train_10k,
            "test_10000": test_10k, "test_1000": test_1k, "eval_500": eval_500}


def load_splits() -> dict:
    """Return {name: Dataset} for every split, built from the fixed indices."""
    dataset = load_dataset(DATASET_ID)
    idx = compute_split_indices(dataset["train"], dataset["test"])
    out = {}
    for name, ix in idx.items():
        source = dataset["test"] if name.startswith(("test", "eval")) else dataset["train"]
        out[name] = source.select(ix.tolist())
    return out


def write_splits_json(path: Path) -> None:
    dataset = load_dataset(DATASET_ID)
    idx = compute_split_indices(dataset["train"], dataset["test"])
    payload = {"source": "yelp_review_full",
               "note": "indices into the official train split (original_2000, val_5000, "
                       "train_10000) or test split (test_10000, test_1000, eval_500)",
               "seeds": {"shuffle": DATA_SEED, "val": VAL_SEED, "train_10000": TRAIN_SEED,
                         "test_10000": TEST_SEED, "test_1000": TEST_SMALL_SEED},
               **{k: v.tolist() for k, v in idx.items()}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
