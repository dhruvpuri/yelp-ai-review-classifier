import json
from pathlib import Path

import pytest

SPLITS = json.loads((Path(__file__).resolve().parent.parent / "results" / "splits.json").read_text())
EXPECTED_SIZES = {"original_2000": 2000, "val_5000": 5000, "train_10000": 10000,
                  "test_10000": 10000, "test_1000": 1000, "eval_500": 500}
TRAIN_SPLIT_INDEX_SETS = ("original_2000", "val_5000", "train_10000")
YELP_TRAIN_ROWS = 650_000
YELP_TEST_ROWS = 50_000


@pytest.mark.parametrize("name,size", EXPECTED_SIZES.items())
def test_split_size_and_no_duplicates(name, size):
    assert len(SPLITS[name]) == size
    assert len(set(SPLITS[name])) == size


def test_validation_is_disjoint_from_training_subsets():
    val = set(SPLITS["val_5000"])
    assert not val & set(SPLITS["train_10000"])
    assert not val & set(SPLITS["original_2000"])


def test_test_subset_is_nested():
    assert set(SPLITS["test_1000"]) <= set(SPLITS["test_10000"])


def test_indices_are_in_range():
    for name in TRAIN_SPLIT_INDEX_SETS:
        assert 0 <= min(SPLITS[name]) and max(SPLITS[name]) < YELP_TRAIN_ROWS
    for name in ("test_10000", "test_1000", "eval_500"):
        assert 0 <= min(SPLITS[name]) and max(SPLITS[name]) < YELP_TEST_ROWS
