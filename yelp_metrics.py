"""Pure helpers shared by evaluate.py and the prompted baseline: reply parsing and the
star-rating metrics. Labels are 0-4 (stars minus one); a prediction of -1 means "no answer"."""
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

NUM_LABELS = 5


def parse_stars(reply: str) -> int | None:
    """First digit 1-5 in a model reply, or None when the reply holds no such digit."""
    for ch in reply:
        if ch in "12345":
            return int(ch)
    return None


def metrics_from_predictions(preds: np.ndarray, labels: np.ndarray) -> dict:
    """Accuracy, macro-F1 over the five classes, off-by-one accuracy and the confusion matrix."""
    return {"n": int(len(labels)),
            "accuracy": float(accuracy_score(labels, preds)),
            "macro_f1": float(f1_score(labels, preds, labels=range(NUM_LABELS), average="macro")),
            "off_by_one_accuracy": float(np.mean((preds >= 0) & (np.abs(preds - labels) <= 1))),
            "confusion_matrix": confusion_matrix(labels, preds, labels=range(NUM_LABELS)).tolist()}
