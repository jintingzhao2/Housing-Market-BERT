from typing import Final

import pandas as pd

from aggregate import (
    BERT,
    FINBERT,
    VADER,
    HOUSINGBERT,
    score_articles,
    apply_classifier,
)
from models.base import BaseModel

LABELED_PATH: Final[str] = "data/combined_news_labeled.csv"
CLASSES: Final[list[str]] = ["buyer", "seller", "neutral"]

VERDICT_TO_LABEL: Final[dict[str, str]] = {
    "BUYER'S MARKET": "buyer",
    "SELLER'S MARKET": "seller",
    "NEUTRAL": "neutral",
}

MODELS: Final[dict[str, BaseModel]] = {
    "vader": VADER,
    "bert": BERT,
    "finbert": FINBERT,
    "housingbert": HOUSINGBERT,
}


def predict(df: pd.DataFrame, model: BaseModel) -> pd.Series:
    """Per-headline predicted gold-label for one model."""
    scored = apply_classifier(score_articles(df, model))
    return scored["sentiment"].map(VERDICT_TO_LABEL)


def per_class_f1(y_true: pd.Series, y_pred: pd.Series, cls: str) -> float:
    tp = int(((y_pred == cls) & (y_true == cls)).sum())
    fp = int(((y_pred == cls) & (y_true != cls)).sum())
    fn = int(((y_pred != cls) & (y_true == cls)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def metrics(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
    accuracy = float((y_true == y_pred).mean())
    f1s = {cls: per_class_f1(y_true, y_pred, cls) for cls in CLASSES}
    macro_f1 = sum(f1s.values()) / len(CLASSES)
    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        **{f"f1_{cls}": f1s[cls] for cls in CLASSES},
    }


def run() -> pd.DataFrame:
    df = pd.read_csv(LABELED_PATH)
    y_true = df["label"]
    rows = {}
    for name, model in MODELS.items():
        print(f"Evaluating model: {name}")
        rows[name] = metrics(y_true, predict(df, model))
    return pd.DataFrame(rows).T


if __name__ == "__main__":
    n = pd.read_csv(LABELED_PATH).shape[0]
    results = run().astype(float).round(3)
    results.to_csv("data/model_metrics.csv")
    print()
    print(f"Hand-labeled set: {n} headlines (20 neutral / 18 seller / 11 buyer)")
    print(results.to_string())
    print(
        "\nNote: housingbert was trained on these 49 headlines (train-on-test); its metrics are optimistic."
    )
