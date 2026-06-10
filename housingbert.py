import os

from dotenv import load_dotenv
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from constants import FINBERT_MODEL_ID, RANDOM_SEED

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

torch.manual_seed(RANDOM_SEED)
load_dotenv()

LABELS = ["buyer", "seller", "neutral"]
LABELS_TO_ID = dict(zip(LABELS, range(len(LABELS))))


def load_labeled(path: str = "data/combined_news_labeled.csv") -> pd.DataFrame:
    return (
        pd.read_csv(path)
        .assign(label=lambda x: x["label"].astype(str).str.strip().str.lower())
        .query("label in @LABELS")
        .reset_index(drop=True)
    )


def fine_tune(tokenizer, titles, labels, epochs=8, batch_size=8, lr=3e-5):
    model = AutoModelForSequenceClassification.from_pretrained(
        FINBERT_MODEL_ID, num_labels=len(LABELS), ignore_mismatched_sizes=True
    )
    model.train()
    enc = tokenizer(
        titles, truncation=True, padding=True, max_length=64, return_tensors="pt"
    )
    y = torch.tensor(labels)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for _ in range(epochs):
        for idx in torch.randperm(len(titles)).split(batch_size):
            opt.zero_grad()
            loss = model(**{k: v[idx] for k, v in enc.items()}, labels=y[idx]).loss
            loss.backward()
            opt.step()
    return model


if __name__ == "__main__":
    df = load_labeled()
    titles = df["title"].tolist()
    y = df["label"].map(LABELS_TO_ID).to_numpy()
    tokenizer = AutoTokenizer.from_pretrained(FINBERT_MODEL_ID)
    final = fine_tune(tokenizer, titles, y)
    final.config.id2label = dict(enumerate(LABELS))
    final.config.label2id = LABELS_TO_ID
    final.save_pretrained("housingbert")
    tokenizer.save_pretrained("housingbert")
