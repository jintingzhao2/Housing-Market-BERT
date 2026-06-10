from transformers import pipeline
from dotenv import load_dotenv

from models.base import BaseModel


load_dotenv()


class TransformerModel(BaseModel):
    def __init__(self, model_id: str):
        self.pipe = pipeline("sentiment-analysis", model=model_id, top_k=None)

    def score(self, title: str) -> dict[str, float]:
        result = self.pipe([title], truncation=True)[0]
        by_name = {r["label"].lower(): r["score"] for r in result}
        return {
            "positive": by_name.get("positive", 0.0),
            "negative": by_name.get("negative", 0.0),
            "neutral": by_name.get("neutral", 0.0),
        }


if __name__ == "__main__":
    bert = TransformerModel("cardiffnlp/twitter-roberta-base-sentiment-latest")
    finbert = TransformerModel("ProsusAI/finbert")

    print("BERT:")
    print(bert.score("The housing market is booming!"))
    print(bert.score("The housing market is crashing!"))
    print(bert.score("The housing market is stable."))

    print("\nFinBERT:")
    print(finbert.score("The housing market is booming!"))
    print(finbert.score("The housing market is crashing!"))
    print(finbert.score("The housing market is stable."))
