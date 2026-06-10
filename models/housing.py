from transformers import pipeline

from models.base import BaseModel


class HousingBertModel(BaseModel):
    def __init__(self, model_dir: str = "housingbert") -> None:
        self.pipe = pipeline("sentiment-analysis", model=model_dir, top_k=None)

    def score(self, title: str) -> dict[str, float]:
        result = self.pipe([title], truncation=True)[0]
        by_name = {r["label"].lower(): r["score"] for r in result}
        return {
            "positive": by_name.get("seller", 0.0),
            "negative": by_name.get("buyer", 0.0),
            "neutral": by_name.get("neutral", 0.0),
        }
