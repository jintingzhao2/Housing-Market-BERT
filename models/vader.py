from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from models.base import BaseModel


class VaderModel(BaseModel):
    def __init__(self):
        self.analyzer = SentimentIntensityAnalyzer()

    def score(self, title: str) -> dict[str, float]:
        scores = self.analyzer.polarity_scores(str(title))
        return {
            "negative": scores["neg"],
            "neutral": scores["neu"],
            "positive": scores["pos"],
        }


if __name__ == "__main__":
    model = VaderModel()
    print(
        model.score("The housing market is booming!")
    )  # {'neg': 0.0, 'neu': 1.0, 'pos': 0.0, 'compound': 0.0}
    print(
        model.score("The housing market is crashing!")
    )  # {'neg': 0.0, 'neu': 1.0, 'pos': 0.0, 'compound': 0.0}
    # This shows that Vader doesn't know booming and crashing are positive and negative words, respectively,
    # in the context of the housing market.
