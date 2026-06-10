import pandas as pd
from models.hf import TransformerModel
from models.vader import VaderModel
from models.housing import HousingBertModel

from constants import BERT_MODEL_ID, FINBERT_MODEL_ID
from models.base import BaseModel
import classify

BERT = TransformerModel(BERT_MODEL_ID)
FINBERT = TransformerModel(FINBERT_MODEL_ID)
VADER = VaderModel()
HOUSINGBERT = HousingBertModel()


def score_articles(df: pd.DataFrame, model: BaseModel) -> pd.DataFrame:
    return (
        df.assign(model_score=lambda df: df.title.map(model.score))
        .assign(
            positive=lambda df: df.model_score.map(lambda x: x["positive"]),
            negative=lambda df: df.model_score.map(lambda x: x["negative"]),
            neutral=lambda df: df.model_score.map(lambda x: x["neutral"]),
        )
        .drop(columns="model_score")
    )


def aggregate_scores(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("state")[["positive", "negative", "neutral"]].mean()


def apply_classifier(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(
        sentiment=lambda df: df.apply(
            lambda row: classify.classify(
                sentiment={
                    "positive": row["positive"],
                    "negative": row["negative"],
                    "neutral": row["neutral"],
                }
            ),
            axis=1,
        )
    )


# if __name__ == "__main__":
# combined_df = pd.read_csv("data/combined_news.csv")
# scored_df = score_articles(combined_df, BERT)
# scored_df.to_csv("data/bert_scored_news.csv", index=False)

# scored_df = score_articles(combined_df, FINBERT)
# scored_df.to_csv("data/finbert_scored_news.csv", index=False)

# scored_df = score_articles(combined_df, VADER)
# scored_df.to_csv("data/vader_scored_news.csv", index=False)

# aggregated_vader = aggregate_scores(df=pd.read_csv("data/vader_scored_news.csv"))
# aggregated_vader.to_csv("data/vader_aggregated_scores.csv")

# aggregated_bert = aggregate_scores(df=pd.read_csv("data/bert_scored_news.csv"))
# aggregated_bert.to_csv("data/bert_aggregated_scores.csv")

# aggregated_finbert = aggregate_scores(
#     df=pd.read_csv("data/finbert_scored_news.csv")
# )
# aggregated_finbert.to_csv("data/finbert_aggregated_scores.csv")

# classified_vader = apply_classifier(
#     df=pd.read_csv("data/vader_aggregated_scores.csv")
# )
# classified_vader.to_csv("data/vader_classified_scores.csv", index=False)

# classified_bert = apply_classifier(
#     df=pd.read_csv("data/bert_aggregated_scores.csv")
# )
# classified_bert.to_csv("data/bert_classified_scores.csv", index=False)

# classified_finbert = apply_classifier(
#     df=pd.read_csv("data/finbert_aggregated_scores.csv")
# )
# classified_finbert.to_csv("data/finbert_classified_scores.csv", index=False)
