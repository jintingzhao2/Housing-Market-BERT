import pandas as pd

from transform import combine_news_df, is_housing_market_related
from aggregate import (
    BERT,
    FINBERT,
    VADER,
    aggregate_scores,
    apply_classifier,
    score_articles,
)
from models.housing import HousingBertModel

MODELS = {
    "vader": VADER,
    "finbert": FINBERT,
    "bert": BERT,
    "housingbert": HousingBertModel(),
}


def load_articles() -> pd.DataFrame:
    guardian_df = pd.read_csv("data/guardian_news.csv")
    yahoo_df = pd.read_csv("data/yahoo_news.csv")
    return (
        combine_news_df(guardian_df=guardian_df, yahoo_df=yahoo_df)
        .loc[lambda df: df["title"].map(is_housing_market_related)]
        .reset_index(drop=True)
    )


def run_model(df: pd.DataFrame, model) -> pd.DataFrame:
    return (
        df.pipe(score_articles, model=model)
        .pipe(aggregate_scores)
        .pipe(apply_classifier)
        .reset_index()
    )


def run() -> dict[str, pd.DataFrame]:
    df = load_articles()
    verdicts = {}
    for name, model in MODELS.items():
        print(f"Running model: {name}")
        result = run_model(df=df, model=model)
        verdicts[name] = result.set_index("state")["sentiment"]
    return pd.DataFrame(verdicts)


def run_detailed() -> pd.DataFrame:
    df = load_articles()
    return df[["state", "title", "link", "source"]].assign(
        **{
            name: apply_classifier(score_articles(df, model))["sentiment"]
            for name, model in MODELS.items()
        }
    )


if __name__ == "__main__":
    verdicts = run()
    verdicts.to_csv("data/model_verdicts.csv")
