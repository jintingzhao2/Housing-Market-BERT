import pandas as pd


from constants import HOUSING_KEYWORDS, EXCLUDE_KEYWORDS


def is_housing_market_related(title: str) -> bool:
    title = title.lower().strip()
    return any([keyword in title for keyword in HOUSING_KEYWORDS]) and not any(
        [keyword in title for keyword in EXCLUDE_KEYWORDS]
    )


def combine_news_df(guardian_df: pd.DataFrame, yahoo_df: pd.DataFrame) -> pd.DataFrame:
    return pd.concat(
        [guardian_df.assign(source="guardian"), yahoo_df.assign(source="yahoo")],
        ignore_index=True,
    )


if __name__ == "__main__":
    guardian_df = pd.read_csv("data/guardian_news.csv")
    yahoo_df = pd.read_csv("data/yahoo_news.csv")
    combined_df = combine_news_df(guardian_df, yahoo_df)
    combined_df.to_csv("data/combined_news.csv", index=False)
