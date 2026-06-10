from typing import Final
from collections import defaultdict

import pandas as pd
import yfinance as yf
import us

from constants import HOUSING_KEYWORDS

NEWS_LIMIT: Final[int] = 100


def get_news(query: str):
    print(f"Running query: {query}")
    search = yf.Search(query=query, news_count=NEWS_LIMIT)
    news = search.news
    return news


def get_news_for_us():
    all_state_news = defaultdict(list)
    for state in us.states.STATES:
        for keyword in HOUSING_KEYWORDS:
            query = f"{state.name} {keyword}"
            news = get_news(query=query)
            all_state_news[state.name].extend(news)
    return all_state_news


def get_news_for_us_df():
    all_state_news = get_news_for_us()
    return (
        pd.DataFrame([all_state_news])
        .T.reset_index()
        .explode(0)
        .rename(columns={0: "article", "index": "state"})
        .dropna()
        .assign(
            id=lambda df: df["article"].map(lambda x: x.get("uuid")),
            title=lambda df: df["article"].map(lambda x: x.get("title")),
            link=lambda df: df["article"].map(lambda x: x.get("link")),
        )
        .drop(columns="article")
        .drop_duplicates(subset="id")
    )


if __name__ == "__main__":
    get_news_for_us_df().to_csv("yahoo_news.csv", index=False)
