from datetime import datetime, timedelta
import os
from typing import Any
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import requests
from dotenv import load_dotenv
import us

from constants import HOUSING_KEYWORDS

load_dotenv()

GUARDIAN_URL = "https://content.guardianapis.com/search"
GUARDIAN_DAYS_BACK = 30
GUARDIAN_PAGE_SIZE = 100


def get_state_news(state: str) -> list[dict[str, Any]]:
    print(f"Fetching news for {state}")
    from_date = (datetime.now() - timedelta(days=GUARDIAN_DAYS_BACK)).strftime(
        "%Y-%m-%d"
    )
    response = requests.get(
        "https://content.guardianapis.com/search",
        params={
            "q": f"{state} AND ({' OR '.join(HOUSING_KEYWORDS)})",
            "from-date": from_date,
            "order-by": "relevance",
            "page-size": 100,
            "lang": "en",
            "api-key": os.environ["GUARDIAN_API_KEY"],
        },
        timeout=60,
    )
    data = response.json()
    return data["response"]["results"]


def get_all_state_news() -> pd.DataFrame:
    all_guardian_state_news = {}
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = {
            executor.submit(get_state_news, state.name): state.name
            for state in us.states.STATES
        }
        for future in futures:
            state_name = futures[future]
            try:
                all_guardian_state_news[state_name] = future.result()
            except Exception as e:
                print(f"Error fetching news for {state_name}: {e}")
    return (
        pd.DataFrame([all_guardian_state_news])
        .T.reset_index()
        .explode(0)
        .rename(columns={0: "article", "index": "state"})
        .dropna()
        .assign(
            id=lambda df: df["article"].map(lambda x: x.get("id")),
            title=lambda df: df["article"].map(lambda x: x.get("webTitle")),
            link=lambda df: df["article"].map(lambda x: x.get("webUrl")),
        )
        .drop(columns="article")
        .drop_duplicates(subset="id")
    )


if __name__ == "__main__":
    get_all_state_news().to_csv("guardian_news.csv", index=False)
