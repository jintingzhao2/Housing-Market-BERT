from typing import List

HOUSING_KEYWORDS: List[str] = [
    "housing market",
    "homes",
    "houses",
    "real estate",
    "home prices",
    "mortgage rates",
    "mortgages",
    "housing affordability",
    "home sales",
    "housing inventory",
    "rent prices",
    "interest rates",
    "rent",
    "apartments",
    "condos",
    "townhomes",
    "foreclosures",
]

EXCLUDE_KEYWORDS = [
    "wildfire",
    "evacuate",
    "flood",
    "raid",
    "killed",
    "shooting",
    "arrest",
    "crime",
]
BERT_MODEL_ID: str = "cardiffnlp/twitter-roberta-base-sentiment-latest"
FINBERT_MODEL_ID: str = "ProsusAI/finbert"
RANDOM_SEED: int = 42
