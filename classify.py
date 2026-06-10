from typing import Final

THRESHOLD: Final[float] = 0.05


def compound(sentiment: dict[str, float]) -> float:
    return sentiment["positive"] - sentiment["negative"]


def classify(sentiment: dict[str, float]) -> str:
    comp = compound(sentiment)
    if comp > THRESHOLD:
        return "SELLER'S MARKET"
    elif comp < -THRESHOLD:
        return "BUYER'S MARKET"
    else:
        return "NEUTRAL"


if __name__ == "__main__":
    print(
        classify({"positive": 0.8, "negative": 0.1, "neutral": 0.1})
    )  # SELLER'S MARKET
    print(
        classify({"positive": 0.1, "negative": 0.8, "neutral": 0.1})
    )  # BUYER'S MARKET
    print(classify({"positive": 0.4, "negative": 0.3, "neutral": 0.3}))  # NEUTRAL
