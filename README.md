# Housing-Market-BERT
For this project I wanted to make a buyer/sellers market house interactive map indicator, I had to find out more about how I can analyze different news articles  on housing to be able to do this. I needed a model that understood financial terms with a high accuracy. I needed a model that was able to quantify the sentiment of a finance article, which can be applied to the housing market.

## Data Sources
1. **The Guardian API**: News articles will be fetched programmatically through [The Guardian's Open Platform API](https://open-platform.theguardian.com/). I would be able to query articles using search terms combined with U.S. state names with housing-related keywords, like *California housing market*, *New York real estate*, *Florida home prices* and more. The API returns JSON responses showing the article headline, body text, publication date, and metadata. I'll pull in the most recent data and data from the last year to priortize the current housing market. However for testing, I intend to use previous years, like if possible the 2008 housing market crash. The only downside is creating the API key, but the API rate limit is generous allowing me to test how ever I want. It's up to 1 call per second, up to 500 calls per day, and access to over 1,900,000 pieces of content

2. **Yahoo Finance News (via yfinance)**: News articles will be fetched through the Python library using the `Search` function. There's no API key required and no hard rate limit specified, but there is an unspecified IP based rate limit. In addition, the library is unstable as times so I will save all articles I use to create reproducible results. 

## Models Used
1. **VADER (Valence Aware Dictionary and Sentiment Reasoner):** a sentiment analysis tool designed for social media and general news text. It gives us positive, negative, and neural score between -1 (most negative) and 1 (most positive). It gives us a non-neural baseline that shows how well FinBERT does compared to VADER. VADER isn't trained on financial language, so I expect it to underperform on the housing and finance news articles compared to FinBert.

2. **BERT (Bidirectional Encoder Representations from Transformers):** a neural baseline that compares to FinBERT without its domain adaptation to finance. It isolates the contributions of financial domain pretraining, so I expect this model to also underperform compared to FinBERT.

3. **FinBERT**: a domain specific neural model designed to analyze the sentiment of financial text. However, housing is a specific subdomain with its own vocabulary like *inventory*, *listing*, *escrow*, ...).

4. **HousingBERT**: I created a housing BERT that could outperform FinBERT, showing a three-way comparison (VADER -> BERT -> FinBERT -> Housing-BERT).




## Getting Started
1. uv venv
2. source .venv/bin/activate
3. uv pip install -r requirements.txt
4. streamlit run app.py


## Challenges and Limitations
It was difficult getting housing market articles for every U.S. state. I searched for more news APIs, but a lot of them either has bad API limits or costed money to use. Even with keywords Yahoo Finance and the Guardian brought articles that includes once or twice in the title or in the body text. The articles were often completely unrelated to the scope of the project. They were often about politics or a natural disaster, like *flood destroying homes*. 
