import os

import pandas as pd
import plotly.express as px
import streamlit as st
import us

import pipeline

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
st.set_page_config(page_title="US Housing Market Sentiment", layout="wide")

MARKET_COLORS = {
    "SELLER'S MARKET": "#d62728",
    "BUYER'S MARKET": "#1f77b4",
    "NEUTRAL": "#cfcfcf",
}


@st.cache_data(show_spinner="Scoring articles for each model")
def get_detailed() -> pd.DataFrame:
    return pipeline.run_detailed()


def state_summary(detailed: pd.DataFrame, model: str) -> pd.DataFrame:
    return (
        detailed.groupby("state")[model]
        .agg(
            verdict=lambda s: s.value_counts().idxmax(),
            seller=lambda s: (s == "SELLER'S MARKET").sum(),
            buyer=lambda s: (s == "BUYER'S MARKET").sum(),
            neutral=lambda s: (s == "NEUTRAL").sum(),
            total="size",
        )
        .reset_index()
        .assign(
            code=lambda df: df["state"].map(us.states.mapping("name", "abbr")),
            seller_pct=lambda df: (df["seller"] / df["total"] * 100).round().astype(int),
            buyer_pct=lambda df: (df["buyer"] / df["total"] * 100).round().astype(int),
            neutral_pct=lambda df: (df["neutral"] / df["total"] * 100).round().astype(int),
        )
        .dropna(subset=["code"])
    )


def market_map(summary: pd.DataFrame):
    fig = px.choropleth(
        summary,
        locations="code",
        locationmode="USA-states",
        scope="usa",
        color="verdict",
        color_discrete_map=MARKET_COLORS,
        category_orders={"verdict": list(MARKET_COLORS)},
        custom_data=["state", "seller", "seller_pct", "buyer", "buyer_pct",
                     "neutral", "neutral_pct", "total"],
    )
    fig.update_traces(
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            "Seller: %{customdata[1]} (%{customdata[2]}%)<br>"
            "Buyer: %{customdata[3]} (%{customdata[4]}%)<br>"
            "Neutral: %{customdata[5]} (%{customdata[6]}%)<br>"
            "%{customdata[7]} articles<extra></extra>"
        )
    )
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=300, showlegend=False)
    return fig


def breakdown_chart(rows: pd.DataFrame, model: str):
    counts = rows[model].value_counts().reindex(list(MARKET_COLORS)).fillna(0).astype(int)
    total = int(counts.sum()) or 1
    bdf = pd.DataFrame(
        {
            "verdict": list(counts.index),
            "articles": counts.values,
            "label": [f"{c} ({round(c / total * 100)}%)" for c in counts.values],
        }
    )
    fig = px.bar(
        bdf, x="articles", y="verdict", orientation="h", text="label",
        color="verdict", color_discrete_map=MARKET_COLORS,
    )
    fig.update_layout(
        showlegend=False, xaxis_title="articles", yaxis_title="",
        height=300, margin=dict(l=0, r=0, t=10, b=0),
    )
    return fig


st.title("US Housing-Market Sentiment - Model Comparison")
st.markdown(
    "Each state will show the majority sentiment article verdict. "
    "Hover over the states to see the split"
)

detailed = get_detailed()
models = list(pipeline.MODELS)

for col, model in zip(st.columns(len(models)), models):
    with col:
        st.subheader(model.upper())
        st.plotly_chart(market_map(state_summary(detailed, model)), width="stretch")

st.divider()
st.subheader("Articles by State")

picker_left, picker_right = st.columns(2)
state = picker_left.selectbox("Select a US state", sorted(detailed["state"].unique()))
model = picker_right.selectbox("Model", models)

rows = detailed[detailed["state"] == state]
table_col, chart_col = st.columns([2, 1])
with table_col:
    st.caption(f"{len(rows)} articles in {state}")
    st.dataframe(
        rows[["link", "title", "source", model]].rename(columns={model: "verdict"}),
        column_config={"link": st.column_config.LinkColumn("link")},
        hide_index=True,
        width="stretch",
    )
with chart_col:
    st.caption(f"{model} — seller / buyer / neutral")
    st.plotly_chart(breakdown_chart(rows, model), width="stretch")
