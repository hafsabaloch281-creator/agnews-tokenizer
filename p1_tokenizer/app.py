import altair as alt
import pandas as pd
import streamlit as st
from transformers import AutoTokenizer

st.set_page_config(page_title="AG News Tokenizer Comparator", layout="wide")
st.title("News Headline Tokenizer Comparison")
st.markdown(
    "Compare your custom **8k AG News Byte-Level BPE** tokenizer (`Ahm-d18/tokenizer-agnews`) "
    "against **BERT (WordPiece)**, **GPT-2 (Base BPE)**, and **XLNet (SentencePiece)**."
)

CUSTOM_REPO_ID = "Ahm-d18/tokenizer-agnews"


@st.cache_resource
def load_all_tokenizers():
    return {
        "Custom GPT-2 (8k)": AutoTokenizer.from_pretrained(CUSTOM_REPO_ID),
        "BERT (WordPiece)": AutoTokenizer.from_pretrained("bert-base-uncased"),
        "GPT-2 (Base BPE)": AutoTokenizer.from_pretrained("gpt2"),
        "XLNet (SentencePiece)": AutoTokenizer.from_pretrained("xlnet-base-cased"),
    }


with st.spinner("Loading tokenizers..."):
    tokenizers = load_all_tokenizers()

default_text = (
    "Wall St. Bears Claw Back Into the Black (Reuters) "
    "Reuters - Short-sellers, Wall Street's dwindling band of ultra-cynics, "
    "are seeing green again."
)

sentence = st.text_area("Enter a news headline or sentence:", value=default_text, height=100)

if sentence.strip():
    word_count = max(len(sentence.split()), 1)
    metrics_data = [
        {
            "Tokenizer": "Word-Level Split (Baseline)",
            "Token Count": word_count,
            "Fertility": 1.000,
        }
    ]

    st.subheader("Tokenization Output")
    cols = st.columns(2)

    for idx, (name, tok) in enumerate(tokenizers.items()):
        token_ids = tok.encode(sentence, add_special_tokens=False)
        tokens = tok.convert_ids_to_tokens(token_ids)
        token_count = len(token_ids)
        fertility = round(token_count / word_count, 3)

        metrics_data.append({
            "Tokenizer": name,
            "Token Count": token_count,
            "Fertility": fertility,
        })

        with cols[idx % 2]:
            with st.container(border=True):
                st.markdown(f"### {name}")
                c1, c2 = st.columns(2)
                c1.metric("Token Count", token_count)
                c2.metric("Fertility (Tokens / Word)", f"{fertility:.3f}")
                st.write("**Tokens:**")
                st.code(str(tokens), language="python")
                st.write("**Token IDs:**")
                st.code(str(token_ids), language="python")

    st.divider()
    st.subheader("Token Count & Fertility Comparison")
    df_metrics = pd.DataFrame(metrics_data)

    chart_col, table_col = st.columns([2, 1])
    with chart_col:
        chart = (
            alt.Chart(df_metrics)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Tokenizer:N", sort=None, axis=alt.Axis(labelAngle=-15)),
                y=alt.Y("Token Count:Q", title="Token Count"),
                color=alt.Color("Tokenizer:N", legend=None, scale=alt.Scale(scheme="tableau10")),
                tooltip=["Tokenizer", "Token Count", "Fertility"],
            )
            .properties(height=350)
        )
        labels = chart.mark_text(dy=-8, fontWeight="bold").encode(text="Token Count:Q")
        st.altair_chart(chart + labels, use_container_width=True)

    with table_col:
        st.markdown("**Summary Table**")
        st.dataframe(df_metrics, use_container_width=True, hide_index=True)
