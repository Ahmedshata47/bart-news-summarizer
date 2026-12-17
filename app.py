import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_ID = "A7md47/bart-base-news-summarizer"

st.set_page_config(page_title="BART News Summarizer", page_icon="📰", layout="centered")
st.title("📰 Abstractive News Summarizer")

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_ID,
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = True
    model.eval()
    return tokenizer, model

tokenizer, model = load_model()

article = st.text_area("Paste a news article:", height=250, placeholder="Enter article text here...")

col1, col2 = st.columns(2)
with col1:
    max_tokens = st.slider("Max summary length", 30, 128, 80)
with col2:
    num_beams = st.slider("Beam width", 1, 4, 2)

if st.button("Summarize", type="primary", use_container_width=True):
    if not article.strip():
        st.warning("Please paste an article first.")
    else:
        with st.spinner("Generating summary..."):
            inputs = tokenizer(article, max_length=512, truncation=True, return_tensors="pt")
            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    min_new_tokens=15,
                    max_new_tokens=max_tokens,
                    num_beams=num_beams,
                    no_repeat_ngram_size=3,
                    early_stopping=True,
                )
            summary = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

        st.subheader("Summary")
        st.success(summary)
