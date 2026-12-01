# agnews-tokenizer
# AG News Domain Tokenizer (`p1_tokenizer`)

Streamlit app comparing a custom 8,000-vocab Byte-Level BPE tokenizer trained on `ag_news` against `bert-base-uncased`, `gpt2`, and `xlnet-base-cased`.

## Hugging Face Hub Link
- **Tokenizer Model:** https://huggingface.co/Ahm-d18/tokenizer-agnews

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
