# Financial NLP and Sentiment Research

A reproducible educational representation of financial-news sentiment workflows. The original BERT research code was not recovered; the runnable example here is **TF-IDF + logistic regression**, not a BERT experiment. A separate optional inference adapter supports a locally available three-class transformer model with a verified label map.

## What to inspect

- [`src/sentiment.py`](src/sentiment.py): chronological classification, local-only transformer adapter and availability-aware aggregation.
- [`examples/synthetic_headlines.csv`](examples/synthetic_headlines.csv): entirely fictional text; no copied news articles.
- [`results/classification_report.csv`](results/classification_report.csv): toy classification metrics on a tiny held-out set.
- [`results/daily_sentiment.csv`](results/daily_sentiment.csv): publication-lag-aware aggregation.

![Sentiment](results/sentiment.png)

To use the optional BERT-family adapter after installing `requirements-extended.txt`, call `transformer_sentiment(texts, model_path, label_map)` with a licensed local sequence-classification checkpoint and a verified integer-to-label mapping. No weights are bundled and no network download is triggered. This optional path was not tested. The tiny synthetic baseline is not evidence of NLP accuracy in real financial news or of a predictive trading factor. See [methods](docs/methods.md).

## Quick start

From this project directory with Python 3.11/3.12:

```bash
python -m pip install -r requirements.txt
python -m examples.demo
python -m pytest -q tests
```

See the committed `results/` for synthetic example outputs. Public demos were prepared with AI assistance; review the [portfolio provenance](../NOTICE.md) before reuse.
