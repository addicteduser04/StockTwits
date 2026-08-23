# Financial Social-Media Anomaly Detection

An NLP pipeline combining BERTweet representations and unsupervised learning to detect unusual StockTwits activity around high-attention equity events.

The current case study examines GameStop (GME) discussion during January–February 2021. It is an investigation of anomalous language and activity—not a predictive trading system.

## Pipeline

```mermaid
flowchart LR
    A[StockTwits messages<br/>Kaggle or API] --> B[Text cleaning and<br/>metadata features]
    B --> C[BERTweet-base<br/>768D embeddings]
    C --> D[Combined 772D<br/>representation]
    B --> D
    D --> E[PCA<br/>50 components]
    E --> F[Isolation Forest]
    F --> G[Post-level anomaly scores<br/>and daily event analysis]
    H[Yahoo Finance<br/>GME prices] --> G
```

## What the project demonstrates

- Collection from a StockTwits Kaggle dataset with a public API fallback, plus GME market data from Yahoo Finance.
- Financial-text normalization including HTML decoding, emoji conversion, and removal of URLs, cashtags, and mentions.
- Contextual 768-dimensional embeddings from `vinai/bertweet-base` using the first-token hidden state.
- Four metadata signals: sentiment label, extreme-term flag, post length, and posting hour.
- A 772-dimensional combined representation reduced to 50 principal components before Isolation Forest scoring.
- Daily anomaly aggregation, price/activity visualization, and heuristic evaluation around four GameStop dates.

## Technical design

`src/main.py` orchestrates a six-stage workflow:

1. Retrieve up to 100 GME posts from Kaggle, falling back to the StockTwits API.
2. Download GME prices for the case-study window.
3. Clean posts and derive lexical, sentiment, length, and time features.
4. Generate BERTweet embeddings in batches (CUDA when available, otherwise CPU).
5. Apply PCA and Isolation Forest (`200` estimators, fixed seed, `0.1` contamination in the entry point).
6. Compare daily detections with selected event dates and generate diagnostics.

The notebook mirrors the pipeline for exploration and uses `0.05` contamination, making sensitivity to this assumption visible.

## Repository map

```text
src/data_collection.py      Kaggle/API ingestion and Yahoo Finance prices
src/preprocessing.py        text normalization and metadata engineering
src/embeddings.py           BERTweet inference and embedding persistence
src/detection.py            feature assembly, PCA, Isolation Forest, plots
src/evaluation.py           daily heuristic metrics and diagnostics
src/main.py                 end-to-end GME case study
notebooks/                  interactive research workflow
data/                       local generated artifacts (ignored by Git)
```

## Run locally

```bash
git clone https://github.com/addicteduser04/StockTwits.git
cd StockTwits
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/main.py
```

The first run downloads the transformer and source data. Kaggle access requires locally configured credentials; CUDA is optional but materially speeds up embeddings.

## Technology

Python · PyTorch · Hugging Face Transformers · BERTweet · scikit-learn · pandas · NumPy · Yahoo Finance · Kaggle · Matplotlib · seaborn

## Limitations

- Evaluation uses four hand-selected GameStop dates as a heuristic proxy, not a rigorously labelled anomaly dataset.
- Isolation Forest contamination controls the expected anomaly share, and the entry point and notebook use different values.
- The executable case study is fixed to GME and a small 100-post run; generalization is not established.
- Sentiment metadata depends on source coverage; missing values are mapped to neutral.
- Statistical outliers do not establish causality or forecast returns.

## Author

**Sifeddine El Kadiri** — Finance & Computer Science Engineering Student at ENSIAS
