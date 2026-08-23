# StockTwits Anomaly Detection

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A technical NLP + anomaly-detection pipeline for analyzing financial social media discussions. This project combines transformer embeddings with unsupervised learning to detect unusual activity patterns in StockTwits data around financial tickers.

**Current Focus:** GameStop (GME) case study, but the pipeline is designed to work with any ticker symbol.

## Table of Contents
- [Purpose](#purpose)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Technical Details](#technical-details)
- [Generated Outputs](#generated-outputs)
- [Limitations & Future Work](#limitations--future-work)
- [License](#license)

## Purpose

The pipeline performs the following tasks:

1. Collects financial social posts from StockTwits and/or a Kaggle dataset.
2. Cleans and normalizes the raw text.
3. Generates contextual sentence embeddings with BERTweet.
4. Builds a combined feature matrix from:
   - transformer embeddings,
   - sentiment labels,
   - lexical flags,
   - text length,
   - posting hour.
5. Applies PCA + Isolation Forest to detect anomalous posts or daily activity patterns.
6. Visualizes anomalies against price movements and evaluates the results.

## Project Goals

- Detect unusual discussion spikes around a ticker.
- Combine NLP-based representations with lightweight metadata.
- Produce interpretable outputs such as plots and anomaly scores.
- Benchmark detection quality using a heuristic evaluation setup tied to major GameStop-related dates.

## Architecture

The repository is organized as a modular pipeline:

- Data collection: downloads posts and price data.
- Preprocessing: cleans text and builds metadata features.
- Embeddings: uses a pretrained transformer model.
- Detection: reduces dimensionality and applies an unsupervised anomaly detector.
- Evaluation: computes precision, recall, F1, and ROC-related metrics.

## Project Structure

```
.
├── README.md                     # This file
├── requirements.txt              # Python dependencies
├── .gitignore                    # Git ignore patterns
├── src/                          # Core pipeline modules
│   ├── main.py                   # Entry point: end-to-end pipeline
│   ├── data_collection.py        # Data ingestion (Kaggle, StockTwits API, Yahoo Finance)
│   ├── preprocessing.py          # Text cleaning & feature extraction
│   ├── embeddings.py             # BERTweet embedding generation
│   ├── detection.py              # PCA + Isolation Forest + visualization
│   └── evaluation.py             # Evaluation metrics & diagnostics
├── notebooks/                    # Jupyter notebooks for experimentation
│   └── anomaly_detection.ipynb   # Interactive exploration
└── data/                         # Generated artifacts (git-ignored)
    ├── GME_posts_kaggle.csv      # Collected social posts
    ├── GME_prices.csv            # Market price data
    ├── GME_embeddings.npy        # Pre-computed embeddings
    └── *.png                     # Generated plots & diagnostics
```

## Quick Start

### Prerequisites
- Python 3.10 or higher
- pip or conda package manager
- Internet connection (for downloading models and data)
- Optional: GPU with CUDA support (recommended for faster embeddings)

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/addicteduser04/stocktwits-anomaly-detection.git
   cd stocktwits-anomaly-detection
   ```

2. **Create a virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

### Running the Pipeline

```bash
python src/main.py
```

The pipeline will:
1. Fetch StockTwits posts from Kaggle (or API fallback)
2. Download price data from Yahoo Finance
3. Preprocess and generate BERTweet embeddings
4. Detect anomalies using PCA + Isolation Forest
5. Generate evaluation metrics and visualizations

Outputs are saved to the `data/` directory.

## Dependencies

Core dependencies listed in [requirements.txt](requirements.txt):

| Package | Purpose |
|---------|----------|
| pandas, numpy | Data manipulation |
| torch, transformers | BERTweet embeddings |
| scikit-learn | PCA, Isolation Forest |
| yfinance | Price data |
| requests, kagglehub | Data sources |
| matplotlib, seaborn | Visualization |
| emoji, tqdm | Text processing, progress |

**Runtime Notes:**
- Internet required for model downloads and API calls
- GPU (CUDA) accelerates embedding generation; CPU fallback available
- Initial model download (~400MB) happens on first run





## Technical Details

### Data Collection

The module [src/data_collection.py](src/data_collection.py) provides three main functions:

- `fetch_kaggle_stocktwits(...)`
  - Downloads a Kaggle dataset.
  - Searches CSV files for posts matching the requested ticker.
  - Normalizes common schema variations such as `body`, `message`, `content`, and `sentiment`.
  - Saves the output to `data/{ticker}_posts_kaggle.csv`.

- `fetch_stocktwits(...)`
  - Calls the public StockTwits stream API.
  - Paginate through messages until the requested post count is reached.
  - Saves the raw API payload to `data/{ticker}_posts_raw.csv`.

- `fetch_prices(...)`
  - Downloads OHLCV data with `yfinance`.
  - Computes returns and rolling volatility.
  - Saves the data to `data/{ticker}_prices.csv`.

### Preprocessing

The preprocessing pipeline in [src/preprocessing.py](src/preprocessing.py) performs:

- HTML entity decoding.
- Emoji normalization through `emoji.demojize`.
- URL, cashtag, and mention removal.
- Lowercasing.
- Non-alphanumeric token cleanup.
- Feature engineering for:
  - `has_extreme_terms`
  - `post_length`
  - `hour_of_day`
  - `sentiment_label`

### Embeddings

The embedding engine in [src/embeddings.py](src/embeddings.py) uses:

- `AutoTokenizer.from_pretrained("vinai/bertweet-base")`
- `AutoModel.from_pretrained("vinai/bertweet-base")`
- CLS embedding extraction from the last hidden state.

The output is a NumPy array of shape:

```text
(number_of_posts, 768)
```

### Anomaly Detection

The anomaly detection step in [src/detection.py](src/detection.py) uses:

- a feature matrix combining transformer embeddings and metadata features,
- PCA for dimensionality reduction to 50 components,
- Isolation Forest with:
  - `contamination=0.1` by default,
  - `n_estimators=200`,
  - `random_state=42`.

The final feature matrix is effectively:

```text
768 embeddings + 4 metadata features = 772 dimensions
```

### Evaluation

The evaluation module [src/evaluation.py](src/evaluation.py) computes:

- precision,
- recall,
- F1-score,
- confusion matrix,
- ROC curve and AUC.

The current evaluation is based on a small set of historical dates associated with major GameStop-related activity, which serves as a heuristic proxy for ground truth rather than a strict supervised benchmark.

## Generated Outputs

Pipeline outputs are saved to `data/`:

| File | Description |
|------|-------------|
| `GME_posts_kaggle.csv` | Preprocessed social media posts |
| `GME_prices.csv` | Historical price data |
| `GME_embeddings.npy` | BERTweet embeddings |
| `GME_anomalies_timeline.png` | Anomalies vs. price movements |
| `confusion_matrix.png` | Model performance confusion matrix |
| `roc_curve.png` | ROC curve and AUC metric |

*Note: `data/` is git-ignored by default to avoid committing large generated files.*

## Limitations & Future Work

### Current Limitations

- Pipeline is hardcoded for GME; ticker is not yet parameterized
- Kaggle credentials required (set up via `~/.kaggle/kaggle.json`)
- StockTwits API subject to rate limiting
- Evaluation uses heuristic dates instead of a labeled benchmark

### Recommended Next Steps

- [ ] CLI arguments for ticker, date range, model parameters
- [ ] Embedding & dataset caching to speed up re-runs
- [ ] Labeled benchmark dataset for evaluation
- [ ] Structured logging (replace print statements)
- [ ] Configuration file support (YAML/JSON)
- [ ] Comparison of anomaly detection algorithms (LOF, One-Class SVM, etc.)
- [ ] Docker containerization for reproducibility

## Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -m 'Add feature'`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a Pull Request

## License

MIT License – see [LICENSE](LICENSE) file for details.

## Citation

If you use this project in research, please cite:

```bibtex
@software{stocktwits_anomaly_2024,
  title={StockTwits Anomaly Detection Pipeline},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/stocktwits-anomaly-detection}
}
```

## Acknowledgments

- **BERTweet:** [vinai/bertweet-base](https://huggingface.co/vinai/bertweet-base)
- **Data sources:** [Kaggle StockTwits dataset](https://www.kaggle.com/datasets/frankcaoyun/stocktwits-2020-2022-raw), [StockTwits API](https://api.stocktwits.com), [Yahoo Finance](https://finance.yahoo.com)
- **Libraries:** pandas, scikit-learn, PyTorch, transformers
