# StockTwits Anomaly Detection

This project implements a technical NLP + anomaly-detection pipeline for analyzing StockTwits discussions and identifying unusual social-media activity around a financial ticker. The current workflow is centered on GameStop (GME), but the code is structured so the ticker and date range can be changed easily.

## 1. Purpose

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

## 2. Project Goals

- Detect unusual discussion spikes around a ticker.
- Combine NLP-based representations with lightweight metadata.
- Produce interpretable outputs such as plots and anomaly scores.
- Benchmark detection quality using a heuristic evaluation setup tied to major GameStop-related dates.

## 3. Architecture

The repository is organized as a modular pipeline:

- Data collection: downloads posts and price data.
- Preprocessing: cleans text and builds metadata features.
- Embeddings: uses a pretrained transformer model.
- Detection: reduces dimensionality and applies an unsupervised anomaly detector.
- Evaluation: computes precision, recall, F1, and ROC-related metrics.

## 4. Repository Structure

```text
StockTwits/
├── data/                         # Generated datasets and plots
├── myenv/                        # Local Python virtual environment
├── notebooks/                    # Jupyter notebook experiments
│   └── anomaly_detection.ipynb
├── requirements.txt              # Python dependencies
└── src/
    ├── data_collection.py        # Data ingestion for posts and prices
    ├── preprocessing.py          # Text cleaning and feature extraction
    ├── embeddings.py             # BERTweet embedding generation
    ├── detection.py              # PCA + Isolation Forest + plotting
    ├── evaluation.py             # Evaluation metrics and visual diagnostics
    └── main.py                   # End-to-end pipeline entry point
```

## 5. Dependencies

The core dependencies are listed in [requirements.txt](requirements.txt):

```text
pandas
numpy
yfinance
requests
transformers
torch
scikit-learn
matplotlib
seaborn
tqdm
notebook
emoji
scipy
kagglehub
```

### Notes on runtime requirements

- A working internet connection is required for:
  - downloading the Kaggle dataset,
  - loading the BERTweet model from Hugging Face,
  - fetching StockTwits posts and Yahoo Finance prices.
- GPU support is optional. The code automatically uses CUDA when available; otherwise it falls back to CPU.

## 6. Environment Setup

### Option A: Use the existing virtual environment

```bash
cd /home/sifeddine/Documents/ENSIAS/S4/P2/NLP/StockTwits
source myenv/bin/activate
```

### Option B: Create a new environment

```bash
cd /home/sifeddine/Documents/ENSIAS/S4/P2/NLP/StockTwits
python3 -m venv myenv
source myenv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 7. Running the Pipeline

The main entry point is:

```bash
python src/main.py
```

If you use the virtual environment located in the repository, run:

```bash
./myenv/bin/python src/main.py
```

### What happens when you run it

The script will:

1. Set the ticker to GME.
2. Collect posts using Kaggle first, then fall back to the StockTwits API if needed.
3. Download price data from Yahoo Finance for a fixed date range.
4. Clean text and extract metadata features.
5. Generate BERTweet embeddings.
6. Apply PCA + Isolation Forest.
7. Save plots and evaluation outputs in the data folder.

## 8. Technical Details

### 8.1 Data Collection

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

### 8.2 Preprocessing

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

### 8.3 Embeddings

The embedding engine in [src/embeddings.py](src/embeddings.py) uses:

- `AutoTokenizer.from_pretrained("vinai/bertweet-base")`
- `AutoModel.from_pretrained("vinai/bertweet-base")`
- CLS embedding extraction from the last hidden state.

The output is a NumPy array of shape:

```text
(number_of_posts, 768)
```

### 8.4 Anomaly Detection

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

### 8.5 Evaluation

The evaluation module [src/evaluation.py](src/evaluation.py) computes:

- precision,
- recall,
- F1-score,
- confusion matrix,
- ROC curve and AUC.

The current evaluation is based on a small set of historical dates associated with major GameStop-related activity, which serves as a heuristic proxy for ground truth rather than a strict supervised benchmark.

## 9. Generated Outputs

Running the pipeline produces the following artifacts in the data folder:

- `GME_posts_kaggle.csv` or `GME_posts_raw.csv`
- `GME_prices.csv`
- `GME_embeddings.npy`
- `GME_anomalies_timeline.png`
- `confusion_matrix.png`
- `roc_curve.png`

## 10. Current Limitations

- The main script is hardcoded for `GME` and a short test date range.
- The Kaggle retrieval path depends on dataset availability and may require Kaggle credentials or proper environment configuration.
- The StockTwits API can be rate-limited.
- The anomaly evaluation is heuristic and should be treated as a prototype rather than a production-grade benchmark.

## 11. Recommended Next Steps

- Parameterize ticker, date range, and contamination values via CLI arguments.
- Add support for caching embeddings and intermediate datasets.
- Replace the heuristic evaluation with a labeled benchmark dataset.
- Add logging and configurable output directories.
- Benchmark multiple unsupervised models such as Local Outlier Factor or One-Class SVM.
