import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__)))

import pandas as pd
import numpy as np
from data_collection import fetch_prices, fetch_kaggle_stocktwits, fetch_stocktwits
from preprocessing import preprocess_pipeline
from embeddings import get_embeddings
from detection import prepare_features, detect_anomalies, plot_anomalies_timeline
from evaluation import evaluate_anomalies

def main():
    ticker = "GME"
    max_posts = 100 # Version réduite pour le test
    
    print(f"--- Démarrage du pipeline pour {ticker} ---")
    
    # 1. Collecte
    print("\n[1/6] Collecte des données...")
    df_posts = fetch_kaggle_stocktwits(ticker, max_posts=max_posts)
    
    if df_posts.empty:
        print("Dataset Kaggle non trouvé ou vide, tentative via API StockTwits...")
        df_posts = fetch_stocktwits(ticker, max_posts=max_posts)
    
    df_prices = fetch_prices(ticker, start_date="2021-01-01", end_date="2021-02-10")
    
    if df_posts.empty:
        print("Erreur: Impossible de récupérer des posts.")
        return

    # 2. Preprocessing
    print("\n[2/6] Prétraitement...")
    df_posts = preprocess_pipeline(df_posts)
    
    # 3. Embeddings
    print("\n[3/6] Génération des embeddings (BERTweet)...")
    texts = df_posts['cleaned_text'].tolist()
    # On utilise batch_size=16 pour le test
    embeddings = get_embeddings(texts, batch_size=16)
    
    # 4. Détection
    print("\n[4/6] Détection d'anomalies...")
    features = prepare_features(embeddings, df_posts)
    is_anomaly, anomaly_score = detect_anomalies(features, contamination=0.1)
    
    df_posts['is_anomaly'] = is_anomaly
    df_posts['anomaly_score'] = anomaly_score
    
    # 5. Visualisation
    print("\n[5/6] Génération des graphiques...")
    plot_anomalies_timeline(df_posts, df_prices, ticker)
    
    # 6. Évaluation
    print("\n[6/6] Évaluation...")
    evaluate_anomalies(df_posts)
    
    print("\n--- Pipeline terminé avec succès ! ---")
    print(f"Graphiques sauvegardés dans le dossier 'data/'.")

if __name__ == "__main__":
    main()
