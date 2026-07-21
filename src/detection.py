import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt
import seaborn as sns
import os

def prepare_features(embeddings: np.ndarray, df: pd.DataFrame) -> np.ndarray:
    """
    Combine les embeddings avec les features lexicales et temporelles.
    Dimension finale : 768 + 4 = 772.
    """
    # Features additionnelles
    meta_features = df[['sentiment_label', 'has_extreme_terms', 'post_length', 'hour_of_day']].values
    
    # Normalisation simple des features numériques (length et hour)
    # On peut utiliser StandardScaler mais ici on reste simple
    meta_features[:, 2] = meta_features[:, 2] / meta_features[:, 2].max() if meta_features[:, 2].max() > 0 else 0
    meta_features[:, 3] = meta_features[:, 3] / 23.0
    
    # Concatenation
    features = np.hstack([embeddings, meta_features])
    return features

def detect_anomalies(features: np.ndarray, contamination: float = 0.05) -> tuple:
    """
    Applique PCA puis Isolation Forest pour détecter les anomalies.
    """
    # 1. Réduction de dimension via PCA
    print(f"Réduction de dimension (PCA) de {features.shape[1]} à 50...")
    pca = PCA(n_components=50, random_state=42)
    features_reduced = pca.fit_transform(features)
    
    # 2. Isolation Forest
    print("Entraînement de l'Isolation Forest...")
    clf = IsolationForest(
        contamination=contamination,
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )
    
    # -1 pour anomalie, 1 pour normal
    preds = clf.fit_predict(features_reduced)
    scores = clf.decision_function(features_reduced)
    
    # On convertit en 0 (normal) et 1 (anomalie)
    is_anomaly = [1 if p == -1 else 0 for p in preds]
    # Score d'anomalie inversé pour que plus haut = plus anormal
    anomaly_score = -scores 
    
    return is_anomaly, anomaly_score

def plot_anomalies_timeline(posts_df: pd.DataFrame, prices_df: pd.DataFrame, ticker: str):
    """
    Superpose le cours de clôture et le nombre d'anomalies par jour.
    """
    # Agrégation des anomalies par jour
    if not pd.api.types.is_datetime64_any_dtype(posts_df['created_at']):
        posts_df['created_at'] = pd.to_datetime(posts_df['created_at'])
    
    daily_anomalies = posts_df.groupby(posts_df['created_at'].dt.date)['is_anomaly'].sum().reset_index()
    daily_anomalies.columns = ['Date', 'AnomalyCount']
    daily_anomalies['Date'] = pd.to_datetime(daily_anomalies['Date'])
    
    # Fusion avec les prix
    if not pd.api.types.is_datetime64_any_dtype(prices_df['Date']):
        prices_df['Date'] = pd.to_datetime(prices_df['Date'])
        
    combined = pd.merge(prices_df, daily_anomalies, on='Date', how='left')
    combined['AnomalyCount'] = combined['AnomalyCount'].fillna(0)
    
    fig, ax1 = plt.subplots(figsize=(14, 7))
    
    # Axe 1: Cours de clôture
    sns.lineplot(data=combined, x='Date', y='Close', ax=ax1, color='blue', label='Cours de Clôture')
    ax1.set_ylabel('Prix de Clôture ($)', color='blue')
    ax1.tick_params(axis='y', labelcolor='blue')
    
    # Axe 2: Anomalies
    ax2 = ax1.twinx()
    ax2.bar(combined['Date'], combined['AnomalyCount'], color='red', alpha=0.3, label='Nombre d\'Anomalies')
    ax2.set_ylabel('Nombre d\'Anomalies Détectées', color='red')
    ax2.tick_params(axis='y', labelcolor='red')
    
    plt.title(f'Détection d\'Anomalies vs Cours Boursier ({ticker})')
    fig.tight_layout()
    
    os.makedirs('data', exist_ok=True)
    plt.savefig(f'data/{ticker}_anomalies_timeline.png')
    plt.show()
