import requests
import pandas as pd
import yfinance as yf
import time
import os
import kagglehub
import glob
from typing import Optional

def fetch_kaggle_stocktwits(ticker: str, max_posts: int = 2000) -> pd.DataFrame:
    """
    Télécharge le dataset StockTwits depuis Kaggle et extrait les posts pour un ticker spécifique.
    
    Args:
        ticker: Le symbole boursier (ex: 'GME').
        max_posts: Nombre maximum de posts à conserver.
        
    Returns:
        DataFrame contenant les posts.
    """
    print(f"Téléchargement du dataset Kaggle (frankcaoyun/stocktwits-2020-2022-raw)...")
    path = kagglehub.dataset_download("frankcaoyun/stocktwits-2020-2022-raw")
    print(f"Dataset téléchargé dans : {path}")
    
    # Chercher les fichiers CSV dans le chemin téléchargé
    csv_files = glob.glob(os.path.join(path, "**/*.csv"), recursive=True)
    
    if not csv_files:
        print("Aucun fichier CSV trouvé dans le dataset Kaggle.")
        return pd.DataFrame()
    
    all_posts = []
    print(f"Recherche des posts pour {ticker} dans les fichiers CSV...")
    
    # On parcourt les fichiers (il peut y en avoir plusieurs par année/mois)
    for file in csv_files:
        try:
            # On lit par morceaux si le fichier est gros, ou on filtre directement
            # Note: On suppose que le ticker est dans une colonne 'symbol' ou 'ticker'
            # Dans ce dataset spécifique, les fichiers sont souvent nommés ou structurés par ticker
            temp_df = pd.read_csv(file, lineterminator='\n')
            
            # Normalisation des colonnes pour matcher notre structure
            if 'symbol' in temp_df.columns:
                filtered = temp_df[temp_df['symbol'] == ticker]
            elif 'ticker' in temp_df.columns:
                filtered = temp_df[temp_df['ticker'] == ticker]
            else:
                # Si pas de colonne ticker, on prend tout (peut-être un fichier spécifique au ticker)
                filtered = temp_df
                
            all_posts.append(filtered)
            
            if sum(len(x) for x in all_posts) >= max_posts:
                break
        except Exception as e:
            print(f"Erreur lors de la lecture de {file}: {e}")
            continue
            
    if not all_posts:
        print(f"Aucun post trouvé pour {ticker} dans le dataset Kaggle.")
        return pd.DataFrame()
        
    df = pd.concat(all_posts).head(max_posts)
    
    # Mapping des colonnes pour la compatibilité avec notre pipeline
    # On gère les variations communes dans les datasets Kaggle
    rename_map = {
        'body': 'text',
        'message': 'text',
        'content': 'text',
        'created_at': 'created_at',
        'timestamp': 'created_at',
        'datetime': 'created_at',
        'sentiment': 'sentiment'
    }
    
    # On ne renomme que si la colonne source existe
    current_columns = df.columns.tolist()
    rename_dict = {k: v for k, v in rename_map.items() if k in current_columns and v not in current_columns}
    df = df.rename(columns=rename_dict)
    
    if 'created_at' in df.columns:
        df['created_at'] = pd.to_datetime(df['created_at'], errors='coerce')
        df = df.dropna(subset=['created_at'])
        
    if 'sentiment' in df.columns:
        # Gestion des strings et des numériques potentiels
        sentiment_map = {
            'Bullish': 1, 'Bearish': 0, 
            'bullish': 1, 'bearish': 0,
            '1': 1, '0': 0,
            1: 1, 0: 0
        }
        df['sentiment_label'] = df['sentiment'].map(sentiment_map)
    
    # Suppression des doublons (fréquents dans les exports bruts)
    if 'text' in df.columns:
        initial_len = len(df)
        df = df.drop_duplicates(subset=['text'])
        print(f"Doublons supprimés : {initial_len - len(df)}")

    # Sauvegarde locale
    os.makedirs('data', exist_ok=True)
    df.to_csv(f'data/{ticker}_posts_kaggle.csv', index=False)
    print(f"Sauvegardé {len(df)} posts Kaggle dans data/{ticker}_posts_kaggle.csv")
    
    return df

def fetch_stocktwits(ticker: str, max_posts: int = 1000) -> pd.DataFrame:
    """
    Récupère les posts StockTwits pour un ticker donné avec pagination.
    
    Args:
        ticker: Le symbole boursier (ex: 'GME').
        max_posts: Nombre maximum de posts à récupérer.
        
    Returns:
        DataFrame contenant les posts.
    """
    base_url = f"https://api.stocktwits.com/api/2/streams/symbol/{ticker}.json"
    posts = []
    last_id = None
    
    print(f"Récupération des posts pour {ticker}...")
    
    while len(posts) < max_posts:
        params = {}
        if last_id:
            params['max'] = last_id
            
        retry_count = 0
        success = False
        while retry_count < 3 and not success:
            try:
                response = requests.get(base_url, params=params, timeout=10)
                if response.status_code == 200:
                    data = response.json()
                    new_posts = data.get('messages', [])
                    if not new_posts:
                        break
                    posts.extend(new_posts)
                    last_id = new_posts[-1]['id']
                    success = True
                    print(f"Récupéré {len(posts)} posts...")
                elif response.status_code == 429:
                    print("Rate limit atteint. Attente de 60 secondes...")
                    time.sleep(60)
                    retry_count += 1
                else:
                    print(f"Erreur API: {response.status_code}. Tentative {retry_count+1}/3...")
                    time.sleep(2)
                    retry_count += 1
            except Exception as e:
                print(f"Erreur lors de la requête: {e}. Tentative {retry_count+1}/3...")
                time.sleep(2)
                retry_count += 1
        
        if not success or not new_posts:
            break
            
        # Petit délai pour éviter de surcharger l'API
        time.sleep(0.5)

    df = pd.DataFrame(posts[:max_posts])
    if not df.empty:
        # Extraction des champs utiles
        df['text'] = df['body']
        df['created_at'] = pd.to_datetime(df['created_at'])
        df['sentiment'] = df['entities'].apply(lambda x: x.get('sentiment', {}).get('basic') if isinstance(x, dict) else None)
        
        # Mapping sentiment: Bullish -> 1, Bearish -> 0, None -> None
        sentiment_map = {'Bullish': 1, 'Bearish': 0}
        df['sentiment_label'] = df['sentiment'].map(sentiment_map)
        
        # Sauvegarde
        os.makedirs('data', exist_ok=True)
        df.to_csv(f'data/{ticker}_posts_raw.csv', index=False)
        print(f"Sauvegardé {len(df)} posts dans data/{ticker}_posts_raw.csv")
        
    return df

def fetch_prices(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    Récupère les données historiques de prix via yfinance.
    
    Args:
        ticker: Symbole boursier.
        start_date: Date de début (YYYY-MM-DD).
        end_date: Date de fin (YYYY-MM-DD).
        
    Returns:
        DataFrame avec Date, Close, Volume, Returns, Volatility.
    """
    print(f"Récupération des prix pour {ticker} de {start_date} à {end_date}...")
    
    df = yf.download(ticker, start=start_date, end=end_date)
    
    if df.empty:
        print("Aucune donnée de prix trouvée.")
        return df
        
    # Gestion des MultiIndex (fréquent avec les nouvelles versions de yfinance)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
        
    # Calcul des features
    df['Returns'] = df['Close'].pct_change()
    df['Volatility'] = df['Returns'].rolling(window=5).std()
    
    # On garde les colonnes nécessaires
    df = df.reset_index()
    df = df[['Date', 'Close', 'Volume', 'Returns', 'Volatility']]
    
    # Sauvegarde
    os.makedirs('data', exist_ok=True)
    df.to_csv(f'data/{ticker}_prices.csv', index=False)
    print(f"Sauvegardé les prix dans data/{ticker}_prices.csv")
    
    return df

if __name__ == "__main__":
    # Test rapide
    # fetch_stocktwits("GME", max_posts=100)
    # fetch_prices("GME", "2021-01-01", "2021-02-01")
    pass
