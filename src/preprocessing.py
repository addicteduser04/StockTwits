import pandas as pd
import re
import emoji
import html
from typing import List

def clean_text(text: str) -> str:
    """
    Nettoie le texte du post : suppression cashtags, URLs, mentions, conversion emojis.
    """
    if not isinstance(text, str):
        return ""
    
    # Décodage des entités HTML (ex: &amp; -> &)
    text = html.unescape(text)
    
    # Conversion des emojis en texte (ex: 🚀 -> :rocket:)
    text = emoji.demojize(text)
    
    # Nettoyage des colons autour des emojis démojizés (:rocket: -> rocket)
    text = re.sub(r':(\w+):', r' \1 ', text)
    
    # Suppression des URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Suppression des cashtags ($TSLA)
    text = re.sub(r'\$\w+', '', text)
    
    # Suppression des mentions (@user)
    text = re.sub(r'@\w+', '', text)
    
    # Passage en minuscules
    text = text.lower()
    
    # Suppression des caractères non-alphanumériques (garder les espaces)
    text = re.sub(r'[^a-z0-9\s]', '', text)
    
    # Suppression des espaces multiples
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extrait les features lexicales et temporelles des posts.
    """
    extreme_terms = ["moon", "rocket", "crash", "dump", "pump", "hodl", "short squeeze", "apes"]
    
    # 1. Nettoyage du texte
    df['cleaned_text'] = df['text'].apply(clean_text)
    
    # 2. has_extreme_terms (0/1)
    df['has_extreme_terms'] = df['cleaned_text'].apply(
        lambda x: 1 if any(term in x for term in extreme_terms) else 0
    )
    
    # 3. post_length (nombre de tokens)
    df['post_length'] = df['cleaned_text'].apply(lambda x: len(x.split()))
    
    # 4. hour_of_day (0-23)
    if not pd.api.types.is_datetime64_any_dtype(df['created_at']):
        df['created_at'] = pd.to_datetime(df['created_at'])
    df['hour_of_day'] = df['created_at'].dt.hour
    
    # 5. sentiment_label (déjà géré dans data_collection, mais on s'assure qu'il est là)
    # On remplit les NaN par 0.5 (neutre) ou on les gère plus tard. 
    # Le user a dit (0/1), on va mettre 0.5 pour les inconnus.
    if 'sentiment_label' not in df.columns:
        df['sentiment_label'] = 0.5
    else:
        df['sentiment_label'] = df['sentiment_label'].fillna(0.5)
        
    return df

def preprocess_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pipeline complet de prétraitement.
    """
    print("Début du prétraitement des données...")
    df = extract_features(df)
    print("Prétraitement terminé.")
    return df
