import torch
import numpy as np
import pandas as pd
from transformers import AutoModel, AutoTokenizer
from tqdm import tqdm
from typing import List
import os

def get_embeddings(texts: List[str], model_name: str = "vinai/bertweet-base", batch_size: int = 32) -> np.ndarray:
    """
    Génère les embeddings CLS pour une liste de textes en utilisant BERTweet.
    """
    print(f"Chargement du modèle {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, normalization=True)
    model = AutoModel.from_pretrained(model_name)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    
    all_embeddings = []
    
    print(f"Génération des embeddings pour {len(texts)} textes...")
    for i in tqdm(range(0, len(texts), batch_size)):
        batch_texts = texts[i:i + batch_size]
        
        # Tokenization
        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        ).to(device)
        
        # Inférence
        with torch.no_grad():
            outputs = model(**inputs)
            # On récupère le CLS token (premier token)
            # BERTweet a un token <s> au début, équivalent au CLS
            cls_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
            all_embeddings.append(cls_embeddings)
            
    embeddings = np.vstack(all_embeddings)
    return embeddings

def save_embeddings(embeddings: np.ndarray, filename: str):
    """Sauvegarde les embeddings dans un fichier .npy"""
    os.makedirs('data', exist_ok=True)
    np.save(f'data/{filename}', embeddings)
    print(f"Embeddings sauvegardés dans data/{filename}")

def load_embeddings(filename: str) -> np.ndarray:
    """Charge les embeddings depuis un fichier .npy"""
    return np.load(f'data/{filename}')
