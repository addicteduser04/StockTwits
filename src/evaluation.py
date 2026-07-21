import pandas as pd
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, classification_report, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
import os

def evaluate_anomalies(posts_df: pd.DataFrame):
    """
    Évalue les anomalies détectées par rapport aux dates clés de l'épisode GameStop.
    """
    anomaly_dates = ["2021-01-22", "2021-01-26", "2021-01-27", "2021-01-28"]
    anomaly_dates = [pd.to_datetime(d).date() for d in anomaly_dates]
    
    # Agrégation par jour : si au moins une anomalie est détectée ce jour-là, on marque 1
    # On peut aussi utiliser un seuil de nombre d'anomalies
    daily_results = posts_df.groupby(posts_df['created_at'].dt.date)['is_anomaly'].max().reset_index()
    daily_results.columns = ['Date', 'Detected']
    
    # Ground Truth
    daily_results['GroundTruth'] = daily_results['Date'].apply(lambda x: 1 if x in anomaly_dates else 0)
    
    y_true = daily_results['GroundTruth']
    y_pred = daily_results['Detected']
    
    # Métriques
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    print("\n--- RAPPORT D'ÉVALUATION (Niveau Quotidien) ---")
    print(f"Précision : {precision:.2f}")
    print(f"Rappel    : {recall:.2f}")
    print(f"F1-Score  : {f1:.2f}")
    print("\nClassification Report :")
    print(classification_report(y_true, y_pred, zero_division=0))
    
    # Matrice de confusion
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Matrice de Confusion (Détection Quotidienne)')
    plt.ylabel('Vrai')
    plt.xlabel('Prédit')
    plt.savefig('data/confusion_matrix.png')
    plt.show()
    
    # Courbe ROC (on utilise le score d'anomalie max par jour pour la courbe)
    daily_scores = posts_df.groupby(posts_df['created_at'].dt.date)['anomaly_score'].max().reset_index()
    y_scores = daily_scores['anomaly_score']
    
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Taux de Faux Positifs')
    plt.ylabel('Taux de Vrais Positifs')
    plt.title('Courbe ROC - Détection d\'Anomalies')
    plt.legend(loc="lower right")
    plt.savefig('data/roc_curve.png')
    plt.show()
    
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': roc_auc
    }
