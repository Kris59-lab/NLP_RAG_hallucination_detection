"""Métriques et analyses par générateur pour les scores LettuceDetect."""
import numpy as np
import pandas as pd
from src.evaluation import METHODES, mesurer, predire


def evaluer_scores(methode, scores, validation, test):
    """Évalue les scores au seuil fixé, sans recalibrer sur la validation ou le test."""
    if methode != "lettuce":
        raise ValueError(f"Méthode non prise en charge : {methode}")
    alertes = predire(methode, scores, validation, test)
    bilan = mesurer(METHODES[methode][0], test.label.to_numpy(dtype=int), alertes)
    return {
        "P1": bilan["precision"], "R1": bilan["rappel"],
        "F11": bilan["f1"], "F1_macro": bilan["f1_macro"],
    }, alertes


def audit_erreurs(test, alertes):
    """Résume les positifs, vrais/faux positifs, rappel et taux de fausses alertes par LLM."""
    if len(test) != len(alertes):
        raise ValueError("Il faut une prédiction par ligne de test.")
    table = test[["model", "label"]].copy()
    table["pred"] = np.asarray(alertes, dtype=int)
    lignes = []
    for modele, groupe in table.groupby("model", dropna=False, sort=True):
        y = groupe.label.to_numpy(dtype=int)
        pred = groupe.pred.to_numpy(dtype=int)
        positifs = int(y.sum())
        negatifs = int((y == 0).sum())
        vp = int(((y == 1) & (pred == 1)).sum())
        fp = int(((y == 0) & (pred == 1)).sum())
        lignes.append({
            "axe": "model",
            "groupe": modele,
            "positifs": positifs,
            "VP": vp,
            "FP": fp,
            "rappel": vp / positifs if positifs else np.nan,
            "faux_positifs": fp / negatifs if negatifs else np.nan,
        })
    return pd.DataFrame(lignes)
