"""Cas contrôlés reproductibles pour vérifier le comportement sur une négation."""
from pathlib import Path

import pandas as pd

from src.donnees import RACINE
from src.partie_c.detection import analyser, charger_detecteur


CAS_CONTROLES = [
    {
        "answer": "The library is closed on Sunday.",
        "sources": ["The library is not open on Sundays."],
        "question": "Is the library open on Sunday?",
        "attendu": 0,
    },
    {
        "answer": "The library is open on Sunday.",
        "sources": ["The library is not open on Sundays."],
        "question": "Is the library open on Sunday?",
        "attendu": 1,
    },
]


def cas_partie_b():
    """Reprend les couples de textes de B, sans réutiliser ses prédictions."""
    table = pd.read_csv(RACINE / "reports" / "partie_b" / "controles.csv")
    classes = {"entailment": 0, "neutral": 1, "contradiction": 1}
    questions = {
        "Roast the beef for 4 1/2 hours at 250 degrees.":
            "What are the cooking instructions for the roast?",
        "The library is closed on Sundays and opens at 9 a.m. on Mondays.":
            "What do the sources say about the library?",
        "In 2021, Maya won the silver medal in the 100-metre race.":
            "What do we know about Maya's race?",
        "Only adults can enter the gallery.": "Who can enter the gallery?",
    }
    return [
        {"answer": cas.hypothese, "sources": [cas.premisse],
         "question": questions[cas.premisse], "attendu": classes[cas.attendu]}
        for cas in table.itertuples(index=False)
    ]


def controler(sortie=None, detecteur=None, cas_controles=None):
    """Par défaut, comparer les dix cas de B. CAS_CONTROLES garde les deux cas initiaux."""
    detecteur = detecteur or charger_detecteur()
    lignes = []
    if cas_controles is None:
        cas_controles = cas_partie_b()
    for cas in cas_controles:
        resultat = analyser(
            detecteur, cas["question"], cas["sources"], cas["answer"]
        )
        pred = int(resultat["alerte"])
        lignes.append({
            "question": cas["question"],
            "answer": cas["answer"],
            "score": resultat["score"],
            "attendu": cas["attendu"],
            "pred": pred,
            "accord": pred == cas["attendu"],
        })

    temoins = pd.DataFrame(lignes)
    if sortie is not None:
        dossier = Path(sortie)
        dossier.mkdir(parents=True, exist_ok=True)
        temoins.to_csv(dossier / "controles_lettuce.csv", index=False)
    return temoins
