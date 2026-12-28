"""Prépare les données : garde les questions-réponses de RAGTruth et fait le découpage.

Lancer : python -m src.donnees
"""
import json
import random
from pathlib import Path

import pandas as pd

from data.telecharger import RAW, telecharger

RACINE = Path(__file__).resolve().parent.parent
FICHIER = RACINE / "data" / "ragtruth_qa.csv"


def lire_jsonl(nom):
    with open(RAW / nom, encoding="utf-8") as f:
        return [json.loads(ligne) for ligne in f]


def preparer():
    """Une ligne par réponse. label = 1 si au moins un segment est annoté."""
    telecharger()
    sources = {s["source_id"]: s for s in lire_jsonl("source_info.jsonl")}
    lignes = []
    for r in lire_jsonl("response.jsonl"):
        s = sources[r["source_id"]]
        if s["task_type"] != "QA":
            continue
        lignes.append({
            "id": int(r["id"]),
            "source_id": r["source_id"],
            "model": r["model"],
            "split": r["split"],
            "question": s["source_info"]["question"],
            "passages": s["source_info"]["passages"],
            "answer": r["response"],
            "label": int(len(r["labels"]) > 0),
            "types": ";".join(sorted({x["label_type"] for x in r["labels"]})),
        })
    df = pd.DataFrame(lignes)

    # Validation : 20 % des QUESTIONS du train, avec toutes leurs réponses
    questions = sorted(df.loc[df.split == "train", "source_id"].unique())
    random.Random(42).shuffle(questions)
    validation = set(questions[: len(questions) // 5])
    df.loc[df.source_id.isin(validation), "split"] = "val"

    df.to_csv(FICHIER, index=False)
    return df


def charger():
    """Lit les données préparées, ou les prépare si besoin."""
    if not FICHIER.exists():
        return preparer()
    return pd.read_csv(FICHIER, keep_default_na=False)


if __name__ == "__main__":
    df = preparer()
    print(df.groupby("split").label.agg(reponses="count", part_hallucinee="mean").round(3))
