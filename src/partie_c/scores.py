"""Calcul des scores et conservation des segments pour validation et test."""
import json
from pathlib import Path

import pandas as pd

from src.donnees import RACINE, charger, lire_jsonl
from src.partie_c.detection import analyser, charger_detecteur


def calculer_scores(donnees=None, detecteur=None, repertoire=None):
    """Génère les scores de validation/test et les segments, sans toucher aux labels."""
    donnees = charger() if donnees is None else donnees
    repertoire = Path(repertoire) if repertoire else RACINE / "reports"
    scores_dir = repertoire / "scores"
    details_dir = repertoire / "partie_c"
    scores_dir.mkdir(parents=True, exist_ok=True)
    details_dir.mkdir(parents=True, exist_ok=True)

    echantillon = donnees[donnees.split.isin(["val", "test"])]
    if set(echantillon.split) != {"val", "test"} or not echantillon.id.is_unique:
        raise ValueError("Validation et test requis avec des identifiants uniques.")
    fichier_reponses = RACINE / "data" / "raw" / "response.jsonl"
    annotations = {}
    if fichier_reponses.exists():
        annotations = {
            int(reponse["id"]): reponse.get("labels", [])
            for reponse in lire_jsonl("response.jsonl")
        }
    detecteur = detecteur or charger_detecteur()
    scores, details = [], []
    for ligne in echantillon.itertuples(index=False):
        resultat = analyser(detecteur, ligne.question, ligne.passages, ligne.answer)
        scores.append({"id": ligne.id, "score": resultat["score"]})
        details.append({
            "id": ligne.id,
            "spans_predits": json.dumps(resultat["segments"], ensure_ascii=False),
            "annotations": json.dumps(
                annotations[int(ligne.id)], ensure_ascii=False
            ) if int(ligne.id) in annotations else "",
        })

    table_scores = pd.DataFrame(scores)
    table_scores.to_csv(scores_dir / "scores_lettuce.csv", index=False)
    pd.DataFrame(details).to_csv(details_dir / "segments_lettuce.csv", index=False)
    return table_scores


def charger_segments(fichier=None):
    """Charge les segments calculés, en gardant les structures JSON exploitables."""
    fichier = Path(fichier) if fichier else RACINE / "reports" / "partie_c" / "segments_lettuce.csv"
    segments = pd.read_csv(fichier, keep_default_na=False)
    segments["spans_predits"] = segments.spans_predits.map(json.loads)
    if "annotations" in segments:
        segments["annotations"] = segments.annotations.map(
            lambda valeur: json.loads(valeur) if valeur else None
        )
    else:
        segments["annotations"] = None
    return segments


if __name__ == "__main__":
    resultat = calculer_scores()
    print(f"Scores LettuceDetect générés pour {len(resultat)} réponses de validation/test.")
