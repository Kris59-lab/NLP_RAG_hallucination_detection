"""Lecture commune des résultats et décisions de test pour le notebook C et la démo."""
import pandas as pd

from src.evaluation import METHODES, REFERENCE, REPORTS


def lire_comparaison(reports=REPORTS):
    """Rattache chaque prédiction à sa réponse et contrôle les totaux du tableau."""
    bilan = pd.read_csv(reports / "resultats.csv").set_index("methode", verify_integrity=True)
    noms = {nom for nom, _ in METHODES.values()}
    if set(bilan.index) != noms | {REFERENCE}:
        raise ValueError("Comparaison incomplète. Relancer python -m src.evaluation.")

    decisions = None
    for cle, (nom, _) in METHODES.items():
        fichier = reports / "predictions" / f"pred_{cle}.csv"
        table = pd.read_csv(fichier).set_index("id", verify_integrity=True).sort_index()
        if not table[["label", "pred"]].isin([0, 1]).all().all():
            raise ValueError(f"{nom} : prédictions ou annotations non binaires.")
        if decisions is None:
            decisions = table[["label"]].copy()
        elif not decisions.label.equals(table.label):
            raise ValueError(f"{nom} : les identifiants ou annotations du test diffèrent.")
        vp = int((table.pred * table.label).sum())
        fp = int(table.pred.sum()) - vp
        if (vp, fp) != (bilan.at[nom, "trouvees"], bilan.at[nom, "fausses_alertes"]):
            raise ValueError(f"{nom} : relancer python -m src.evaluation pour actualiser le tableau.")
        decisions[nom] = table.pred
    decisions[REFERENCE] = 1
    return bilan, decisions
