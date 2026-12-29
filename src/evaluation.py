"""Évalue toutes les méthodes de la même façon.

Chaque méthode fournit reports/scores/scores_<methode>.csv, avec les colonnes id et score.

Lancer : python -m src.evaluation
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_curve, precision_recall_fscore_support

from src.donnees import RACINE, charger

REPORTS = RACINE / "reports"
SCORES = REPORTS / "scores"
PREDICTIONS = REPORTS / "predictions"
FIGURES = REPORTS / "figures"

# Nom affiché, puis True si un score élevé veut dire « réponse fidèle »
METHODES = {
    "rouge1": ("ROUGE-1", True),
    "rougeL": ("ROUGE-L", True),
    "chrf": ("chrF (réglage par défaut)", True),
    "chrf_precision": ("chrF (précision)", True),
    "bertscore": ("BERTScore", True),
    "longueur": ("Longueur de la réponse", False),
    "mnli": ("DeBERTa-MNLI", True),
    "hhem": ("HHEM", True),
    "lettuce": ("LettuceDetect", False),
}
# LettuceDetect a déjà vu le train, donc aussi notre validation : seuil fixe
SEUIL_FIXE = {"lettuce": 0.5}
REFERENCE = "Toujours halluciné"


def meilleur_seuil(y, suspicion):
    """Seuil qui donne le meilleur F1 sur la classe hallucinée."""
    p, r, seuils = precision_recall_curve(y, suspicion)
    f1 = 2 * p * r / np.maximum(p + r, 1e-9)
    return seuils[np.argmax(f1[:-1])]


def bootstrap_f1(y, pred, tirages=1000):
    """Intervalle à 95 % du F1, en retirant les réponses du test avec remise."""
    rng = np.random.default_rng(0)
    f1 = []
    for _ in range(tirages):
        i = rng.integers(0, len(y), len(y))
        f1.append(f1_score(y[i], pred[i], zero_division=0))
    return np.percentile(f1, [2.5, 97.5])


def mesurer(nom, y, pred):
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    bas, haut = bootstrap_f1(y, pred)
    return {"methode": nom, "precision": p, "rappel": r, "f1": f1, "ic_bas": bas,
            "ic_haut": haut, "f1_macro": f1_score(y, pred, average="macro"),
            "trouvees": int((pred * y).sum()), "fausses_alertes": int((pred * (1 - y)).sum())}


def predire(cle, scores, validation, test):
    """Aligne les scores par id et renvoie les décisions dans l'ordre du test."""
    if not {"id", "score"}.issubset(scores.columns):
        raise ValueError(f"{cle} : colonnes id et score requises.")
    valeurs = scores.set_index("id", verify_integrity=True).score
    ids_test = pd.Index(test.id)
    attendus = ids_test.append(pd.Index(validation.id))
    # Une méthode à seuil fixe peut aussi fournir le test seul (protocole A).
    if cle in SEUIL_FIXE and len(valeurs) == len(test):
        attendus = ids_test
    if not attendus.is_unique or not valeurs.index.sort_values().equals(attendus.sort_values()):
        raise ValueError(f"{cle} : identifiants incompatibles avec le découpage.")
    if not np.isfinite(valeurs).all():
        raise ValueError(f"{cle} : scores manquants ou non finis.")
    if cle == "lettuce" and not valeurs.between(0, 1).all():
        raise ValueError("LettuceDetect : score hors de [0, 1].")
    # Même sens pour tous : plus c'est haut, plus la réponse est suspecte.
    suspicion = -valeurs if METHODES[cle][1] else valeurs
    if cle in SEUIL_FIXE:
        seuil = SEUIL_FIXE[cle]
    else:
        seuil = meilleur_seuil(validation.label, suspicion.loc[validation.id])
    return (suspicion.loc[ids_test].to_numpy() >= seuil).astype(int)


def evaluer(df):
    """Évalue les méthodes disponibles sur le même test avant d'écrire les rapports."""
    if not df.id.is_unique:
        raise ValueError("Chaque réponse doit avoir un identifiant unique.")
    val, test = (df[df.split == s] for s in ("val", "test"))
    y_test = test.label.to_numpy()
    lignes = [mesurer(REFERENCE, y_test, np.ones_like(y_test))]
    predictions = {}
    for chemin in sorted(SCORES.glob("scores_*.csv")):
        cle = chemin.stem.removeprefix("scores_")
        if cle not in METHODES:
            raise KeyError(f"Ajouter « {cle} » dans METHODES (src/evaluation.py)")
        pred = predire(cle, pd.read_csv(chemin), val, test)
        predictions[cle] = pred
        lignes.append(mesurer(METHODES[cle][0], y_test, pred))
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    for cle, pred in predictions.items():
        test[["id", "label"]].assign(pred=pred).to_csv(
            PREDICTIONS / f"pred_{cle}.csv", index=False)
    resultats = pd.DataFrame(lignes).sort_values("f1", ascending=False).reset_index(drop=True)
    resultats.round(4).to_csv(REPORTS / "resultats.csv", index=False)
    return resultats


def graphique(resultats):
    """F1 de chaque méthode, avec son intervalle à 95 %."""
    reference = resultats.loc[resultats.methode == REFERENCE, "f1"].iloc[0]
    res = resultats[resultats.methode != REFERENCE].sort_values("f1")
    # en gris : la longueur, qui n'est pas une vraie méthode
    couleurs = ["#a8a8a8" if m == METHODES["longueur"][0] else "#b5941a" for m in res.methode]
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(res) + 1.3))
    ax.barh(res.methode, res.f1, height=0.5, color=couleurs,
            xerr=[res.f1 - res.ic_bas, res.ic_haut - res.f1],
            error_kw={"ecolor": "#444444", "elinewidth": 1.2, "capsize": 3})
    for y, (f1, haut) in enumerate(zip(res.f1, res.ic_haut)):
        ax.text(haut + 0.015, y, f"{f1:.2f}".replace(".", ","), va="center")
    ax.axvline(reference, color="#555555", linestyle=(0, (6, 4)), linewidth=1.5)
    ax.text(reference, len(res) - 0.4, f"toujours halluciné : {reference:.2f}".replace(".", ","),
            ha="center", va="bottom", color="#555555", fontsize=9)
    ax.set_xlabel("F1 sur la classe « hallucinée » (test, barres : IC 95 %)")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, len(res) - 0.4)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "f1_par_methode.png", dpi=200)
    return fig


if __name__ == "__main__":
    tableau = evaluer(charger())
    graphique(tableau)
    print(tableau.round(3).to_string(index=False))
