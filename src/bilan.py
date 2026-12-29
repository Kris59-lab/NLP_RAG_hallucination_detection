"""Évaluation détaillée par réponse et incertitude par question."""
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)

from src.comparaison import lire_comparaison
from src.donnees import charger
from src.evaluation import METHODES, REFERENCE, REPORTS, SCORES, SEUIL_FIXE, meilleur_seuil, predire


def intervalles(test, decisions, tirages=5000, graine=42):
    """Rééchantillonne les questions avec leurs six réponses et apparie les méthodes."""
    groupes = test.source_id.to_numpy()
    n = len(np.unique(groupes))
    choix = np.random.default_rng(graine).integers(n, size=(tirages, n))
    y = test.label.to_numpy()
    simulations = {}
    for nom in decisions:
        pred = decisions[nom].to_numpy()
        comptes = pd.DataFrame({"vp": y * pred, "den": y + pred}).groupby(groupes).sum().to_numpy()
        vp, den = comptes[choix].sum(axis=1).T
        simulations[nom] = np.divide(2 * vp, den, out=np.zeros(len(vp)), where=den > 0)
    valeurs = pd.DataFrame(simulations)
    bornes = valeurs.quantile([.025, .975]).T
    bornes.columns = ["ic_questions_bas", "ic_questions_haut"]
    ecarts = valeurs[METHODES["lettuce"][0]] - valeurs[METHODES["hhem"][0]]
    return bornes, ecarts.quantile([.025, .975]).to_numpy()


def comparer(df):
    bilan, decisions = lire_comparaison()
    val, test = (df[df.split == s].copy() for s in ("val", "test"))
    decisions = decisions.loc[test.id]
    np.testing.assert_array_equal(decisions.label, test.label)
    lignes = []
    for cle, (nom, fidele) in METHODES.items():
        scores = pd.read_csv(SCORES / f"scores_{cle}.csv")
        np.testing.assert_array_equal(predire(cle, scores, val, test), decisions[nom])
        index = scores.set_index("id").score
        signe = -1 if fidele else 1
        seuil = SEUIL_FIXE.get(cle)
        if seuil is None:
            seuil = signe * meilleur_seuil(val.label, signe * index.loc[val.id])
        risque = signe * index.loc[test.id].to_numpy()
        lignes.append((nom, "<=" if fidele else ">=", seuil, roc_auc_score(test.label, risque),
                       average_precision_score(test.label, risque)))
    lignes.append((REFERENCE, "toujours", np.nan, np.nan, np.nan))
    seuils = pd.DataFrame(lignes, columns=["methode", "alerte", "seuil", "roc_auc", "ap"]).set_index("methode")
    details = []
    for nom in bilan.index:
        pred = decisions[nom]
        p, r, f, n = precision_recall_fscore_support(test.label, pred, labels=[0, 1], zero_division=0)
        vn, fp, fn, vp = confusion_matrix(test.label, pred, labels=[0, 1]).ravel()
        details.append([nom, p[0], r[0], f[0], n[0], p[1], r[1], f[1], n[1],
                        f1_score(test.label, pred, average="macro"), vn, fp, fn, vp])
    tableau = pd.DataFrame(details, columns=["methode", "P0", "R0", "F1_0", "n0", "P1", "R1",
                                            "F1_1", "n1", "F1_macro", "VN", "FP", "FN", "VP"]).set_index("methode")
    np.testing.assert_allclose(tableau[["P1", "R1", "F1_1", "F1_macro"]],
                               bilan[["precision", "rappel", "f1", "f1_macro"]], atol=.00005, rtol=0)
    interv, delta = intervalles(test, decisions[bilan.index])
    complet = tableau.join(seuils).join(bilan[["ic_bas", "ic_haut"]]).join(interv)
    types = test.set_index("id").types.str.get_dummies(sep=";")
    erreurs = types.T.dot(decisions[bilan.index])
    erreurs.insert(0, "Total", types.sum())
    return complet, erreurs, delta


if __name__ == "__main__":
    tableau, types, delta = comparer(charger())
    tableau.to_csv(REPORTS / "evaluation_detaillee.csv")
    types.to_csv(REPORTS / "par_type.csv", index_label="type")
    print(tableau.round(4).to_string())
    print(types.to_string())
    print("IC 95 % apparié du gain de F1 positif de LettuceDetect sur HHEM", delta)
