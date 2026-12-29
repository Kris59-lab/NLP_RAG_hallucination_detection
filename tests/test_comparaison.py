"""Vérifie les liens entre les données, les neuf méthodes et les rapports."""
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

from src.comparaison import lire_comparaison
from src.donnees import FICHIER, charger
from src.evaluation import METHODES, REPORTS, SCORES, predire


class ComparaisonABC(unittest.TestCase):
    def test_metriques_et_cas_relus(self):
        bilan, decisions = lire_comparaison()
        self.assertEqual(len(decisions), 900)
        cas = pd.read_csv(REPORTS / "partie_b" / "analyse_30_cas.csv")
        self.assertEqual(cas.id.nunique(), 30)
        self.assertTrue(cas.id.isin(decisions.index).all())
        for nom, ligne in bilan.iterrows():
            with self.subTest(methode=nom):
                p, r, f, _ = precision_recall_fscore_support(
                    decisions.label, decisions[nom], average="binary", zero_division=0)
                macro = f1_score(decisions.label, decisions[nom], average="macro")
                np.testing.assert_allclose(
                    ligne[["precision", "rappel", "f1", "f1_macro"]],
                    [p, r, f, macro], atol=0.00005, rtol=0)
                self.assertLessEqual(ligne.ic_bas, f)
                self.assertGreaterEqual(ligne.ic_haut, f)

    @unittest.skipUnless(FICHIER.is_file(), "Exécuter python -m src.donnees pour vérifier les seuils.")
    def test_predictions_depuis_les_scores(self):
        df = charger()
        self.assertEqual(df.groupby("source_id").split.nunique().max(), 1)
        val, test = (df[df.split == s] for s in ("val", "test"))
        _, decisions = lire_comparaison()
        np.testing.assert_array_equal(decisions.loc[test.id, "label"], test.label)
        for cle, (nom, _) in METHODES.items():
            with self.subTest(methode=nom):
                scores = pd.read_csv(SCORES / f"scores_{cle}.csv")
                pred = predire(cle, scores.iloc[::-1], val, test)
                np.testing.assert_array_equal(pred, decisions.loc[test.id, nom])
