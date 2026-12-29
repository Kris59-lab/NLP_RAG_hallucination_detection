"""Contrôles de l'étude et de ses artefacts réels, sans appel au réseau."""
import unittest

import nbformat
import numpy as np
import pandas as pd

from src.bilan import comparer
from src.comparaison import lire_comparaison
from src.donnees import FICHIER, RACINE, charger
from src.evaluation import METHODES, REPORTS, SCORES, SEUIL_FIXE
from src.exploration import passages_partages, recouvrements
from src.partie_c.controle import cas_partie_b


class Etude(unittest.TestCase):
    def test_notebooks_lisibles(self):
        for nom in ("partie_A", "partie_B", "partie_C", "Projet_NLP_RAGTruth"):
            with self.subTest(nom=nom):
                nb = nbformat.read(RACINE / "notebooks" / f"{nom}.ipynb", as_version=4)
                nbformat.validate(nb)
                code = [c for c in nb.cells if c.cell_type == "code" and c.source.strip()]
                self.assertTrue(all(c.execution_count is not None for c in code))
                sorties = [o for c in code for o in c.outputs]
                self.assertTrue(sorties)
                self.assertFalse(any(o.output_type == "error" for o in sorties))
                if nom.startswith("Projet"):
                    self.assertGreaterEqual(sum("image/png" in o.get("data", {}) for o in sorties), 3)

    def test_references_et_controles(self):
        _, test = lire_comparaison()
        historique = pd.read_csv(REPORTS / "partie_c/reference_historique.csv")
        historique = historique.set_index("id", verify_integrity=True).score_historique.sort_index()
        pd.testing.assert_index_equal(test.index, historique.index)
        np.testing.assert_array_equal(historique >= SEUIL_FIXE["lettuce"], test.LettuceDetect)
        controles = pd.read_csv(REPORTS / "partie_c/controles_lettuce.csv")
        self.assertEqual(controles.question.tolist(), [c["question"] for c in cas_partie_b()])
        np.testing.assert_array_equal(controles.score >= SEUIL_FIXE["lettuce"], controles.pred)

    def test_benchmark_apparie(self):
        base = REPORTS / "benchmark"
        mesures = pd.read_csv(base / "cpu.csv")
        _, test = lire_comparaison()
        ids = test.sample(n=24, random_state=42).index.tolist()
        self.assertEqual(set(mesures.methode), {"longueur", "rouge1", "rougeL", "chrf", "chrf_precision", "lettuce"})
        for r in mesures.itertuples():
            lignes = pd.read_csv(base / f"cpu_{r.methode}.csv")
            self.assertEqual(lignes.id.tolist(), ids)
            self.assertTrue(lignes.ms.gt(0).all())
            self.assertAlmostEqual(r.mediane_ms, lignes.ms.median())
            self.assertAlmostEqual(r.p95_ms, lignes.ms.quantile(.95))
            ref = pd.read_csv(SCORES / f"scores_{r.methode}.csv").set_index("id").loc[ids, "score"]
            if r.methode == "lettuce":
                seuil = SEUIL_FIXE["lettuce"]
                np.testing.assert_array_equal(lignes.score >= seuil, ref >= seuil)
            else:
                np.testing.assert_allclose(lignes.score, ref, atol=1e-10)

    @unittest.skipUnless(FICHIER.is_file(), "Préparer RAGTruth pour la vérification des lots.")
    def test_rapport_et_lots(self):
        df = charger()
        audit = recouvrements(df)
        passages = passages_partages(df)
        self.assertEqual(passages.passage.nunique(), 4)
        self.assertEqual(passages.loc[passages.split == "test", "source_id"].nunique(), 2)
        self.assertEqual(audit.loc[["source_id", "question", "passages"]].iloc[:, 2:].to_numpy().sum(), 0)
        bilan, types, delta = comparer(df)
        self.assertEqual(len(bilan), len(METHODES) + 1)
        self.assertEqual(len(delta), 2)
        attendu = pd.read_csv(REPORTS / "evaluation_detaillee.csv", index_col="methode")
        pd.testing.assert_frame_equal(bilan, attendu, atol=1e-10, rtol=0)
        pd.testing.assert_frame_equal(types, pd.read_csv(REPORTS / "par_type.csv", index_col=0),
                                      check_names=False)
        self.assertTrue(bilan[["VN", "FP", "FN", "VP"]].sum(axis=1).eq(900).all())
