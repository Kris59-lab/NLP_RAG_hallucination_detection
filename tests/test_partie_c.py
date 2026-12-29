"""Vérifications hors ligne. Les données de test restent en mémoire ou en dossier temporaire."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src.evaluation import PREDICTIONS, REPORTS, SCORES, SEUIL_FIXE
from src.partie_c.controle import cas_partie_b
from src.partie_c.detection import _contextes, analyser
from src.partie_c.evaluation import audit_erreurs, evaluer_scores
from src.partie_c.scores import calculer_scores, charger_segments


class IntegrationC(unittest.TestCase):
    def test_passages_ragtruth(self):
        source = "passage 1:One\n\npassage 2: Two\r\n\r\npassage 3:Three"
        self.assertEqual(_contextes(source), ["One", "Two", "Three"])
        self.assertEqual(_contextes("One"), ["One"])
        self.assertEqual(_contextes(["One", "Two"]), ["One", "Two"])

    def test_controles_de_kristale(self):
        table = pd.read_csv(REPORTS / "partie_b" / "controles.csv")
        cas = cas_partie_b()
        self.assertEqual(len(cas), 10)
        self.assertEqual([c["answer"] for c in cas], table.hypothese.tolist())
        self.assertEqual([c["attendu"] for c in cas], table.attendu.ne("entailment").tolist())

    def test_decoupage_commun(self):
        test = pd.read_csv(PREDICTIONS / "pred_rouge1.csv").set_index("id", verify_integrity=True)
        self.assertEqual(len(test), 900)
        for nom in ("mnli", "hhem"):
            table = pd.read_csv(PREDICTIONS / f"pred_{nom}.csv").set_index("id", verify_integrity=True)
            pd.testing.assert_series_equal(test.label.sort_index(), table.label.sort_index())
            ids = pd.read_csv(SCORES / f"scores_{nom}.csv").id
            self.assertTrue(ids.is_unique and test.index.isin(ids).all())
        conflits = pd.read_csv(REPORTS / "partie_b" / "lecture_26_conflits.csv")
        self.assertTrue(test.loc[conflits.id].label.eq(1).all())
        self.assertTrue({15104, 12219, 12137}.issubset(test.index))

    def test_seuil_et_ordre_des_identifiants(self):
        val = pd.DataFrame({"id": [-1]})
        test = pd.DataFrame({"id": [-2, -3], "label": [1, 0], "model": ["a", "b"]})
        scores = pd.DataFrame({"id": [-3, -2], "score": [0.49, SEUIL_FIXE["lettuce"]]})
        _, decisions = evaluer_scores("lettuce", scores, val, test)
        np.testing.assert_array_equal(decisions, [1, 0])
        audit = audit_erreurs(test, decisions).set_index("groupe")
        self.assertTrue(np.isnan(audit.loc["b", "rappel"]))
        self.assertTrue(np.isnan(audit.loc["a", "faux_positifs"]))
        for erreur in [scores.iloc[:1], scores.assign(id=-2), scores.assign(score=np.nan),
                       scores.assign(score=1.1), scores.assign(id=[-2, -4])]:
            with self.assertRaises(ValueError):
                evaluer_scores("lettuce", erreur, val, test)

    def test_format_des_segments(self):
        detecteur = Mock()
        detecteur.predict.return_value = [{"text": "x"}]
        with self.assertRaises(ValueError):
            analyser(detecteur, "?", ["s"], "x")
        detecteur.predict.return_value = []
        self.assertFalse(analyser(detecteur, "?", ["s"], "x")["alerte"])

    def test_export_temporaire(self):
        donnees = pd.DataFrame({
            "id": [-1, -2, -3], "split": ["train", "val", "test"],
            "passages": ['["s"]'] * 3, "question": ["?"] * 3, "answer": ["xy"] * 3,
        })
        detecteur = Mock()
        detecteur.predict.side_effect = [[], [{"text": "x", "confidence": 0.25},
                                              {"text": "y", "confidence": 0.5}]]
        with tempfile.TemporaryDirectory() as dossier, patch("src.partie_c.scores.RACINE", Path(dossier)):
            calculer_scores(donnees, detecteur, dossier)
            scores = pd.read_csv(Path(dossier) / "scores/scores_lettuce.csv")
            segments = charger_segments(Path(dossier) / "partie_c/segments_lettuce.csv")
            self.assertEqual(scores.id.tolist(), [-2, -3])
            self.assertEqual(scores.score.tolist(), [0, 0.5])
            self.assertEqual(segments.spans_predits.iloc[1][1]["text"], "y")
            self.assertIsNone(segments.annotations.iloc[0])
            self.assertEqual(detecteur.predict.call_args.kwargs["context"], ["s"])


if __name__ == "__main__":
    unittest.main()
