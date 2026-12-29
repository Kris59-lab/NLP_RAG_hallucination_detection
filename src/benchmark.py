"""Mesure CPU sur les mêmes réponses, dans un processus neuf par méthode."""
import json
import os
import platform
import subprocess
import sys
from time import perf_counter_ns

import numpy as np
import pandas as pd
import psutil

from src.donnees import RACINE, charger

DOSSIER = RACINE / "reports" / "benchmark"
METHODES_CPU = ("longueur", "chrf", "chrf_precision", "rouge1", "rougeL", "lettuce")


def construire(cle):
    if cle == "longueur":
        return lambda r: len(r.answer.split()), 0
    if cle.startswith("chrf"):
        from sacrebleu.metrics import CHRF
        metric = CHRF(beta=0) if cle == "chrf_precision" else CHRF()
        return lambda r: metric.sentence_score(r.answer, [r.passages]).score / 100, 0
    if cle.startswith("rouge"):
        from rouge_score.rouge_scorer import RougeScorer
        metric = RougeScorer([cle], use_stemmer=True)
        return lambda r: metric.score(r.passages, r.answer)[cle].precision, 0
    if cle != "lettuce":
        raise ValueError(cle)
    import torch
    from src.partie_c.detection import charger_detecteur, analyser
    torch.set_num_threads(4)
    torch.manual_seed(42)
    detecteur = charger_detecteur(device="cpu")
    taille = sum(p.numel() * p.element_size() for p in detecteur.detector.model.parameters())
    return lambda r: analyser(detecteur, r.question, r.passages, r.answer)["score"], taille


def chronometrer(cle):
    calcul, octets = construire(cle)
    donnees = charger()
    test = donnees[donnees.split == "test"].sort_values("id").sample(n=24, random_state=42)
    calcul(donnees[donnees.split == "val"].iloc[0])
    mesures = []
    for r in test.itertuples(index=False):
        debut = perf_counter_ns()
        score = calcul(r)
        mesures.append((r.id, (perf_counter_ns() - debut) / 1e6, score))
    rss = psutil.Process().memory_info().rss / 2**20
    details = pd.DataFrame(mesures, columns=["id", "ms", "score"])
    reference = pd.read_csv(RACINE / "reports" / "scores" / f"scores_{cle}.csv").set_index("id")
    attendu = reference.loc[details.id, "score"].to_numpy()
    if cle == "lettuce":
        from src.evaluation import SEUIL_FIXE
        seuil = SEUIL_FIXE[cle]
        np.testing.assert_array_equal(details.score >= seuil, attendu >= seuil)
    else:
        np.testing.assert_allclose(details.score, attendu, atol=1e-10)
    details.to_csv(DOSSIER / f"cpu_{cle}.csv", index=False)
    return dict(methode=cle, n=len(details), mediane_ms=details.ms.median(),
                p95_ms=details.ms.quantile(.95), parametres_mio=octets / 2**20,
                rss_fin_mio=rss, processeur=platform.processor(), fils_max=4)


def lancer():
    DOSSIER.mkdir(exist_ok=True, parents=True)
    env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4",
               TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="")
    mesures = []
    for cle in METHODES_CPU:
        sortie = subprocess.check_output([sys.executable, "-m", "src.benchmark", cle],
                                         cwd=RACINE, env=env, text=True)
        mesures.append(json.loads(sortie.splitlines()[-1]))
        print(cle, round(mesures[-1]["mediane_ms"], 2), "ms", flush=True)
    pd.DataFrame(mesures).to_csv(DOSSIER / "cpu.csv", index=False)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        lancer()
    else:
        print(json.dumps(chronometrer(sys.argv[1])))
