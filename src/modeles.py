"""Prépare le cache local. Les modèles optionnels ne sont pas exécutés ici."""
import argparse
import hashlib
from pathlib import Path

from huggingface_hub import snapshot_download

from src.partie_c.detection import MODELE_PAR_DEFAUT, REVISION_MODELE

MODELES = {
    "lettuce": (MODELE_PAR_DEFAUT, REVISION_MODELE),
    "bertscore": ("FacebookAI/roberta-large", "722cf37b1afa9454edce342e7895e588b6ff1d59"),
    "mnli": ("microsoft/deberta-large-mnli", "7296194b9009373def4f7c5dad292651e4b5cf4e"),
    "hhem": ("vectara/hallucination_evaluation_model", "de9a5e6ba9ba49531a022dba17e35ffeb2a6fad8"),
    "flan": ("google/flan-t5-base", "7bcac572ce56db69c1ea7c8af255c5d7c9672fc2"),
}
SHA_LETTUCE = "bbd64cc0ce5886bcb35a595622851f8b79bc2ece3284d254a7f08b32817a266e"


def telecharger(nom):
    depot, revision = MODELES[nom]
    fichiers = ["*.json", "merges.txt", "vocab.txt", "*.model", "*.safetensors"]
    if nom in {"mnli", "hhem"}:
        fichiers.append("pytorch_model*.bin")
    dossier = Path(snapshot_download(repo_id=depot, revision=revision, allow_patterns=fichiers))
    if nom == "lettuce":
        with (dossier / "model.safetensors").open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != SHA_LETTUCE:
                raise ValueError("Empreinte des poids LettuceDetect incorrecte.")
    return dossier


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modeles", nargs="+", choices=MODELES, default=["lettuce"])
    for cle in parser.parse_args().modeles:
        print(cle, telecharger(cle))
