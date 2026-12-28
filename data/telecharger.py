"""Télécharge RAGTruth dans data/raw/ et vérifie les fichiers.

Lancer : python data/telecharger.py
"""
import hashlib
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parent / "raw"
URL = ("https://raw.githubusercontent.com/ParticleMedia/RAGTruth/"
       "c103204b9ce28d6bbad859304bf30de72b8ed8fe/dataset/")
SHA256 = {
    "source_info.jsonl": "0dffc26ea9f3c1c3d7c7e8336b56ef1646e3cec876edffcca3c9c624d12d578b",
    "response.jsonl": "e4c2e4ac24fff676d8984cc61c35d791612fadc58015335d97dd632375e18073",
}


def telecharger():
    RAW.mkdir(parents=True, exist_ok=True)
    for nom, attendu in SHA256.items():
        chemin = RAW / nom
        if not chemin.exists():
            print("Téléchargement de", nom)
            urllib.request.urlretrieve(URL + nom, chemin)
        if hashlib.sha256(chemin.read_bytes()).hexdigest() != attendu:
            raise ValueError(f"{nom} est incomplet ou différent. Supprimer {chemin} et relancer.")


if __name__ == "__main__":
    telecharger()
