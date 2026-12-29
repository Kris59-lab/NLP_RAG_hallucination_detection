"""Statistiques descriptives de RAGTruth QA, sans modifier les textes d'inférence."""
from collections import Counter
import itertools
import re

import langid
import pandas as pd

from src.donnees import lire_jsonl
from src.partie_c.detection import _contextes

LOTS = ["train", "val", "test"]


def normaliser(texte):
    return " ".join(texte.casefold().split())


def tokens(texte):
    """Unités lexicales Unicode, nombres compris, avec apostrophes internes."""
    return re.findall(r"[^\W_]+(?:['’][^\W_]+)*", texte.casefold())


def statistiques(df):
    sources = df.drop_duplicates("source_id")
    repartition = df.groupby("split").agg(
        questions=("source_id", "nunique"), reponses=("id", "size"), positives=("label", "sum")
    ).loc[LOTS]
    repartition["negatives"] = repartition.reponses - repartition.positives
    repartition["part_positive"] = repartition.positives / repartition.reponses
    longueurs = []
    for nom, textes in [("Questions", sources.question), ("Passages groupés", sources.passages),
                        ("Réponses", df.answer), ("Réponses 0", df.loc[df.label == 0, "answer"]),
                        ("Réponses 1", df.loc[df.label == 1, "answer"])]:
        mots = textes.map(tokens)
        for unite, serie in [("caractères", textes.str.len()), ("tokens", mots.str.len())]:
            longueurs.append([nom, unite, len(serie), serie.mean(), serie.median(),
                              serie.quantile(.95), serie.max()])
    longueurs = pd.DataFrame(longueurs, columns=["Champ", "Unité", "n", "Moyenne", "Médiane", "P95", "Max"])
    return repartition, longueurs


def frequences(df, n=10):
    lignes, vocabulaire = [], []
    train = df[df.split == "train"]
    for nom, jeu in [("Corpus QA", df), ("Train", train), ("Train 0", train[train.label == 0]),
                     ("Train 1", train[train.label == 1])]:
        mots, paires = Counter(), Counter()
        for reponse in jeu.answer:
            seq = tokens(reponse)
            mots.update(seq)
            paires.update(" ".join(p) for p in itertools.pairwise(seq))
        vocabulaire.append([nom, sum(mots.values()), len(mots), len(paires)])
        for unite, compteur in [("mot", mots), ("bigramme", paires)]:
            for rang, (terme, effectif) in enumerate(compteur.most_common(n), 1):
                lignes.append([nom, unite, rang, terme, effectif, 1000 * effectif / sum(compteur.values())])
    return (pd.DataFrame(vocabulaire, columns=["Lot", "Tokens", "Mots distincts", "Bigrammes distincts"]),
            pd.DataFrame(lignes, columns=["Lot", "Unité", "Rang", "Terme", "Effectif", "Par mille"]))


def recouvrements(df):
    """Ne pas confondre la répétition des six réponses avec une fuite entre lots."""
    details = []
    for champ in ["source_id", "question", "passages", "answer"]:
        valeurs = df[champ].astype(str).map(normaliser)
        lots = [set(valeurs[df.split == s]) for s in LOTS]
        details.append([champ, valeurs.nunique(), valeurs.duplicated().sum(),
                        *(len(a & b) for a, b in itertools.combinations(lots, 2))])
    return pd.DataFrame(details, columns=["Champ", "Distincts", "Répétitions", "train-val",
                                          "train-test", "val-test"]).set_index("Champ")


def passages_partages(df):
    """Liste les questions dont un passage normalisé existe dans un autre lot."""
    textes = df.drop_duplicates("source_id")[["source_id", "split", "passages"]].copy()
    textes["passage"] = textes.pop("passages").map(_contextes)
    textes = textes.explode("passage", ignore_index=True)
    textes["passage"] = textes.passage.map(normaliser)
    commun = textes.groupby("passage").split.transform("nunique").gt(1)
    return textes.loc[commun].sort_values(["passage", "split", "source_id"])


def qualite(df):
    brutes = lire_jsonl("response.jsonl")
    sources = lire_jsonl("source_info.jsonl")
    ids = set(df.id)
    qa = [r for r in brutes if int(r["id"]) in ids]
    labels = [(r["response"], l) for r in qa for l in r["labels"]]
    incorrects = sum(not (0 <= l["start"] < l["end"] <= len(t)
                           and t[l["start"]:l["end"]] == l["text"]) for t, l in labels)
    assert len(qa) == len(df) == len(ids)
    assert {int(r["id"]): int(bool(r["labels"])) for r in qa} == df.set_index("id").label.to_dict()
    champs = ["id", "source_id", "model", "split", "question", "passages", "answer", "label"]
    vides = sum((df[k].isna() | df[k].astype(str).str.strip().eq("")).sum() for k in champs)
    return pd.Series({"Sources brutes": len(sources), "Réponses brutes": len(brutes),
                      "Champs obligatoires vides": int(vides), "ID répétés": int(df.id.duplicated().sum()),
                      "Segments annotés": len(labels), "Segments mal alignés": incorrects,
                      **Counter(r["quality"] for r in qa)})


def langues(df):
    """Une prédiction par réponse. Seuls les comptes sont utilisés pour l'audit."""
    par_texte = {texte: langid.classify(texte)[0] for texte in df.answer.unique()}
    return df.answer.map(par_texte)
