"""Vérification en direct et comparaison des résultats enregistrés sur RAGTruth."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import tkinter as tk
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText

import pandas as pd

from src.comparaison import lire_comparaison
from src.evaluation import REPORTS
from src.partie_c.detection import analyser, charger_detecteur


@lru_cache(maxsize=1)
def _detecteur():
    return charger_detecteur()


def verifier(question, passages, reponse):
    sources = [p.strip() for p in passages.splitlines() if p.strip()]
    if not question.strip() or not sources or not reponse.strip():
        raise ValueError("Saisir une question, au moins un passage et une réponse.")
    return analyser(_detecteur(), question.strip(), sources, reponse)


def afficher_comparaison(cadre):
    """Relie les mesures sur le test aux 30 cas relus en partie B."""
    try:
        bilan, decisions = lire_comparaison()
        cas = pd.read_csv(REPORTS / "partie_b" / "analyse_30_cas.csv").set_index(
            "id", verify_integrity=True)
        if not cas.index.isin(decisions.index).all():
            raise ValueError("Les cas de la partie B ne correspondent pas au test.")
    except (OSError, ValueError, KeyError) as erreur:
        ttk.Label(cadre, text=f"Comparaison indisponible — {erreur}", wraplength=650).pack()
        return

    ttk.Label(cadre, text=f"RAGTruth QA · {len(decisions)} réponses de test",
              font=("Segoe UI", 15, "bold")).pack(anchor="w")
    ttk.Label(cadre, text="Les métriques portent sur tout le test. La dernière colonne concerne le cas choisi.").pack(
        anchor="w", pady=(4, 14))
    choix = ttk.Combobox(cadre, state="readonly",
                         values=[f"{i} · {c}" for i, c in cas.categorie.items()])
    choix.pack(fill="x")
    colonnes = ["Méthode", "Précision", "Rappel", "F1 positif", "F1 macro", "Cas choisi"]
    tableau = ttk.Treeview(cadre, columns=colonnes, show="headings", height=len(bilan))
    for nom, largeur in zip(colonnes, [200, 80, 75, 85, 85, 115]):
        tableau.heading(nom, text=nom)
        tableau.column(nom, width=largeur, anchor="w" if nom == "Méthode" else "center")
    tableau.pack(fill="x", pady=12)
    texte = tk.StringVar()
    ttk.Label(cadre, textvariable=texte, wraplength=650, justify="left").pack(anchor="w")

    def actualiser(event=None):
        i = cas.index[choix.current()]
        ligne = cas.loc[i]
        annotation = "hallucination annotée" if decisions.at[i, "label"] else "aucun segment annoté"
        texte.set(f"Annotation humaine — {annotation}\n\nRéponse résumée — {ligne.reponse_resumee}\n\n"
                  f"Sources résumées — {ligne.sources_resumees}\n\nRelecture de la partie B — {ligne.interpretation}")
        tableau.delete(*tableau.get_children())
        for nom, mesures in bilan.iterrows():
            chiffres = [f"{mesures[k]:.3f}".replace(".", ",")
                        for k in ("precision", "rappel", "f1", "f1_macro")]
            verdict = "Alerte" if decisions.at[i, nom] else "Aucune alerte"
            tableau.insert("", "end", values=[nom, *chiffres, verdict])

    choix.bind("<<ComboboxSelected>>", actualiser)
    choix.current(0)
    actualiser()


def ouvrir():
    fenetre = tk.Tk()
    fenetre.title("RAGTruth · Détection des hallucinations")
    onglets = ttk.Notebook(fenetre)
    onglets.pack(fill="both", expand=True)
    cadre = ttk.Frame(onglets, padding=18)
    comparaison = ttk.Frame(onglets, padding=18)
    onglets.add(cadre, text="Vérifier un texte")
    onglets.add(comparaison, text="Comparer A, B et C")
    afficher_comparaison(comparaison)
    ttk.Label(cadre, text="Vérifier un texte", font=("Segoe UI", 16, "bold")).pack(anchor="w")
    ttk.Label(cadre, text="LettuceDetect · Textes en anglais · Un passage par ligne").pack(anchor="w")
    champs = []
    for libelle, hauteur in [("Question", 2), ("Passages", 7), ("Réponse", 5)]:
        ttk.Label(cadre, text=libelle).pack(anchor="w", pady=(10, 3))
        champ = ScrolledText(cadre, height=hauteur, width=80, wrap="word", undo=True)
        champ.pack(fill="both", expand=True)
        champs.append(champ)
    reponse = champs[-1]
    reponse.tag_configure("suspect", background="#ffe3a3", foreground="#422b00")
    etat = tk.StringVar(value="La première analyse charge les poids du modèle.")
    pool = ThreadPoolExecutor(max_workers=1)

    def afficher(tache):
        if not tache.done():
            fenetre.after(100, afficher, tache)
            return
        bouton.configure(state="normal")
        for champ in champs:
            champ.configure(state="normal")
        try:
            resultat = tache.result()
        except Exception as erreur:
            etat.set(f"Analyse impossible — {erreur}")
            return
        for segment in resultat["segments"]:
            debut, fin = segment["start"], segment["end"]
            if debut is not None and fin is not None:
                reponse.tag_add("suspect", f"1.0+{debut}c", f"1.0+{fin}c")
        decision = "Réponse à relire" if resultat["alerte"] else "Aucune alerte"
        etat.set(f"{decision} · Score maximal {resultat['score']:.3f}")

    def lancer():
        reponse.tag_remove("suspect", "1.0", "end")
        textes = [champ.get("1.0", "end-1c") for champ in champs]
        for champ in champs:
            champ.configure(state="disabled")
        bouton.configure(state="disabled")
        etat.set("Analyse en cours…")
        afficher(pool.submit(verifier, *textes))

    bouton = ttk.Button(cadre, text="Vérifier un texte", command=lancer)
    bouton.pack(anchor="w", pady=12)
    ttk.Label(cadre, textvariable=etat, wraplength=620).pack(anchor="w")
    fenetre.mainloop()
    pool.shutdown(wait=False)
