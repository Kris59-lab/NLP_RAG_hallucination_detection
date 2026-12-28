# Détecter les hallucinations dans les réponses d’un RAG

Nous étudions la **fidélité aux passages fournis** sur RAGTruth QA en anglais. Le système reçoit une question, trois passages et une réponse existante. Il signale les réponses à relire et surligne les segments suspects. Une réponse est positive si les annotateurs ont marqué au moins un segment sans appui ou contradictoire. Le projet évalue la classification binaire par réponse.

**Résultat principal.** Sur 900 réponses, LettuceDetect retrouve 114 des 160 réponses annotées et produit 78 fausses alertes. Son F1 positif atteint 0,648 et son F1 macro 0,781. Son rappel sur les contradictions manifestes est de 8 sur 26. 

## Équipe

| Membre | Partie | Périmètre |
|---|---|---|
| Paul Mouyebissi | A | Données, exploration, métriques lexicales et sémantiques, calibration et évaluation |
| Kristale Mayila | B | Inférence en langage naturel, DeBERTa-MNLI et HHEM, cas contrôlés et analyse des erreurs |
| Fhaleïna Mouckeytou | C | LettuceDetect, détection de segments, comparaison finale et démonstration |

## Structure du dépôt

```
├── README.md
├── requirements.txt
├── data/          # script de téléchargement et licence (les données ne sont pas versionnées)
├── notebooks/     # exploration et expériences, un notebook par partie
├── src/           # code partagé : préparation des données et évaluation
├── app/           # démonstration
└── reports/       # figures, scores, prédictions et tableau de résultats
```

## Reproduire les résultats

Toutes les commandes se lancent depuis la racine du dépôt.

```bash
pip install -r requirements.txt
```

### 1. Télécharger et explorer les données

```bash
python -m src.donnees
jupyter notebook notebooks/partie_A.ipynb
```

Le premier module télécharge [source_info.jsonl](https://raw.githubusercontent.com/ParticleMedia/RAGTruth/c103204b9ce28d6bbad859304bf30de72b8ed8fe/dataset/source_info.jsonl) et [response.jsonl](https://raw.githubusercontent.com/ParticleMedia/RAGTruth/c103204b9ce28d6bbad859304bf30de72b8ed8fe/dataset/response.jsonl) dans `data/raw/`, puis contrôle leurs empreintes SHA-256. En cas d’accès réseau restreint, enregistrer les deux fichiers depuis ces liens dans ce même répertoire. La copie de la [licence du corpus](data/LICENSE_RAGTruth.txt) accompagne le projet.

Le notebook contient l’exploration, les métriques ROUGE, chrF et BERTScore, et leurs résultats.

### 2. Évaluer les méthodes

```bash
python -m src.evaluation
```

Chaque méthode fournit un fichier `reports/scores/scores_<methode>.csv` avec deux colonnes, `id` et `score`. Le seuil est choisi sur la validation, puis le F1 est mesuré sur le test. Le tableau est enregistré dans `reports/resultats.csv` et le graphique dans `reports/figures/`.
