# Détecter les hallucinations dans les réponses d’un RAG

Nous étudions la **fidélité aux passages fournis** sur RAGTruth QA en anglais. Le système reçoit une question, trois passages et une réponse existante. Il signale les réponses à relire et surligne les segments suspects. Une réponse est positive si les annotateurs ont marqué au moins un segment sans appui ou contradictoire. Le projet évalue la classification binaire par réponse.

**Résultat principal.** Sur 900 réponses, LettuceDetect retrouve 114 des 160 réponses annotées et produit 78 fausses alertes. Son F1 positif atteint 0,648 et son F1 macro 0,781. Son rappel sur les contradictions manifestes est de 8 sur 26. 

[Diapositives](reports/Presentation_NLP.pdf) · [Vidéo de secours](reports/Demo_LettuceDetect.mp4) · 

## Équipe

| Membre | Partie | Périmètre |
|---|---|---|
| Paul Mouyebissi | A | Données, exploration, métriques lexicales et sémantiques, calibration et évaluation |
| Kristale Mayila | B | Inférence en langage naturel, DeBERTa-MNLI et HHEM, cas contrôlés et analyse des erreurs |
| Fhaleïna Mouckeytou | C | LettuceDetect, détection de segments, comparaison finale et démonstration |


### 1. Télécharger et explorer les données

```bash
python -m src.donnees
python -m src.exploration
```

Le module télécharge [source_info.jsonl](https://raw.githubusercontent.com/ParticleMedia/RAGTruth/c103204b9ce28d6bbad859304bf30de72b8ed8fe/dataset/source_info.jsonl) et [response.jsonl](https://raw.githubusercontent.com/ParticleMedia/RAGTruth/c103204b9ce28d6bbad859304bf30de72b8ed8fe/dataset/response.jsonl) dans `data/raw/`, puis contrôle leurs empreintes SHA-256. En cas d’accès réseau restreint, enregistrer les deux fichiers depuis ces liens dans ce même répertoire. La copie de la [licence du corpus](data/LICENSE_RAGTruth.txt) accompagne le projet.

