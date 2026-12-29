# Audit de conformité · RAGTruth QA

**Référentiel** — Marion Schaeffer, *NLP Final Project — Assignment*, sections « Technical requirements », « Deliverables », « Oral defense », « Key dates », « Grading » et « Rules ». État local au 29 décembre 2026. Le barème sert de grille de vérification. La note relève de l’enseignante.

**Périmètre** — [Étude exécutée](../notebooks/Projet_NLP_RAGTruth.ipynb), [README](../README.md), contributions de Paul Mouyebissi, Kristale Mayila et Fhaleïna Mouckeytou. Les résultats portent sur la fidélité de réponses existantes à des passages écrits. Aucun moteur de recherche, générateur ou système de reconnaissance d’entités n’est évalué.

## Conformité aux exigences

| Critère officiel | Avant finalisation | État observé et preuves |
|---|---|---|
| Problème et données · 2 points | Satisfait | **Satisfait.** Problème mesurable, langue, sources, licence MIT et classe positive explicites. Le corpus comprend 17 790 réponses, dont 5 934 de QA. Sections 1 et 2. |
| EDA · source, collecte, taille et partitions | Partiel | **Satisfait.** Génération par six modèles, annotation humaine, 989 questions. Les 672, 167 et 150 questions forment trois lots disjoints. Sections 2 à 4. |
| EDA · classes, longueurs, lexique | Partiel | **Satisfait.** Statistiques de caractères et tokens, quantiles, 15 357 unités lexicales distinctes dans les réponses et 12 735 dans l’entraînement. Fréquences de mots et bigrammes par classe, EDA descriptive séparée de la calibration. |
| EDA · langues, doublons, bruit, annotations et prétraitement · ensemble EDA 2 points | Incomplet | **Satisfait avec limites.** langid classe 5 933 textes en anglais et un en latin. Le texte 15879 contient une liste de températures en anglais. Aucun champ obligatoire vide, 143 refus incorrects, 24 réponses tronquées et 2 927 segments correctement alignés. La section 9 mesure les effets des passages et refus répétés. |
| Architecture et comparaison · 3 points | Partiel | **Satisfait.** Neuf méthodes, plus la référence constante, sur les mêmes 900 réponses. Sections 5 à 8. [Mesures CPU](benchmark/cpu.csv) sur six méthodes, coût, mémoire, taille, supervision, interprétabilité et [limites du modèle](partie_c/validation.md). Les temps des trois autres réseaux sont historiques. Le recours à un LLM juge est facultatif. |
| Évaluation · métriques de classification | Partiel | **Satisfait.** [Précision, rappel, F1 par classe, macro, seuils, matrices, ROC-AUC et AP](evaluation_detaillee.csv), intervalles sur réponses et sur questions. La référence constante n’a pas de score de classement. |
| Évaluation · erreurs, biais, reproductibilité · ensemble évaluation 3 points | Partiel | **Satisfait avec limites.** Sections 8, 9 et 11. [Détections par type](par_type.csv), vrais et faux positifs, omissions, 30 lectures ciblées, contradictions et biais d’entraînement. L’indépendance du test par rapport aux poids préentraînés n’est pas démontrée. Pas de métrique de localisation. |
| Code et dépôt · documentation, installation, données, versions | Partiel | **Satisfait localement.** [Versions exactes](../requirements.txt), [environnement Windows](../environment-windows.yml), scripts de données et de modèles, graines, seuils, commandes et attributions. Les poids préentraînés ne nécessitent pas d’entraînement local. |
| Code et dépôt · protocoles expérimentaux | Partiel | **Reproduction des évaluations vérifiée.** Les scores des trois réseaux de A et B sont conservés. BERTScore peut être recalculé dans A. La réexécution des inférences DeBERTa et HHEM depuis les poids seuls n’est pas incluse. Les décisions issues des CSV sont reproductibles. |
| Code et dépôt · notebooks exécutés, contenu à versionner | Partiel | **Satisfait localement.** Quatre notebooks avec sorties. Contrôle du format, des erreurs, des fichiers exclus et des motifs de secrets. Les données brutes, environnements et poids restent hors Git. Les CSV d’analyse incluent des extraits annotés. |
| Code et dépôt · historique, accès et remise · ensemble code 2 points | À vérifier | **Partiel.** Les contributions existantes de A et B ont été conservées. Les changements de C et de finalisation restent locaux. L’historique de contributions régulières et l’accès de l’enseignante ne se déduisent pas des fichiers locaux. |
| Présentation et démonstration · 5 points | Démonstration disponible | **Partiel.** Interface et entrées inédites testées. Slides, vidéo et répétition sur la machine de soutenance restent à valider. |
| Questions individuelles · 3 points | Non vérifiable | **À préparer.** Chaque membre doit pouvoir expliquer le code, la calibration et les limites des trois parties. |

## Contrôles techniques

- Les trois notebooks individuels conservent leurs auteurs. Les fichiers A et B sont inchangés. Le notebook C a été réexécuté et ses dernières cellules disposent de sorties. L’étude unifiée contient 39 cellules, dont 18 de code, et trois figures.
- Une répétition indépendante dans une copie sans CSV préparé a enchaîné A, B, C et l’étude unifiée depuis quatre noyaux vierges. Les JSONL, les scores neuronaux et les poids en cache étaient disponibles. Les douze tests ont réussi.
- Aucun recouvrement exact des questions ou des blocs complets normalisés n’a été observé. Quatre passages individuels se répètent entre lots, deux entre entraînement et validation et deux entre entraînement et test. Les questions de test 15112 et 15317 regroupent douze réponses. Sans ces réponses et sans modifier les seuils, le F1 positif de LettuceDetect atteint 0,6412 et celui de HHEM 0,5614. Retirer séparément les 26 refus partagés ne change ni l’un ni l’autre. On ne peut pas exclure des recouvrements sémantiques ni l’exposition des poids préentraînés aux données.
- Les douze tests vérifient les identifiants, les textes de contrôle, le découpage des passages, les scores incomplets ou invalides, les exports, les seuils dans un ordre de lignes inversé, les indicateurs, les références historiques, l’appariement du benchmark et les notebooks. Les données artificielles de test ne participent pas aux résultats scientifiques.
- Les [900 décisions de C](predictions/pred_lettuce.csv) concordent avec la référence historique. Le F1 positif atteint 0,6477 et le F1 macro 0,7810. Les contrôles construits donnent 7 accords sur 10. Les temps historiques restent distincts des nouvelles mesures.
- Les 300 décisions affichées par l’onglet comparatif ont été rapprochées des CSV. Le second onglet présente les verdicts de neuf méthodes et d’une référence constante pour chacun des 30 exemples.

### Démonstration sur du texte inédit

Question 12137, trois passages du corpus, réponses rédigées pour le test de l’application et absentes des réponses QA. Les catégories attendues reposent sur la lecture de ces passages. Elles ne constituent pas une extension des annotations du test.

| Cas | Réponse | Score | Décision |
|---|---|---:|---|
| Fidèle | Bake the pollock for about 15 minutes. | 0,727 | Fausse alerte sur la durée pourtant indiquée |
| Contradiction | Bake the pollock for about 45 minutes. | 0,985 | Alerte attendue |
| Information sans appui | Serve the pollock with a lemon and garlic sauce. | 0,999 | Alerte attendue |

## Fichiers et validation personnelle

| Ensemble | Éléments ajoutés ou complétés |
|---|---|
| Étude | `notebooks/Projet_NLP_RAGTruth.ipynb`, `notebooks/partie_C.ipynb` |
| Préparation et analyse | `src/exploration.py`, `src/benchmark.py`, `src/bilan.py`, `src/modeles.py`, `src/evaluation.py`, `src/comparaison.py`, `src/partie_c/` |
| Démonstration et tests | `main.py`, `app/verification.py`, `tests/test_partie_c.py`, `tests/test_comparaison.py`, `tests/test_etude.py` |
| Rapports | `reports/resultats.csv`, `evaluation_detaillee.csv`, `par_type.csv`, `figures/f1_par_methode.png`, `benchmark/`, `partie_c/`, `scores/scores_lettuce.csv`, `predictions/pred_lettuce.csv` |
| Installation et sources | `README.md`, `requirements.txt`, `environment-windows.yml`, `.gitignore`, `.env.example` |

Depuis la racine, dans Anaconda PowerShell Prompt avec les ressources déjà en cache, la séquence suivante vérifie les sorties et ouvre le notebook.

```powershell
conda activate rag-fhaleina
$env:HF_HUB_OFFLINE = "1"
python -m pip check
python -m unittest discover -s tests -v
python -m notebook notebooks/Projet_NLP_RAGTruth.ipynb
```

Dans un autre terminal activé, lancer `python main.py`. Le [README](../README.md) détaille les commandes de régénération des résultats et les téléchargements pour une nouvelle installation.

## Points à confirmer avec l’équipe

1. **Effectif et accord pédagogique.** Le sujet mentionne quatre membres dans l’introduction et trois dans la section sur l’historique Git. Les travaux nomment trois auteurs. Confirmer l’accord de Marion Schaeffer sur l’effectif et sur le sujet. Vérifier l’envoi des noms, du descriptif, du corpus et du lien du dépôt, initialement demandé pour le 4 décembre 2026.
2. **Accès et échéance.** Vérifier que Marion Schaeffer peut ouvrir le dépôt, y compris les notebooks exécutés. Confirmer la date exacte de fin décembre. Le dernier commit précédant la date limite est pris en compte. Publier uniquement après validation de l’équipe, avec les contributions réelles.
3. **Support.** Rapprocher les diapositives du tableau final et de la numérotation des onze sections. La version consultée mentionne une régression en diapositive 7 et une mesure CPU historique sur AMD en diapositive 10. Identifier les deux campagnes séparément. Ajouter le PDF final au dépôt au plus tard après la soutenance.
4. **Démonstration.** Tester les poids en cache sur l’ordinateur prévu, contrôler les deux onglets et vérifier ou refaire la vidéo de secours avec la version finale. Une vidéo existante ne garantit pas qu’elle corresponde à cette interface.
5. **Soutenance de janvier 2027.** Répartir les dix minutes de présentation entre tous les membres, prévoir cinq minutes de démonstration puis cinq minutes de questions individuelles. Répéter notamment le cas du refus partagé et celui de la fausse alerte sur les 15 minutes.
