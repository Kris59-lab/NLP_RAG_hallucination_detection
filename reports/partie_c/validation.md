# Validation locale de LettuceDetect

Le 29 décembre 2026, les poids anglais de LettuceDetect ont été chargés depuis le cache après vérification de leur empreinte. Les deux fichiers RAGTruth ont passé les contrôles de `data/telecharger.py`. Le modèle reçoit la question et les trois passages séparés. Le score est la confiance maximale des segments, avec un seuil fixe de 0,50.

## Comparaison avec le notebook historique

| Mesure | Expérience d’origine | Recalcul local |
|---|---:|---:|
| Contrôles corrects | 7/10 | 7/10 |
| Vrais positifs | 114 | 114 |
| Faux positifs | 78 | 78 |
| Faux négatifs | 46 | 46 |
| Vrais négatifs | 662 | 662 |
| Précision | 0,594 | 0,59375 |
| Rappel | 0,7125 | 0,7125 |
| F1 positif | 0,648 | 0,64773 |
| F1 macro | 0,781 | 0,78105 |
| Contradictions détectées | 8/26 | 8/26 |

Les résultats agrégés concordent aux arrondis près. Les trois erreurs sur les contrôles, les tableaux par générateur et les extraits des réponses 15104, 12219 et 12137 concordent aussi. Les contrôles finaux reprennent les couples de B et les questions du notebook antérieur du groupe. Les quatre formulations sont conservées dans [controle.py](../../src/partie_c/controle.py).

La [référence historique](reference_historique.csv) contient les 900 scores de test extraits du bloc de mesures de `Projet_NLP.ipynb` du groupe. L’empreinte SHA-256 du notebook source est `8bd30a43b60ac7c47d58454789184d8c5c7b65371fed2b76df0d33bef489d4ef`. Le bloc compressé a été contrôlé avant lecture (SHA-256 `dcfd8adc4d5084ef5081b9edbc8b79d9751e32bde55f1160e27e81d2396179bb`). Les confiances diffèrent au maximum de 0,0000138 entre la référence et les scores locaux. Les 900 décisions concordent au seuil 0,50. Pour BERTScore, les deux séries diffèrent au maximum de 0,0249992. Le tableau final conserve les scores du dépôt de Paul. Les séries MNLI et HHEM concordent à la précision numérique près.

## Vérifications effectuées

- Le premier calcul porte sur les 1 002 réponses de validation et les 900 réponses de test. Seul le test intervient dans les métriques ci-dessus. L’intervalle bootstrap à 95 % du F1 positif est de 0,5855 à 0,7062 avec l’évaluateur de A.
- Une seconde inférence dans un autre processus sur les 900 réponses de test a donné exactement les mêmes scores, décisions et segments. Les dix décisions de contrôle sont identiques entre les deux exécutions locales.
- Les trois notebooks ont été exécutés dans des noyaux distincts avec les sorties précédentes effacées et les contrôles de C activés. Les scores BERTScore, DeBERTa-MNLI et HHEM proviennent des CSV du projet. Les décisions et métriques des huit méthodes de A et B ont été vérifiées par rapport aux rapports existants.
- L’interface Tkinter a été contrôlée avec trois entrées sur les horaires et le Wi-Fi de la bibliothèque, puis trois réponses nouvelles à la question 12137. Les surlignages sont visibles. Les 30 cas de B et les 300 décisions affichées concordent avec les CSV.
- La [nouvelle mesure CPU](../benchmark/cpu.csv) utilise les mêmes 24 réponses pour six méthodes, un processus indépendant par méthode et quatre fils au maximum. Sur Intel Core i5-13450HX, LettuceDetect demande 1 082,1 ms en médiane et 1 570,7 ms au 95ᵉ percentile. Les paramètres occupent 570,7 Mio et le RSS final du processus atteint 1 143,7 Mio. La mesure historique de 784,4 ms a été réalisée sur une autre machine. Les six mesures locales ne permettent pas de comparer directement les temps de HHEM, MNLI ou BERTScore. La précision des limites de segments reste à mesurer.

## Reproduction

Python 3.13.18, PyTorch 2.15.0, CUDA 12.9, RTX 5050 Laptop, Transformers 4.57.6 et LettuceDetect 0.2.3. Le modèle `KRLabsOrg/lettucedect-base-modernbert-en-v1` est fixé à la révision `bbd77832f52f9bd87546a3924c032467921f5c34`. L’empreinte SHA-256 de `model.safetensors` est `bbd64cc0ce5886bcb35a595622851f8b79bc2ece3284d254a7f08b32817a266e`.

Suivre le [README](../../README.md) pour régénérer les [scores](../scores/scores_lettuce.csv), les [segments](segments_lettuce.csv), les [prédictions](../predictions/pred_lettuce.csv) et les [contrôles](controles_lettuce.csv). La référence historique reste séparée.
