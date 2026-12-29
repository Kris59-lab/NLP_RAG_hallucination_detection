# Détecter les hallucinations dans les réponses d’un RAG

**[Lire l’étude complète exécutée](notebooks/Projet_NLP_RAGTruth.ipynb)** · [Mesures par classe](reports/evaluation_detaillee.csv) · [Erreurs par type](reports/par_type.csv) · [Mesures CPU](reports/benchmark/cpu.csv) · [Audit de conformité](reports/conformite.md)

Nous étudions la **fidélité aux passages fournis** sur RAGTruth QA en anglais. Le système reçoit une question, trois passages et une réponse existante. Il signale les réponses à relire et surligne les segments suspects. Une réponse est positive si les annotateurs ont marqué au moins un segment sans appui ou contradictoire. Le projet évalue la classification binaire par réponse.

**Résultats sur le test commun.** Sur 900 réponses, LettuceDetect retrouve 114 des 160 réponses annotées et produit 78 fausses alertes. Son F1 positif atteint 0,648 et son F1 macro 0,781. Il signale 8 des 26 contradictions manifestes. Le [tableau comparatif](reports/resultats.csv) et le [graphique des F1](reports/figures/f1_par_methode.png) rassemblent les neuf méthodes et la référence « Toujours halluciné ».

Les [scores de C](reports/scores/scores_lettuce.csv) proviennent du recalcul local. Les 900 décisions concordent avec les [scores historiques du groupe](reports/partie_c/reference_historique.csv). Les confiances diffèrent au maximum de 0,0000138. Voir le [bilan de validation](reports/partie_c/validation.md).

## Protocole et choix du détecteur

RAGTruth comprend 17 790 réponses. Nous conservons les 5 934 réponses à 989 questions de MS MARCO, avec trois passages et six générateurs par question. Les humains ont délimité et typé les segments problématiques. La classe 0 signifie « aucun segment annoté ». La classe 1 signale au moins une annotation. Nous évaluons la fidélité aux sources, sans évaluer un moteur de recherche, la pertinence de la réponse ni la justesse des bornes d’extraits.

| Lot | Questions | Réponses | Classe 1 | Part positive |
|---|---:|---:|---:|---:|
| Entraînement | 672 | 4 032 | 1 233 | 30,6 % |
| Validation | 167 | 1 002 | 331 | 33,0 % |
| Test officiel | 150 | 900 | 160 | 17,8 % |

La validation provient de l’entraînement officiel, par question (graine 42). Aucun identifiant de source, aucune question ni aucun bloc complet de passages normalisé ne traverse les lots. Une formule de refus et quatre passages individuels se répètent entre lots. Deux de ces passages concernent le test. En écartant les 12 réponses correspondantes à seuil fixe, le F1 positif de LettuceDetect passe de 0,6477 à 0,6412. Le passage de 33,0 % à 17,8 % de positifs fragilise le transfert des seuils.

| Approche | Hypothèse et compromis |
|---|---|
| Toujours halluciné, longueur | Mesurer le prix du rappel maximal et l’effet de la verbosité. |
| ROUGE-1, ROUGE-L | La précision lexicale repère des ajouts mais peut manquer une négation. |
| chrF, chrF en précision | Comparer les caractères et isoler le poids donné au rappel dans le réglage par défaut. |
| BERTScore | La proximité contextuelle tolère les reformulations sans garantir l’implication. |
| DeBERTa-MNLI, HHEM | Comparer la phrase la moins soutenue par son meilleur passage à un verdict global. |
| LettuceDetect | Localiser les extraits à vérifier et convertir la confiance maximale en alerte. |

Le F1 positif équilibre les omissions et les relectures inutiles. Le F1 macro donne le même poids aux deux classes. Avec 56 fausses alertes de moins que HHEM mais trois vrais positifs de moins, LettuceDetect gagne 0,0784 de F1 positif. L’intervalle à 95 % du gain va de 0,0310 à 0,1268 par bootstrap apparié sur les questions (5 000 tirages, graine 42). Le tableau initial conserve le bootstrap par réponse (1 000 tirages, graine 0). HHEM conserve la meilleure ROC-AUC. La spécialisation de LettuceDetect sur RAGTruth peut favoriser sa performance. Son indépendance vis-à-vis du test n’est pas établie.

**Aucun entraînement supplémentaire n’est nécessaire.** Les poids sont préentraînés. La validation maximise le F1 positif de chaque score de A et B. Le seuil 0,50 de LettuceDetect est fixé avant l’évaluation pour éviter une calibration sur des exemples potentiellement vus. Sur CPU, les mesures locales donnent environ 1,08 s en médiane et 570,7 Mio de paramètres pour LettuceDetect contre 3,2 ms et aucun poids appris pour ROUGE-1. Le coût de calcul et les omissions sur les contradictions limitent son emploi à l’aide à la relecture.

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
├── notebooks/     # étude unifiée et trois contributions individuelles
├── src/           # code partagé : préparation des données et évaluation
├── app/           # démonstration
├── main.py        # lancement de la démonstration
├── tests/         # contrôles hors ligne
└── reports/       # figures, scores, prédictions et tableau de résultats
```

## Reproduire les résultats

Toutes les commandes se lancent depuis la racine du dépôt. Les versions de [requirements.txt](requirements.txt) sont celles de l’environnement testé sous Python 3.13.18. Sur une plateforme disposant des distributions compatibles, utiliser un environnement Python 3.13 isolé avec Tkinter.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Les sorties sont enregistrées dans les quatre notebooks. Pour une simple lecture, aucun téléchargement n’est requis.

#### Environnement testé sous Windows avec une carte NVIDIA

Le fichier [environment-windows.yml](environment-windows.yml) décrit l’environnement Conda utilisé pour la [validation de la partie C](reports/partie_c/validation.md). Cette configuration utilise les bibliothèques natives d’Anaconda et CUDA 12.9. Dans Anaconda PowerShell Prompt, lancer la première commande uniquement pour créer un nouvel environnement.

```powershell
conda env create -f environment-windows.yml
conda activate rag-fhaleina
python -m ipykernel install --sys-prefix --name rag-fhaleina --display-name "Python (RAG Fhaleina)"
python -m src.donnees
python -m src.modeles
python -m notebook --notebook-dir=notebooks
```

Ouvrir `Projet_NLP_RAGTruth.ipynb`, choisir le noyau de cet environnement et exécuter toutes les cellules dans l’ordre. Le notebook unifié ne dépend d’aucune variable d’une autre session. Pour la démonstration, lancer `python main.py` dans un second terminal avec le même environnement activé. Aucun jeton ni compte de service n’est requis.

### 1. Télécharger et explorer les données

```bash
python -m src.donnees
jupyter notebook notebooks/partie_A.ipynb
```

Le premier module télécharge [source_info.jsonl](https://raw.githubusercontent.com/ParticleMedia/RAGTruth/c103204b9ce28d6bbad859304bf30de72b8ed8fe/dataset/source_info.jsonl) et [response.jsonl](https://raw.githubusercontent.com/ParticleMedia/RAGTruth/c103204b9ce28d6bbad859304bf30de72b8ed8fe/dataset/response.jsonl) dans `data/raw/`, puis contrôle leurs empreintes SHA-256. En cas d’accès réseau restreint, enregistrer les deux fichiers depuis ces liens dans ce même répertoire. La copie de la [licence du corpus](data/LICENSE_RAGTruth.txt) accompagne le projet.

Le [notebook de Paul](notebooks/partie_A.ipynb) contient l’exploration, les métriques ROUGE, chrF et BERTScore, et leurs résultats.

### 2. Vérifier les réponses par inférence

Le [notebook de Kristale](notebooks/partie_B.ipynb) reprend les données et le protocole de la partie A. Il compare DeBERTa-MNLI et HHEM à ROUGE-1, puis examine les contradictions, les ajouts sans appui et 30 réponses relues.

```bash
jupyter notebook notebooks/partie_B.ipynb
```

Les scores de fidélité de l’expérience sont fournis dans `reports/scores/scores_mnli.csv` et `scores_hhem.csv`. Le notebook recalcule les seuils sur la validation et les prédictions sur le test. Les dix contrôles NLI, les commentaires de relecture et l’essai sur la réponse 15104 proviennent des mesures enregistrées du projet et figurent dans `reports/partie_b/`.

### 3. Évaluer les méthodes

```bash
python -m src.evaluation
python -m src.bilan
```

Chaque méthode fournit un fichier `reports/scores/scores_<methode>.csv` avec deux colonnes, `id` et `score`. Le seuil est choisi sur la validation pour A et B et fixé à 0,50 pour C. Le F1 est mesuré sur le test. Cette commande régénère `reports/resultats.csv`, les prédictions dans `reports/predictions/` et le graphique `reports/figures/f1_par_methode.png`.

`src.bilan` contrôle l’alignement et produit `evaluation_detaillee.csv` et `par_type.csv` dans `reports/`. Les colonnes VN, FP, FN et VP correspondent aux deux lignes de la matrice de confusion. Les seuils non arrondis sont accompagnés du sens de l’inégalité. Les AUC et la précision moyenne sont calculées sur les scores de suspicion continus.

### 4. Partie C : détection de segments avec LettuceDetect

Le [notebook de la partie C](notebooks/partie_C.ipynb) distingue les observations du notebook original et les mesures recalculées. Le tableau historique de temps et de mémoire reste consultable. La campagne locale a son propre [script](src/benchmark.py) et ses propres identifiants de test. L’échantillon exact de la campagne historique est inconnu.

Les scores et segments fournis permettent de lire les résultats. Pour refaire l’inférence et actualiser les rapports, exécuter les commandes suivantes. Le notebook et la démonstration utilisent les mêmes identifiants de test.

```bash
python -m src.modeles
python -m src.partie_c.scores
python -m src.evaluation
python -m src.bilan
python -m src.benchmark
jupyter notebook notebooks/partie_C.ipynb
```

La première inférence peut télécharger le modèle anglais `KRLabsOrg/lettucedect-base-modernbert-en-v1`. Pour une exécution hors ligne, placer les deux fichiers vérifiés dans `data/raw/` et utiliser des poids déjà en cache ou un répertoire local. Dans PowerShell, définir `$env:HF_HUB_OFFLINE = "1"` et, si nécessaire, `$env:LETTUCE_MODEL` avec le chemin du répertoire des poids avant de lancer les commandes.

Le calcul écrit `reports/scores/scores_lettuce.csv` pour la validation et le test, ainsi que `reports/partie_c/segments_lettuce.csv`. Le score vaut la confiance maximale des segments, ou zéro en leur absence. L’évaluation utilise uniquement le test. Les annotations humaines proviennent de `data/raw/response.jsonl`. Une annotation indisponible est distinguée d’une liste vide.

Les dix contrôles de C sont activés par défaut. Les textes et les classes attendues proviennent de B. La comparaison des contradictions s’appuie sur `reports/partie_b/lecture_26_conflits.csv`. Le benchmark utilise 24 réponses identiques tirées avec la graine 42, un processus par méthode et quatre fils CPU au maximum. Le détail des temps, tailles et mémoires est conservé dans `reports/benchmark/`.

Les scripts et le notebook unifié utilisent les scores enregistrés pour BERTScore, DeBERTa et HHEM. Le notebook A contient le calcul BERTScore si le CSV manque. La partie B documente l’agrégation des scores, sans script de régénération intégrale des inférences. Pour préparer les fichiers de modèles facultatifs, `python -m src.modeles --modeles bertscore mnli hhem flan` télécharge les ressources de référence. Cette commande seule ne recalcule aucun score et n’exécute pas de code distant.

### Démonstration et vérifications

`python main.py` ouvre deux onglets avec Tkinter.

- **Vérifier un texte** applique LettuceDetect à une question, des passages à raison d’un par ligne et une réponse en anglais. Le modèle surligne les extraits à relire. La fonction `verifier_texte` de la section C4 permet aussi d’essayer le modèle dans Jupyter.
- **Comparer A, B et C** affiche les métriques du test et les décisions déjà calculées. Sélectionner l’un des 30 cas relus par Kristale pour comparer les alertes et l’annotation humaine. Le cas 15104 sur le nettoyage des bijoux figure aussi dans les notebooks B et C. Cet onglet fonctionne sans charger le modèle.

`python -m unittest discover -s tests -v` vérifie hors ligne les identifiants, les métriques communes, les contrôles de B et les formats d’export. Avec le corpus préparé, les tests recalculent également les décisions des neuf méthodes à partir des scores. Les tests de format utilisent des entrées artificielles en mémoire ou dans un répertoire temporaire.

## Sources et contributions

- **Données.** Niu et al., [RAGTruth, ACL 2024](https://aclanthology.org/2024.acl-long.585/), notamment les sections 3.1 à 3.4, [dépôt et révision](https://github.com/ParticleMedia/RAGTruth/tree/c103204b9ce28d6bbad859304bf30de72b8ed8fe), [licence conservée](data/LICENSE_RAGTruth.txt) et [MS MARCO](https://microsoft.github.io/msmarco/).
- **Métriques et modèles.** [ROUGE de Google Research](https://github.com/google-research/google-research/tree/master/rouge), [SacreBLEU et chrF](https://github.com/mjpost/sacrebleu), [BERTScore](https://github.com/Tiiiger/bert_score) avec [RoBERTa-large](https://huggingface.co/FacebookAI/roberta-large), [DeBERTa-large-MNLI](https://huggingface.co/microsoft/deberta-large-mnli), [HHEM-2.1-Open](https://huggingface.co/vectara/hallucination_evaluation_model) et [FLAN-T5-base](https://huggingface.co/google/flan-t5-base), [LettuceDetect](https://github.com/KRLabsOrg/LettuceDetect) et [poids ModernBERT anglais](https://huggingface.co/KRLabsOrg/lettucedect-base-modernbert-en-v1). Les révisions de téléchargement figurent dans [src/modeles.py](src/modeles.py).
- **Calcul.** [Python et Tkinter](https://docs.python.org/3/library/tkinter.html), [NumPy](https://numpy.org/), [pandas](https://pandas.pydata.org/), [scikit-learn](https://scikit-learn.org/), [Matplotlib](https://matplotlib.org/), [langid.py](https://github.com/saffsd/langid.py), [psutil](https://psutil.readthedocs.io/), [PyTorch](https://pytorch.org/), [Transformers](https://github.com/huggingface/transformers), [Hub](https://github.com/huggingface/huggingface_hub), [Tokenizers](https://github.com/huggingface/tokenizers) et [Safetensors](https://github.com/huggingface/safetensors).
- **Exécution.** [Conda](https://docs.conda.io/), [Jupyter Notebook](https://jupyter-notebook.readthedocs.io/), [IPython](https://ipython.org/), [ipykernel](https://ipykernel.readthedocs.io/), [ipywidgets](https://ipywidgets.readthedocs.io/), [nbclient](https://nbclient.readthedocs.io/) et [nbformat](https://nbformat.readthedocs.io/).
- **Travaux du groupe.** [A](notebooks/partie_A.ipynb), [B](notebooks/partie_B.ipynb) et [C](notebooks/partie_C.ipynb) sont attribués ci-dessus. L’archive antérieure du groupe `Projet_NLP.ipynb` fournit les quatre questions de contrôle, les références des modèles et la série historique de LettuceDetect. Les variantes d’architecture présentes seulement dans cette archive sont exclues du classement. Un assistant IA a aidé à l’intégration, à la rédaction et aux vérifications. Les résultats proviennent des calculs et fichiers identifiés dans l’étude.
