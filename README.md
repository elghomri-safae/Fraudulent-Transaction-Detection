# Détection de fraude dans les transactions financières

Mini-projet 14 — Architecture et Infrastructure Big Data, ENSA El Jadida.

**Réalisé par :** Ikhlasse Amine et EL GHOMRI Safae.

## Présentation du projet

Dans ce projet, nous avons utilisé un jeu de données de transactions par carte bancaire pour étudier la détection des fraudes. Le nombre de transactions frauduleuses étant très faible par rapport au nombre de transactions légitimes, il ne suffit pas d'obtenir une bonne accuracy.

Nous avons travaillé sur deux volets. Le premier consiste à comparer plusieurs solutions de stockage (Avro, ORC, Parquet et HBase). Le second consiste à entraîner et comparer des modèles de classification avec Spark ML, puis à utiliser les résultats dans une interface Streamlit.

## Jeu de données

Nous utilisons le dataset [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) disponible sur Kaggle. Il contient des transactions effectuées sur deux jours en 2013.

Chaque transaction contient le montant (`Amount`), le temps écoulé (`Time`), 28 variables anonymisées (`V1` à `V28`) et la classe réelle (`Class`).

- Classe 0 : transaction légitime.
- Classe 1 : transaction frauduleuse.

| | Nombre de transactions |
|---|---:|
| Données initiales | 284 807 |
| Doublons supprimés | 1 081 |
| Données après nettoyage | 283 726 |
| Fraudes après nettoyage | 473 |

Les fraudes représentent environ 0,17 % des données nettoyées. Un modèle qui prédit toujours la classe légitime pourrait donc atteindre une accuracy de 99,83 % sans détecter une seule fraude.

## Architecture du projet

Le fichier CSV est déposé dans HDFS et accessible depuis Hive. Spark SQL nettoie les données et construit la table `fraud.transactions_clean`. Cette table est ensuite utilisée pour la comparaison des stockages et pour le Machine Learning.

```mermaid
flowchart TD
    A[creditcard.csv] --> B[HDFS et Hive]
    B --> C[Spark SQL : nettoyage]
    C --> D[transactions_clean]
    D --> E[Avro, ORC, Parquet et HBase]
    D --> F[Découpage train / validation / test]
    F --> G[Spark ML]
    G --> H[Évaluation des modèles]
    G --> I[Random Forest : prédiction par lots]
    J[Nouveau lot CSV] --> I
    E --> K[Résultats de stockage]
    H --> L[Résultats ML]
    I --> M[Scores et alertes]
    K --> N[Hive et exports CSV / JSON]
    L --> N
    M --> N
    N --> O[Interface Streamlit]
```

Les traitements Big Data sont exécutés dans la VM Cloudera. Le dépôt Git est géré depuis Windows et partagé avec la VM. L'interface Streamlit s'exécute sur Windows et lit les fichiers du dossier `results/`.

## Environnement utilisé

| Composant | Version / rôle |
|---|---|
| Cloudera QuickStart | CDH 5.13 |
| Hadoop / HDFS | 2.6 |
| Hive | 1.1 |
| HBase | 1.2 |
| Apache Spark | 1.6 |
| Python dans la VM | 2.6 |
| Python sur Windows | 3 |
| Streamlit | Interface de consultation des résultats |

Les paramètres communs (chemins, tables Hive, graine, découpage et sous-échantillonnage) sont regroupés dans `config.py`.

## Organisation du dépôt

```text
Fraudulent-Transaction-Detection/
├── app/
│   ├── streamlit_app.py
│   └── requirements.txt
├── docs/
├── infra/
├── results/
│   └── figures/
├── scripts/
│   ├── 01_ingest_clean.py
│   ├── 03_convert_formats.py
│   ├── 04_bench_formats.py
│   ├── 05_load_hbase.py
│   ├── 06_bench_parquet_hbase.py
│   ├── 07_plots_benchmarks.py
│   ├── a1_exploration.py
│   ├── a2_split.py
│   ├── a3_baseline.py
│   ├── a4_models.py
│   ├── a5_final_test.py
│   ├── a6_export_predictions.py
│   ├── a7_export_lr_model.py
│   └── a8_score_new.py
├── utils/
│   └── storage_common.py
└── config.py
```

## Installation et exécution

### Préparer les données

Cloner le dépôt sur l'ordinateur hôte :

```bash
git clone https://github.com/elghomri-safae/Fraudulent-Transaction-Detection.git
cd Fraudulent-Transaction-Detection
```

Télécharger le fichier `creditcard.csv` depuis Kaggle et le placer à l'emplacement indiqué dans `config.py`. Le dataset brut n'est pas nécessaire pour consulter les résultats déjà exportés dans Streamlit.

Dans la VM, vérifier que HDFS, YARN, Hive et les services HBase sont démarrés. Spark et Beeline doivent utiliser le même metastore Hive. Pour le benchmark HBase, le service REST doit répondre sur le port 8070 :

```bash
curl http://localhost:8070/version
```

Ouvrir le dépôt partagé dans la VM (adapter le chemin si nécessaire) :

```bash
cd /mnt/hgfs/Fraudulent-Transaction-Detection
```

Pour générer la table nettoyée lors d'une première installation :

```bash
spark-submit --driver-memory 2g scripts/01_ingest_clean.py
```

On peut vérifier les tables depuis Beeline :

```bash
beeline -u jdbc:hive2://localhost:10000 -n cloudera --silent=true -e "SHOW TABLES IN fraud;"
```

Pour les détails de configuration, consulter la documentation dans `docs/`.

### Volet stockage

À partir de la table nettoyée, nous créons les trois tables Hive (Avro, ORC et Parquet) et une table HBase. Nous mesurons ensuite le temps d'écriture, la taille des données et les temps de lecture.

Commandes à lancer dans la VM, dans cet ordre :

```bash
python scripts/03_convert_formats.py
spark-submit --master 'local[*]' --driver-memory 2g scripts/04_bench_formats.py
python scripts/05_load_hbase.py
spark-submit --master 'local[1]' --driver-memory 1g scripts/06_bench_parquet_hbase.py
```

Sur Windows, le script suivant génère les graphiques à partir du CSV des mesures :

```cmd
py -m pip install matplotlib
py scripts\07_plots_benchmarks.py
```

Les résultats sont conservés dans la table `fraud.benchmark_results` et le fichier `results/benchmark_results.csv`. Nous réalisons une exécution de chauffe puis trois mesures pour les requêtes. Les écritures sont mesurées une fois.

Attention : les scripts de conversion et de chargement recréent leurs tables cibles. Sauvegarder les résultats existants avant de relancer des benchmarks et vérifier qu'une même mesure n'apparaît pas deux fois dans le CSV.

### Volet Machine Learning

Les données nettoyées sont réparties avec un hachage CRC32 de l'identifiant de transaction. Cela permet de reproduire le même découpage lorsque les identifiants et la configuration restent identiques.

| Ensemble | Part prévue | Transactions | Fraudes |
|---|---:|---:|---:|
| Entraînement | 70 % | 198 582 | 334 |
| Validation | 10 % | 28 549 | 53 |
| Test | 20 % | 56 595 | 86 |

Nous utilisons 31 variables : les 28 composantes PCA, le montant, le temps écoulé et l'intervalle horaire calculé à partir de ce temps. Le pipeline Spark ML regroupe les variables avec `VectorAssembler`, les met à l'échelle avec `StandardScaler`, puis entraîne le modèle.

Trois modèles sont comparés : régression logistique, Random Forest et Gradient Boosted Trees (GBT). Pour chaque modèle, nous testons les données d'origine et une version sous-échantillonnée. Le sous-échantillonnage conserve toutes les fraudes et environ 5 % des transactions légitimes de l'ensemble d'entraînement. La validation et le test ne sont pas rééquilibrés.

Dans la VM :

```bash
spark-submit --driver-memory 2g scripts/a1_exploration.py
spark-submit --driver-memory 2g scripts/a2_split.py
spark-submit --driver-memory 2g scripts/a3_baseline.py
spark-submit --driver-memory 2g scripts/a4_models.py
spark-submit --driver-memory 2g scripts/a5_final_test.py
spark-submit --driver-memory 2g scripts/a6_export_predictions.py
spark-submit --driver-memory 2g scripts/a7_export_lr_model.py
```

| Script | Rôle |
|---|---|
| A1 | Analyse des classes, des montants et des variables |
| A2 | Création des ensembles train, validation et test |
| A3 | Régression logistique de référence, choix de la régularisation |
| A4 | Comparaison des configurations et choix du modèle |
| A5 | Réentraînement sur train + validation, évaluation sur le test |
| A6 | Export des scores individuels pour l'interface |
| A7 | Export des paramètres de la régression logistique en JSON |
| A8 | Prédiction sur un nouveau lot et enregistrement des alertes |

Le script A2 recrée les tables de découpage. Il n'est pas nécessaire de relancer l'entraînement si les données et les résultats existants sont déjà disponibles.

## Résultats

### Comparaison des stockages

Les mesures ci-dessous ont été réalisées le 15 décembre 2026 sur la VM d'Ikhlasse Amine. Les durées sont en secondes et correspondent aux moyennes des trois mesures pour les lectures. Les temps peuvent varier d'une VM à l'autre.

| Format | Taille (Mo) | Écriture (s) | Comptage (s) | Filtre fraude (s) | Agrégation (s) |
|---|---:|---:|---:|---:|---:|
| Avro | 72,77 | 29,868 | 3,761 | 3,874 | 4,202 |
| ORC | 62,39 | 22,235 | 0,421 | 0,162 | 0,496 |
| Parquet | 63,26 | 23,737 | 0,175 | 0,147 | 0,381 |

Parquet est le plus rapide pour les trois requêtes testées. ORC offre lui aussi de bonnes performances et occupe légèrement moins d'espace.

| Opération | Parquet | HBase |
|---|---:|---:|
| Lecture par clé (moyenne) | 310 ms | 3 ms |
| Lecture d'un intervalle de 10 000 clés | 0,466 s | 21,464 s |
| Agrégation par heure avec Hive | 24,556 s | 36,231 s |

Nous retenons donc Parquet pour les traitements analytiques et HBase pour les accès directs par identifiant. Ces conclusions concernent notre environnement et notre protocole de mesure, pas tous les usages possibles de ces technologies.

### Comparaison des modèles

| Modèle | Rééquilibrage | F1 validation | F1 test |
|---|---|---:|---:|
| Régression logistique | Aucun | 66,7 % | 79,7 % |
| Régression logistique | Sous-échantillonnage | 70,4 % | 62,8 % |
| Random Forest | Aucun | 82,5 % | 86,8 % |
| Random Forest | Sous-échantillonnage | **85,7 %** | 82,3 % |
| GBT | Aucun | 81,2 % | 79,5 % |
| GBT | Sous-échantillonnage | 72,4 % | 58,9 % |

Nous retenons Random Forest avec 50 arbres, une profondeur maximale de 8 et le sous-échantillonnage, car cette configuration obtient le meilleur F1-score sur la validation. Même si Random Forest sans rééquilibrage obtient un meilleur F1 sur le test, nous conservons le choix fait avant l'évaluation finale.

Sur le test, le modèle retenu obtient une précision de 80,9 %, un rappel de 83,7 % et un F1-score de 82,3 %. Il détecte 72 fraudes sur 86, en manque 14 et génère 17 fausses alertes, au seuil de 0,5.

## Démonstration : traitement d'un nouveau lot

Le script A8 permet de simuler l'arrivée de transactions. Il réentraîne le modèle Random Forest retenu sur le train et la validation sous-échantillonnés, dépose le lot dans HDFS, calcule un score par transaction et enregistre les alertes dans Hive.

```bash
spark-submit --driver-memory 2g scripts/a8_score_new.py --demo
```

Le mode démonstration sélectionne 30 transactions issues du test (20 légitimes et 10 frauduleuses). Pour utiliser un autre fichier CSV, fournir son chemin en argument à la place de l'option `--demo`. Il doit contenir les colonnes `Time`, `V1` à `V28` et `Amount`. La colonne `Class` est facultative.

Une alerte est générée si le score atteint 0,5. Les résultats sont ajoutés à `fraud.new_predictions` et exportés dans `results/a8_new_predictions.csv`.

## Interface Streamlit

Depuis le PC Windows, installer les dépendances puis lancer l'application depuis la racine du dépôt :

```cmd
py -m pip install -r app\requirements.txt
py -m streamlit run app\streamlit_app.py
```

L'interface permet de consulter l'état des données, les graphiques exploratoires, les performances des modèles et les benchmarks de stockage. Elle permet aussi de modifier le seuil de décision, d'examiner une transaction et de consulter les alertes du dernier lot.

La saisie manuelle d'une transaction utilise les paramètres exportés de la régression logistique (A7), sans exécuter Spark sur le PC. Le traitement par lots (A8), lui, s'effectue avec Random Forest dans la VM. Après sous-échantillonnage, un score de fraude n'est pas forcément une probabilité calibrée sur la proportion réelle de fraudes.

## Limites et pistes d'amélioration

Notre environnement utilise une version ancienne de Spark et des ressources limitées. Le jeu de données est également très déséquilibré. Le modèle Random Forest est réentraîné à chaque traitement de lot au lieu d'être chargé depuis un modèle sauvegardé.

Nous pourrions améliorer le projet en utilisant une version plus récente de Spark, en calibrant les scores et en évaluant les modèles sur davantage de données. Une autre perspective serait de passer d'un traitement par lots à un traitement en temps réel avec Kafka et Spark Streaming, puis de stocker les alertes dans HBase.

## Répartition du travail

- **EL GHOMRI Safae :** conversion des formats, mesures de stockage et comparaison avec HBase.
- **Ikhlasse Amine :** exploration des données, découpage, modèles Spark ML, prédictions et interface Streamlit.
- **Travail commun :** configuration de l'environnement, ingestion et nettoyage, intégration du dépôt et démonstration.
