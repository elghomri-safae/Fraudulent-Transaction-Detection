# Rapport - partie stockage (parties 2, 3, 5 et 6)

## 2. Architecture et choix techniques
Pipeline : CSV (HDFS) -> `fraud.transactions_raw` (table externe) -> `fraud.transactions_clean`
(Parquet) -> `fraud.tx_avro`, `tx_orc`, `tx_parquet` (formats comparés) et table HBase `fraud_tx`
(clé transaction_id). Hive fournit la couche SQL ; son catalogue (metastore) est stocké dans MySQL ;
les données restent dans HDFS. Les choix détaillés sont dans `docs/decisions.md` (D1 à D8).

## 3. Installation et configuration
Voir `docs/installation.md` : versions, ordre d'exécution et problèmes rencontrés (dont le metastore
Derby/MySQL et le blocage de HBase faute de mémoire).

## 5. Comparaison Avro / ORC / Parquet
**Objectif.** Savoir quel format de fichier convient à des requêtes analytiques sur 283 726 transactions.
**Méthode.** Mêmes données écrites en trois formats (Snappy), taille mesurée sur HDFS, trois requêtes
(`count`, filtre `label = 1`, agrégation par heure), 1 chauffe + 3 mesures, cache Spark vidé.
**Résultats** (source : `fraud.benchmark_results`, figures 1 et 2).
| Format | Taille (Mo) | Écriture (s) | count (s) | filter_fraud (s) | agg_by_hour (s) |
|---|---|---|---|---|---|
| Avro | 72,77 | 108,1 | 17,37 | 16,95 | 18,86 |
| ORC | 62,39 | 90,4 | 3,17 | 0,74 | 2,04 |
| Parquet | 63,26 | 96,4 | 0,50 | 0,52 | 1,99 |

**Interprétation.** ORC et Parquet, stockés par colonnes, sont nettement plus rapides qu'Avro, stocké
par lignes : une requête qui ne lit que `label` ou `hour_of_day` doit, avec Avro, lire toutes les
colonnes. Une partie de l'écart tient probablement au lecteur Avro de Spark 1.6, moins optimisé : le
résultat décrit Avro lu par Spark 1.6, pas Avro en soi. ORC et Parquet sont proches (taille à 1,4 %),
la différence est trop faible pour trancher avec 3 mesures. Les temps d'écriture (1 essai, dominés par
le démarrage d'un job Hive sur 1 CPU) sont indicatifs. Les colonnes `v1` à `v28` sont des décimaux
quasi aléatoires qui se compressent mal, ce qui peut expliquer l'écart de taille modeste (hypothèse).
Conclusion : Parquet ou ORC pour l'analyse, Avro pour l'échange de données.

## 6. Comparaison Parquet / HBase
**Objectif.** Comparer un format analytique et une base clé-valeur sur trois usages.
**Méthode.** Table HBase `fraud_tx` (clé = transaction_id sur 9 chiffres), 1 000 lectures par clé
aléatoires côté HBase et 200 côté Parquet, lecture de 10 000 clés consécutives, agrégation par heure
via Hive des deux côtés. 1 chauffe + 3 mesures.
**Résultats** (source : `fraud.benchmark_results`, figure 3).
| Opération | HBase | Parquet |
|---|---|---|
| Taille sur HDFS (Mo) | 445,04 | 63,26 |
| Insertion / écriture (s) | 534,6 | 96,4 |
| Lecture par clé, moyenne (s) | 0,011 | 1,444 |
| Lecture par clé, p95 (s) | 0,021 | 1,845 |
| Intervalle de 10 000 clés (s) | 124,1 | 4,28 |
| Agrégation par heure, Hive (s) | 233,1 | 108,6 |

**Interprétation.** HBase est environ 130 fois plus rapide pour retrouver une transaction par sa clé :
il va directement à la ligne, alors que Parquet doit lancer un job Spark. Pour tout ce qui lit beaucoup
de lignes (intervalle, agrégation), Parquet gagne. HBase occupe environ 7 fois plus de place : chaque
valeur y est stockée avec sa clé, sa famille et son horodatage, 32 fois par transaction, en texte et
sans compression. Réserves : l'intervalle HBase est mesuré via le shell, qui doit afficher environ
320 000 cellules, ce qui le pénalise ; la lecture par clé Parquet inclut le coût d'un job Spark ; il y a
peu de mesures (3 par opération) et une dispersion visible. Les deux stockages sont complémentaires :
HBase pour l'accès ponctuel (consulter une transaction), Parquet pour l'analyse de masse.
