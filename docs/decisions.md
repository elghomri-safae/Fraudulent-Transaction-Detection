# Décisions techniques - partie stockage (membre E)

## D1. Environnement : Cloudera QuickStart CDH 5.13 (et non docker-compose)
La feuille de route prévoyait un docker-compose. Nous utilisons la VM Cloudera QuickStart :
Hadoop 2.6.0, Hive 1.1.0, Spark 1.6.0, HBase 1.2.0, Java 1.7, Python 2.6.6, sur une VM à
3,8 Go de RAM et 1 CPU. Conséquence : Python 2.6 (pas de PyYAML), donc `config.py` remplace
`config.yaml` ; Spark 1.6 (pas de SparkSession) donc HiveContext.

## D2. Metastore : un seul catalogue, MySQL
Spark sans `hive-site.xml` crée un metastore Derby local (`metastore_db`), invisible de Beeline.
Décision : copier `/etc/hive/conf/hive-site.xml` dans `/etc/spark/conf/` et déclarer les tables
dans le metastore officiel (`infra/register_tables.hql`) en tables externes, afin de ne jamais
risquer les fichiers HDFS. `metastore_db` est conservé mais ignoré par Git.

## D3. Formats : Avro, ORC, Parquet, compression Snappy, sans partitionnement
Les trois tables sont créées par `CREATE TABLE ... AS SELECT` depuis `fraud.transactions_clean`.
L'écriture passe par Hive (beeline) car Spark 1.6 n'écrit pas en Avro nativement. Le temps
d'écriture inclut donc la connexion beeline et le démarrage d'un job MapReduce, identiques pour
les trois formats ; il est présenté comme indicatif (1 seul essai, 1 CPU).
Contrôle d'intégrité avant chaque benchmark : même nombre de lignes et même somme de `amount`
que la table propre.

## D4. Protocole de benchmark : 1 chauffe + 3 mesures
Valeurs de `config.py` (`warmup_runs=1`, `measured_runs=3`), plus légères que les 5 mesures de la
feuille de route initiale, à cause de la lenteur de la VM. Le cache Spark est vidé avant chaque
exécution. Une tentative de vidage du cache disque est faite via sudo ; son effet n'a pas été
vérifié, nous ne le revendiquons donc pas. Spark est lancé en `local[1]` (un seul cœur).

## D5. Clé de ligne HBase : transaction_id sur 9 chiffres, sans sel
Clé = transaction_id rempli de zéros (`000012345`). HBase trie les clés comme du texte : sans
remplissage, la clé 10 passerait avant 2 et la lecture d'un intervalle serait fausse. Le salage
(`id % 10`) de la feuille de route initiale est écarté : il répartit les écritures sur plusieurs
serveurs (inutile avec un seul RegionServer) et empêche la lecture d'un intervalle contigu.
Une famille de colonnes `d`, `VERSIONS => 1`, sans compression (non comparable à Snappy : à noter).

## D6. Chargement HBase par table Hive liée
Une table Hive externe `fraud.tx_hbase` (HBaseStorageHandler) est alimentée par
`INSERT OVERWRITE ... SELECT`. Hive écrit les valeurs sous forme de texte dans HBase, ce qui
contribue à sa taille (445 Mo contre 63 Mo en Parquet).

## D7. Mesure Parquet contre HBase
- Lecture par clé : HBase via l'interface REST (port 8070 sur Cloudera), Parquet via une requête
  Spark par clé. Parquet est mesuré sur 200 lectures (un job Spark par lecture), HBase sur 1 000 ;
  la moyenne et le p95 sont des valeurs par lecture, donc comparables.
- Intervalle de 10 000 clés : HBase via le shell (`scan` avec LIMIT, temps de démarrage du shell
  soustrait) ; Parquet via un filtre Spark. Limite : le shell affiche environ 320 000 cellules,
  ce qui pénalise HBase. Le résultat décrit "HBase lu via le shell", pas la vitesse du client natif.
- Agrégation par heure : Hive sur les deux stockages (Spark 1.6 ne lit pas la table HBase sans
  configuration supplémentaire). Une mesure Spark sur Parquet est ajoutée à titre indicatif.

## D8. Graphiques sur le PC
Python 2.6 n'a pas matplotlib : les figures sont produites sur le PC à partir de
`results/benchmark_results.csv` (export de `fraud.benchmark_results`). Échelle logarithmique là
où les écarts dépassent un facteur 30.
