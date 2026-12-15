# Fiche d'installation - partie stockage

## Environnement
| Composant | Version |
|---|---|
| Distribution | Cloudera QuickStart VM, CDH 5.13.0 |
| Hadoop | 2.6.0-cdh5.13.0 |
| Hive | 1.1.0-cdh5.13.0 |
| Spark | 1.6.0 |
| HBase | 1.2.0-cdh5.13.0 |
| Java / Python | 1.7.0_67 / 2.6.6 (fournis par la VM, ne pas les mettre à jour) |
| Ressources de la VM | 3,8 Go de RAM, 1 CPU, 54 Go de disque HDFS |

## Préparation (une seule fois)
1. Copier le dépôt dans la VM (dossier partagé VMware) et le CSV vers `/home/cloudera/data/creditcard.csv`.
2. Donner à Spark la configuration Hive : `sudo cp /etc/hive/conf/hive-site.xml /etc/spark/conf/hive-site.xml`
3. Vérifier les services : HDFS, `hive-metastore`, `hive-server2`, `mysqld`, ZooKeeper.

## Ordre d'exécution (depuis la racine du dépôt)
| Étape | Commande | HBase |
|---|---|---|
| Étape commune | `spark-submit --driver-memory 2g scripts/01_ingest_clean.py` | arrêté |
| Déclaration des tables | `beeline -u jdbc:hive2://localhost:10000 -f infra/register_tables.hql` | arrêté |
| E1 formats | `python scripts/03_convert_formats.py` | arrêté |
| E2 benchmark formats | `spark-submit --master local[1] --driver-memory 1g scripts/04_bench_formats.py` | arrêté |
| E3 chargement HBase | `python scripts/05_load_hbase.py` | démarré (master, regionserver, rest) |
| E4 Parquet contre HBase | `spark-submit --master local[1] --driver-memory 1g scripts/06_bench_parquet_hbase.py` | démarré |
| E5 graphiques (PC) | `python scripts/07_plots_benchmarks.py benchmark_results.csv` | - |

Démarrage de HBase, dans cet ordre, avec une pause entre chaque :
`sudo service hbase-master start`, `hbase-regionserver start`, puis `hbase-rest start`.
Ne pas lancer d'autres programmes pendant les benchmarks (1 CPU, peu de RAM).

## Problèmes rencontrés (symptôme, cause, solution)
| # | Symptôme | Cause | Solution |
|---|---|---|---|
| 1 | `ImportError: No module named yaml` | Python 2.6 sans PyYAML, pas de pip | `config.py` à la place de `config.yaml` |
| 2 | `hbase shell` affiche l'aide ; services « not running » | HBase non démarré (pas de démarrage automatique) | Démarrer master puis regionserver ; vérifier avec `status` |
| 3 | `Database does not exist: fraud` dans Beeline alors que les fichiers sont dans HDFS ; dossier `metastore_db` dans le projet | Spark sans `hive-site.xml` crée un metastore Derby local, distinct du metastore MySQL utilisé par Beeline | Copier `hive-site.xml` dans `/etc/spark/conf/` ; déclarer les tables externes (`infra/register_tables.hql`) |
| 4 | `ImportError: No module named pyspark` avec `python -c` | PYTHONPATH non défini pour `python` | Lancer les scripts Spark avec `spark-submit` |
| 5 | Chaque requête Hive prend 1 à 2 minutes | 1 CPU, un job MapReduce par requête | Limite de la VM ; temps d'écriture présentés comme indicatifs |
| 6 | Spark 1.6 n'écrit pas en Avro | Pas de connecteur Avro natif | Écriture des trois formats via Hive (beeline) |
| 7 | `Connection refused` sur le port 8080 | Le REST de HBase écoute sur 8070 sur Cloudera | `REST_PORT = 8070` dans le script 06 |
| 8 | Requêtes REST sans réponse (timeout), journal `RpcRetryingCaller: Call exception, tries=15` ; `hbase shell` affiche l'aide | HBase ne répond plus (RAM saturée par les autres services) | Arrêter HBase, arrêter les services inutiles (Oozie, Solr, Hue...), redémarrer master puis regionserver, vérifier avec `status` et un `get`, puis démarrer le REST |
| 9 | `AttributeError: 'module' object has no attribute 'save_resu'` | Fichier tronqué au copier-coller : les mesures n'étaient pas enregistrées | Corriger la ligne ; le script écrit désormais une copie `results/06_rows_backup.tsv` avant Hive |
