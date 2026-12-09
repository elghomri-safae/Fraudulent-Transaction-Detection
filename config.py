# -*- coding: utf-8 -*-
# =============================================================
# config.py - Projet 14 : Detection de fraude (binome A + E)
# Remplace config.yaml (le module yaml n'existe pas sous Python 2.6).
# Compatible Python 2.6 / Spark 1.6 (VM Cloudera QuickStart).
# Fichier partage sur GitHub : ne modifier qu'avec l'accord des deux.
# Chaque script fait :  from config import CFG
# =============================================================

CFG = {
    "project": {
        "name": "fraud_detection",
        "dataset": "creditcard",            # Credit Card Fraud (Kaggle)
    },

    # ---------- Chemins ----------
    "paths": {
        "local_csv": "/home/cloudera/data/creditcard.csv",   # meme chemin chez les deux
        "hdfs_raw": "/user/cloudera/fraud/raw",              # dossier HDFS du CSV brut
        "hdfs_formats": "/user/cloudera/fraud/formats",      # avro/, orc/, parquet/ (E)
        "models": "/user/cloudera/fraud/models",             # modeles Spark ML (A)
        "results_local": "results",                          # CSV de resultats exportes
    },

    # ---------- Base et tables Hive ----------
    "hive": {
        "database": "fraud",
        "tables": {
            "raw": "fraud.transactions_raw",                 # etape commune
            "clean": "fraud.transactions_clean",             # etape commune
            "avro": "fraud.tx_avro",                         # E
            "orc": "fraud.tx_orc",                           # E
            "parquet": "fraud.tx_parquet",                   # E
            "hbase_mapped": "fraud.tx_hbase",                # E : table Hive reliee a HBase
            "benchmark_results": "fraud.benchmark_results",  # E
            "model_metrics": "fraud.fraud_model_metrics",    # A
        },
    },

    # ---------- HBase (E) ----------
    "hbase": {
        "table": "fraud_tx",
        "column_family": "d",
        "row_key": "transaction_id",
    },

    # ---------- Spark ----------
    "spark": {
        "app_name": "fraud_project",
        "shuffle_partitions": "8",     # meme valeur chez les deux
        "driver_memory": "2g",
        "executor_memory": "2g",
    },

    # ---------- Reproductibilite ----------
    "seed": 42,

    # ---------- Nettoyage (etape commune) ----------
    "cleaning": {
        "drop_duplicates": True,       # decision commune : supprimer les doublons exacts
    },

    # ---------- Colonnes ----------
    "columns": {
        "id": "transaction_id",
        "label": "label",
        "pca": ["v%d" % i for i in range(1, 29)],     # v1 ... v28
        "extra": ["time_s", "amount", "hour_of_day"],
    },

    # ---------- Decoupage train / test (A) ----------
    # Par hachage crc32 de transaction_id : identique sur toutes les machines
    "split": {
        "method": "crc32",
        "train_pct": 80,
    },

    # ---------- Reequilibrage (A) ----------
    "balancing": {
        "strategies": ["none", "undersampling"],
        "undersampling_keep_pct": 5,   # % des legitimes gardees dans le train
    },

    # ---------- Modeles Spark ML (A) ----------
    "models": ["logistic_regression", "random_forest", "gbt"],
    "main_metric": "areaUnderPR",      # metrique de selection (jamais l'accuracy)

    # ---------- Benchmarks (E) ----------
    "benchmark": {
        "warmup_runs": 1,
        "measured_runs": 3,
        "compression": "snappy",
        "formats": ["avro", "orc", "parquet"],
        "queries": ["count", "filter_fraud", "agg_by_hour"],
        "hbase_random_reads": 1000,
        "hbase_range_size": 10000,
    },
}


def feature_columns():
    """Liste des colonnes utilisees comme variables par les modeles."""
    return CFG["columns"]["pca"] + CFG["columns"]["extra"]
