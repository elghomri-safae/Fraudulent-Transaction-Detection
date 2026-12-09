# -*- coding: utf-8 -*-
# =============================================================
# scripts/01_ingest_clean.py - Etape commune (A + E)
# 1. Copie le CSV dans HDFS
# 2. Cree la table Hive brute  fraud.transactions_raw
# 3. Nettoie et cree           fraud.transactions_clean (Parquet)
# 4. Affiche et enregistre un resume a comparer entre les deux machines
#
# Compatible Python 2.6 / Spark 1.6 (VM Cloudera QuickStart).
# Lancement, depuis la racine du depot :
#     spark-submit --driver-memory 2g scripts/01_ingest_clean.py
# =============================================================
from __future__ import print_function

import os
import sys
import subprocess

# --- Acces a config.py (a la racine du depot) ---
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from config import CFG

from pyspark import SparkContext, SparkConf
from pyspark.sql import HiveContext
from pyspark.sql.types import StructType, StructField, LongType

P = CFG["paths"]
T = CFG["hive"]["tables"]
PCA = CFG["columns"]["pca"]          # v1 ... v28


def log(msg):
    print("[01_ingest_clean] " + msg)


# -------------------------------------------------------------
# 1. CSV local -> HDFS
# -------------------------------------------------------------
local_csv = P["local_csv"]
if not os.path.exists(local_csv):
    sys.exit("CSV introuvable : {0} (verifier paths.local_csv dans config.py)".format(local_csv))

f = open(local_csv)
csv_rows = sum(1 for _ in f) - 1      # sans la ligne d'en-tete
f.close()
log("Lignes dans le CSV (sans en-tete) : {0}".format(csv_rows))

log("Copie du CSV vers HDFS : {0}".format(P["hdfs_raw"]))
subprocess.check_call(["hdfs", "dfs", "-mkdir", "-p", P["hdfs_raw"]])
subprocess.check_call(["hdfs", "dfs", "-put", "-f", local_csv, P["hdfs_raw"]])

# -------------------------------------------------------------
# 2. Contexte Spark + Hive
# -------------------------------------------------------------
conf = SparkConf().setAppName(CFG["spark"]["app_name"] + "_01_ingest_clean")
sc = SparkContext(conf=conf)
sc.setLogLevel("WARN")
sqlContext = HiveContext(sc)
sqlContext.setConf("spark.sql.shuffle.partitions", CFG["spark"]["shuffle_partitions"])

db = CFG["hive"]["database"]
sqlContext.sql("CREATE DATABASE IF NOT EXISTS {0}".format(db))

# -------------------------------------------------------------
# 3. Table brute (externe, lit directement le CSV dans HDFS)
#    La colonne Class est entre guillemets dans le CSV : lue en STRING.
#    La ligne d'en-tete donne des NULL en DOUBLE : elle est filtree ensuite.
# -------------------------------------------------------------
pca_ddl = ", ".join(["{0} DOUBLE".format(c) for c in PCA])
sqlContext.sql("DROP TABLE IF EXISTS {0}".format(T["raw"]))
sqlContext.sql("""
    CREATE EXTERNAL TABLE {table} (
        time_s DOUBLE, {pca}, amount DOUBLE, class_raw STRING
    )
    ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
    STORED AS TEXTFILE
    LOCATION '{location}'
    TBLPROPERTIES ('skip.header.line.count'='1')
""".format(table=T["raw"], pca=pca_ddl, location=P["hdfs_raw"]))

raw = sqlContext.sql("SELECT * FROM {0} WHERE time_s IS NOT NULL".format(T["raw"]))
raw_rows = raw.count()
log("Lignes dans {0} : {1}".format(T["raw"], raw_rows))
if raw_rows != csv_rows:
    log("ATTENTION : le nombre de lignes Hive differe du CSV !")

# -------------------------------------------------------------
# 4. Nettoyage
# -------------------------------------------------------------
pca_sel = ", ".join(PCA)
sqlContext.registerDataFrameAsTable(raw, "tx_raw_tmp")
clean = sqlContext.sql("""
    SELECT time_s, {pca}, amount,
           CAST(floor(time_s / 3600) % 24 AS INT)               AS hour_of_day,
           CAST(regexp_replace(class_raw, '"', '') AS INT)      AS label
    FROM tx_raw_tmp
""".format(pca=pca_sel))

# Lignes incompletes (aucune attendue dans ce dataset)
before_na = clean.count()
clean = clean.dropna()
na_removed = before_na - clean.count()
log("Lignes incompletes supprimees : {0}".format(na_removed))

# Doublons exacts
dup_removed = 0
if CFG["cleaning"]["drop_duplicates"]:
    before_dup = clean.count()
    clean = clean.dropDuplicates()
    dup_removed = before_dup - clean.count()
log("Doublons supprimes : {0}".format(dup_removed))

# -------------------------------------------------------------
# 5. transaction_id deterministe (identique sur les deux machines)
#    Tri sur toutes les colonnes, puis numerotation 1, 2, 3...
# -------------------------------------------------------------
sort_cols = ["time_s", "amount"] + PCA + ["label"]
ordered = clean.orderBy(*sort_cols)
schema = StructType([StructField("transaction_id", LongType(), False)] + ordered.schema.fields)
with_id = ordered.rdd.zipWithIndex().map(lambda pair: (pair[1] + 1,) + tuple(pair[0]))
clean_id = sqlContext.createDataFrame(with_id, schema)

# -------------------------------------------------------------
# 6. Ecriture de la table nettoyee (Parquet, lisible par Hive)
# -------------------------------------------------------------
sqlContext.registerDataFrameAsTable(clean_id, "tx_clean_tmp")
sqlContext.sql("DROP TABLE IF EXISTS {0}".format(T["clean"]))
sqlContext.sql("""
    CREATE TABLE {table} STORED AS PARQUET AS
    SELECT transaction_id, time_s, {pca}, amount, hour_of_day, label
    FROM tx_clean_tmp
""".format(table=T["clean"], pca=pca_sel))

# -------------------------------------------------------------
# 7. Verifications et resume (a comparer entre A et E)
# -------------------------------------------------------------
final = sqlContext.table(T["clean"])
n = final.count()
n_fraud = final.filter("label = 1").count()
id_min_max = final.selectExpr("min(transaction_id)", "max(transaction_id)").collect()[0]
amount_sum = final.selectExpr("round(sum(amount), 2)").collect()[0][0]

summary = [
    "csv_rows={0}".format(csv_rows),
    "raw_rows={0}".format(raw_rows),
    "na_removed={0}".format(na_removed),
    "duplicates_removed={0}".format(dup_removed),
    "clean_rows={0}".format(n),
    "fraud_rows={0}".format(n_fraud),
    "fraud_pct={0:.4f}".format(100.0 * n_fraud / n),
    "transaction_id_min={0}".format(id_min_max[0]),
    "transaction_id_max={0}".format(id_min_max[1]),
    "amount_sum={0}".format(amount_sum),
]
log("===== RESUME (doit etre identique chez A et E) =====")
for line in summary:
    log(line)

out_dir = os.path.join(ROOT, P["results_local"])
if not os.path.exists(out_dir):
    os.makedirs(out_dir)
out = open(os.path.join(out_dir, "01_ingest_clean_summary.txt"), "w")
out.write("\n".join(summary) + "\n")
out.close()
log("Resume enregistre dans results/01_ingest_clean_summary.txt")

final.select("transaction_id", "time_s", "amount", "hour_of_day", "label").show(5)
sc.stop()
