# -*- coding: utf-8 -*-
# =============================================================
# scripts/a2_split.py - Partie A, tache A2 : decoupage des donnees
# Decoupe fraud.transactions_clean en 3 jeux, par hachage crc32
# de transaction_id (resultat identique sur toutes les machines) :
#   train      : 70 %  -> apprendre les poids
#   validation : 10 %  -> choisir les reglages (regParam, arbres...)
#   test       : 20 %  -> mesure finale, utilise UNE SEULE FOIS
# Cree 3 tables Hive (Parquet) et un resume a comparer avec E.
#
# Compatible Python 2.6 / Spark 1.6 (VM Cloudera QuickStart).
# Lancement, depuis la racine du depot :
#     spark-submit --driver-memory 2g scripts/a2_split.py
# =============================================================
from __future__ import print_function

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from config import CFG

from pyspark import SparkContext, SparkConf
from pyspark.sql import HiveContext
from pyspark.sql import functions as F

T = CFG["hive"]["tables"]
ID = CFG["columns"]["id"]

# Pourcentages : train + validation = train_pct (80 dans config.py), test = le reste
TRAIN_VAL_PCT = CFG["split"]["train_pct"]            # 80
VAL_PCT = CFG["split"].get("val_pct", 10)            # 10 (optionnel dans config.py)
TRAIN_PCT = TRAIN_VAL_PCT - VAL_PCT                  # 70

TABLE_TRAIN = T.get("train", "fraud.tx_train")
TABLE_VAL = T.get("val", "fraud.tx_val")
TABLE_TEST = T.get("test", "fraud.tx_test")


def log(msg):
    print("[a2_split] " + msg)


conf = SparkConf().setAppName(CFG["spark"]["app_name"] + "_a2_split")
sc = SparkContext(conf=conf)
sc.setLogLevel("WARN")
sqlContext = HiveContext(sc)
sqlContext.setConf("spark.sql.shuffle.partitions", CFG["spark"]["shuffle_partitions"])

df = sqlContext.table(T["clean"])
cols = df.columns                                    # colonnes d'origine, sans 'bucket'

# -------------------------------------------------------------
# 1. Numero de seau 0..99 pour chaque transaction
#    crc32 donne toujours le meme nombre pour le meme transaction_id
# -------------------------------------------------------------
df_b = df.withColumn("bucket", F.crc32(F.col(ID).cast("string")) % 100)
sqlContext.registerDataFrameAsTable(df_b, "tx_bucketed")

splits = [
    ("train", TABLE_TRAIN, "bucket < {0}".format(TRAIN_PCT)),
    ("validation", TABLE_VAL, "bucket >= {0} AND bucket < {1}".format(TRAIN_PCT, TRAIN_VAL_PCT)),
    ("test", TABLE_TEST, "bucket >= {0}".format(TRAIN_VAL_PCT)),
]

# -------------------------------------------------------------
# 2. Creation des 3 tables Hive (Parquet)
# -------------------------------------------------------------
col_list = ", ".join(cols)
for name, table, cond in splits:
    sqlContext.sql("DROP TABLE IF EXISTS {0}".format(table))
    sqlContext.sql("""
        CREATE TABLE {table} STORED AS PARQUET AS
        SELECT {cols} FROM tx_bucketed WHERE {cond}
    """.format(table=table, cols=col_list, cond=cond))
    log("Table creee : {0} ({1})".format(table, cond))

# -------------------------------------------------------------
# 3. Verifications
# -------------------------------------------------------------
n_all = df.count()
f_all = df.filter("label = 1").count()

summary = ["total_rows={0}".format(n_all),
           "total_fraud={0}".format(f_all),
           "total_fraud_pct={0:.4f}".format(100.0 * f_all / n_all)]
n_sum = 0
f_sum = 0
log("===== Decoupage (doit etre identique chez A et E) =====")
log("{0:<11} {1:>8} {2:>7} {3:>9} {4:>10}".format("jeu", "lignes", "part %", "fraudes", "fraudes %"))
for name, table, cond in splits:
    t = sqlContext.table(table)
    n = t.count()
    f = t.filter("label = 1").count()
    n_sum += n
    f_sum += f
    log("{0:<11} {1:>8} {2:>7.2f} {3:>9} {4:>10.4f}".format(
        name, n, 100.0 * n / n_all, f, 100.0 * f / n if n else 0.0))
    summary.append("{0}_rows={1}".format(name, n))
    summary.append("{0}_fraud={1}".format(name, f))
    summary.append("{0}_fraud_pct={1:.4f}".format(name, 100.0 * f / n if n else 0.0))

# Aucune ligne perdue ni en double entre les 3 jeux
ok = (n_sum == n_all) and (f_sum == f_all)
summary.append("check_no_loss_no_overlap={0}".format("OK" if ok else "ERREUR"))
if ok:
    log("Verification : les 3 jeux couvrent toutes les lignes, sans doublon ni perte.")
else:
    log("ERREUR : la somme des 3 jeux ({0} lignes, {1} fraudes) differe du total ({2}, {3}) !".format(
        n_sum, f_sum, n_all, f_all))

out_dir = os.path.join(ROOT, CFG["paths"]["results_local"])
if not os.path.exists(out_dir):
    os.makedirs(out_dir)
out = open(os.path.join(out_dir, "a2_split_summary.txt"), "w")
out.write("\n".join(summary) + "\n")
out.close()
log("Resume enregistre dans results/a2_split_summary.txt")
sc.stop()
