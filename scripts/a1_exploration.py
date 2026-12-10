# -*- coding: utf-8 -*-
# =============================================================
# scripts/a1_exploration.py - Partie A, tache A1 : exploration
# Lit fraud.transactions_clean et calcule :
#   1. le desequilibre des classes
#   2. les statistiques de amount, fraudes vs normales
#   3. les fraudes par heure (hour_of_day)
#   4. les variables V qui separent le mieux fraudes et normales
# Les resultats (petits) sont exportes en CSV dans results/
# pour faire les graphiques sur le PC.
#
# Compatible Python 2.6 / Spark 1.6 (VM Cloudera QuickStart).
# Lancement, depuis la racine du depot :
#     spark-submit --driver-memory 2g scripts/a1_exploration.py
# =============================================================
from __future__ import print_function

import os
import sys
import csv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from config import CFG

from pyspark import SparkContext, SparkConf
from pyspark.sql import HiveContext
from pyspark.sql import functions as F

T = CFG["hive"]["tables"]
PCA = CFG["columns"]["pca"]
OUT = os.path.join(ROOT, CFG["paths"]["results_local"])
if not os.path.exists(OUT):
    os.makedirs(OUT)


def log(msg):
    print("[a1_exploration] " + msg)


def save_csv(name, header, rows):
    path = os.path.join(OUT, name)
    f = open(path, "wb")
    w = csv.writer(f)
    w.writerow(header)
    for r in rows:
        w.writerow(list(r))
    f.close()
    log("Export : results/" + name)


conf = SparkConf().setAppName(CFG["spark"]["app_name"] + "_a1_exploration")
sc = SparkContext(conf=conf)
sc.setLogLevel("WARN")
sqlContext = HiveContext(sc)
sqlContext.setConf("spark.sql.shuffle.partitions", CFG["spark"]["shuffle_partitions"])

df = sqlContext.table(T["clean"]).cache()
sqlContext.registerDataFrameAsTable(df, "tx")

# -------------------------------------------------------------
# 1. Desequilibre des classes
# -------------------------------------------------------------
n = df.count()
n_fraud = df.filter("label = 1").count()
log("===== 1. Desequilibre des classes =====")
log("Transactions : {0}".format(n))
log("Fraudes      : {0} ({1:.4f} %)".format(n_fraud, 100.0 * n_fraud / n))
log("Normales     : {0} ({1:.4f} %)".format(n - n_fraud, 100.0 * (n - n_fraud) / n))
log("Un modele qui dit toujours 'normale' aurait {0:.2f} % d'accuracy : "
    "c'est pourquoi on n'utilise pas l'accuracy.".format(100.0 * (n - n_fraud) / n))
save_csv("a1_classes.csv", ["label", "count", "pct"],
         [(0, n - n_fraud, round(100.0 * (n - n_fraud) / n, 4)),
          (1, n_fraud, round(100.0 * n_fraud / n, 4))])

# -------------------------------------------------------------
# 2. Statistiques de amount : fraudes vs normales
# -------------------------------------------------------------
log("===== 2. Montant (amount) : fraudes vs normales =====")
amount_stats = sqlContext.sql("""
    SELECT label,
           count(*)                                   AS n,
           round(avg(amount), 2)                      AS mean,
           round(stddev_samp(amount), 2)              AS std,
           round(min(amount), 2)                      AS min,
           percentile_approx(amount, 0.25)            AS q25,
           percentile_approx(amount, 0.5)             AS median,
           percentile_approx(amount, 0.75)            AS q75,
           round(max(amount), 2)                      AS max,
           sum(CASE WHEN amount = 0 THEN 1 ELSE 0 END) AS n_zero
    FROM tx
    GROUP BY label
    ORDER BY label
""")
amount_stats.show()
save_csv("a1_amount_stats.csv",
         ["label", "n", "mean", "std", "min", "q25", "median", "q75", "max", "n_zero"],
         amount_stats.collect())

# Repartition des montants par tranche (pour un histogramme sur le PC)
amount_bins = sqlContext.sql("""
    SELECT CASE
             WHEN amount = 0      THEN '0'
             WHEN amount <= 1     THEN '0-1'
             WHEN amount <= 10    THEN '1-10'
             WHEN amount <= 50    THEN '10-50'
             WHEN amount <= 100   THEN '50-100'
             WHEN amount <= 500   THEN '100-500'
             WHEN amount <= 1000  THEN '500-1000'
             ELSE '>1000'
           END AS amount_bin,
           sum(CASE WHEN label = 0 THEN 1 ELSE 0 END) AS n_normal,
           sum(CASE WHEN label = 1 THEN 1 ELSE 0 END) AS n_fraud
    FROM tx
    GROUP BY CASE
             WHEN amount = 0      THEN '0'
             WHEN amount <= 1     THEN '0-1'
             WHEN amount <= 10    THEN '1-10'
             WHEN amount <= 50    THEN '10-50'
             WHEN amount <= 100   THEN '50-100'
             WHEN amount <= 500   THEN '100-500'
             WHEN amount <= 1000  THEN '500-1000'
             ELSE '>1000'
           END
""")
bins_rows = amount_bins.collect()
order = ["0", "0-1", "1-10", "10-50", "50-100", "100-500", "500-1000", ">1000"]
bins_rows = sorted(bins_rows, key=lambda r: order.index(r[0]))
save_csv("a1_amount_bins.csv", ["amount_bin", "n_normal", "n_fraud"], bins_rows)

# -------------------------------------------------------------
# 3. Fraudes par heure
# -------------------------------------------------------------
log("===== 3. Fraudes par heure de la journee =====")
by_hour = sqlContext.sql("""
    SELECT hour_of_day,
           count(*)                                   AS n_total,
           sum(label)                                 AS n_fraud,
           round(100.0 * sum(label) / count(*), 4)    AS fraud_rate_pct
    FROM tx
    GROUP BY hour_of_day
    ORDER BY hour_of_day
""")
by_hour.show(24)
save_csv("a1_fraud_by_hour.csv", ["hour_of_day", "n_total", "n_fraud", "fraud_rate_pct"],
         by_hour.collect())

# -------------------------------------------------------------
# 4. Variables V qui separent le mieux les deux classes
#    Score = |moyenne(fraudes) - moyenne(normales)| / ecart-type global
# -------------------------------------------------------------
log("===== 4. Variables les plus discriminantes =====")
exprs = []
for c in PCA + ["amount", "time_s"]:
    exprs.append(F.avg(F.when(F.col("label") == 1, F.col(c))).alias(c + "__f"))
    exprs.append(F.avg(F.when(F.col("label") == 0, F.col(c))).alias(c + "__n"))
    exprs.append(F.stddev(F.col(c)).alias(c + "__sd"))
row = df.agg(*exprs).collect()[0].asDict()

scores = []
for c in PCA + ["amount", "time_s"]:
    mf, mn, sd = row[c + "__f"], row[c + "__n"], row[c + "__sd"]
    score = abs(mf - mn) / sd if sd else 0.0
    scores.append((c, round(mf, 4), round(mn, 4), round(sd, 4), round(score, 4)))
scores = sorted(scores, key=lambda s: s[4], reverse=True)

log("Top 10 (score = ecart des moyennes / ecart-type) :")
for s in scores[:10]:
    log("  {0:<8} fraudes={1:>9}  normales={2:>9}  score={3}".format(s[0], s[1], s[2], s[4]))
save_csv("a1_feature_separation.csv",
         ["feature", "mean_fraud", "mean_normal", "std_all", "separation_score"], scores)

log("Termine. Les fichiers a1_*.csv sont dans results/ (visibles sur le PC via le dossier partage).")
sc.stop()
