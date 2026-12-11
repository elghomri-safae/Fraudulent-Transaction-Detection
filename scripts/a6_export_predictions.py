# -*- coding: utf-8 -*-
# =============================================================
# scripts/a6_export_predictions.py - Partie A : export pour l'interface
# Reentraine les 3 modeles qui donnent une probabilite (memes reglages
# que a5_final_test.py) sur train + validation, puis exporte pour CHAQUE
# transaction du test : quelques variables + la probabilite de fraude
# donnee par chaque modele.
#   -> results/a6_test_predictions.csv  (lu par l'application Streamlit)
#
# Compatible Python 2.6 / Spark 1.6 (VM Cloudera QuickStart).
# Lancement, depuis la racine du depot :
#     spark-submit --driver-memory 2g scripts/a6_export_predictions.py 2>&1 | grep "\[a6_export\]"
# =============================================================
from __future__ import print_function

import os
import sys
import csv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from config import CFG, feature_columns

from pyspark import SparkContext, SparkConf
from pyspark.sql import HiveContext
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler, StringIndexer
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier

T = CFG["hive"]["tables"]
TABLE_TRAIN = T.get("train", "fraud.tx_train")
TABLE_VAL = T.get("val", "fraud.tx_val")
TABLE_TEST = T.get("test", "fraud.tx_test")
TABLE_METRICS = T["model_metrics"]
FEATURES = feature_columns()
SEED = CFG["seed"]
KEEP_PCT = CFG["balancing"]["undersampling_keep_pct"]
RF_PARAMS = {"numTrees": 50, "maxDepth": 8}
SHOWN_COLS = ["transaction_id", "label", "amount", "hour_of_day", "time_s",
              "v4", "v10", "v12", "v14", "v17"]
OUT = os.path.join(ROOT, CFG["paths"]["results_local"])
if not os.path.exists(OUT):
    os.makedirs(OUT)


def log(msg):
    print("[a6_export] " + msg)


conf = SparkConf().setAppName(CFG["spark"]["app_name"] + "_a6_export")
sc = SparkContext(conf=conf)
sc.setLogLevel("WARN")
sqlContext = HiveContext(sc)
sqlContext.setConf("spark.sql.shuffle.partitions", CFG["spark"]["shuffle_partitions"])


def load(table):
    return sqlContext.table(table).withColumn("label", F.col("label").cast("double"))

train_full = load(TABLE_TRAIN).unionAll(load(TABLE_VAL)).cache()
test = load(TABLE_TEST).cache()
us_bucket = F.crc32(F.concat(F.col("transaction_id").cast("string"), F.lit("_us"))) % 100
train_us = train_full.filter((F.col("label") == 1.0) | (us_bucket < KEEP_PCT)).cache()
log("Entrainement : {0} lignes (sous-echant. : {1}) | Test : {2} lignes".format(
    train_full.count(), train_us.count(), test.count()))

lr_reg = 0.0
try:
    r = sqlContext.sql("""
        SELECT params FROM {0}
        WHERE model = 'logistic_regression' AND balancing = 'none'
          AND is_best = 'yes' AND eval_set = 'validation'
        ORDER BY run_date DESC LIMIT 1
    """.format(TABLE_METRICS)).collect()
    if r:
        lr_reg = float(r[0][0].split("=")[1])
except Exception:
    pass

assembler = VectorAssembler(inputCols=FEATURES, outputCol="raw_features")
scaler = StandardScaler(inputCol="raw_features", outputCol="features")
indexer = StringIndexer(inputCol="label", outputCol="indexedLabel")


def rf():
    return RandomForestClassifier(featuresCol="features", labelCol="indexedLabel", seed=SEED,
                                  numTrees=RF_PARAMS["numTrees"], maxDepth=RF_PARAMS["maxDepth"])

models = [
    ("p_lr", Pipeline(stages=[assembler, scaler,
                              LogisticRegression(featuresCol="features", labelCol="label",
                                                 maxIter=100, regParam=lr_reg)]), train_full),
    ("p_rf", Pipeline(stages=[assembler, scaler, indexer, rf()]), train_full),
    ("p_rf_us", Pipeline(stages=[assembler, scaler, indexer, rf()]), train_us),
]

# Probabilite de fraude par transaction et par modele
probs = {}
for name, pipeline, data in models:
    model = pipeline.fit(data)
    rows = model.transform(test).select("transaction_id", "probability").collect()
    d = {}
    for r in rows:
        d[r[0]] = float(r[1][1])
    probs[name] = d
    log("Modele {0} : {1} probabilites calculees".format(name, len(d)))

# Ecriture du CSV : variables affichees + une colonne par modele
base = test.select(*SHOWN_COLS).collect()
path = os.path.join(OUT, "a6_test_predictions.csv")
f = open(path, "wb")
w = csv.writer(f)
w.writerow(SHOWN_COLS + ["p_lr", "p_rf", "p_rf_us"])
for r in base:
    tid = r[0]
    values = [r[0], int(r[1])] + [round(float(v), 5) for v in r[2:]]
    values += [round(probs["p_lr"][tid], 6), round(probs["p_rf"][tid], 6), round(probs["p_rf_us"][tid], 6)]
    w.writerow(values)
f.close()
log("Export : results/a6_test_predictions.csv ({0} transactions)".format(len(base)))
sc.stop()
