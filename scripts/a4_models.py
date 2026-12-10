# -*- coding: utf-8 -*-
# =============================================================
# scripts/a4_models.py - Partie A, tache A4 : comparaison des modeles
# Complete la grille de comparaison (le baseline LR sans reequilibrage
# a deja ete fait en A3) :
#
#                         sans reequilibrage   sous-echantillonnage
#   Regression logistique   (A3)                 ici
#   Random Forest           ici                  ici
#   GBT                     ici                  ici
#
# - entrainement sur fraud.tx_train (ou sa version sous-echantillonnee)
# - evaluation sur fraud.tx_val (le TEST n'est pas utilise ici)
# - metriques ajoutees dans fraud.fraud_model_metrics
#
# Compatible Python 2.6 / Spark 1.6 (VM Cloudera QuickStart).
# Lancement, depuis la racine du depot :
#     spark-submit --driver-memory 2g scripts/a4_models.py 2>&1 | grep "\[a4_models\]"
# =============================================================
from __future__ import print_function

import os
import sys
import csv
import time
import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from config import CFG, feature_columns

from pyspark import SparkContext, SparkConf
from pyspark.sql import HiveContext
from pyspark.sql import functions as F
from pyspark.sql.types import (StructType, StructField, StringType,
                               DoubleType, LongType)
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler, StringIndexer
from pyspark.ml.classification import (LogisticRegression,
                                       RandomForestClassifier, GBTClassifier)
from pyspark.ml.evaluation import BinaryClassificationEvaluator

T = CFG["hive"]["tables"]
TABLE_TRAIN = T.get("train", "fraud.tx_train")
TABLE_VAL = T.get("val", "fraud.tx_val")
TABLE_METRICS = T["model_metrics"]
FEATURES = feature_columns()
SEED = CFG["seed"]
KEEP_PCT = CFG["balancing"]["undersampling_keep_pct"]   # % de legitimes gardees (5)
THRESHOLD = 0.5

# Reglages des arbres : raisonnables pour une VM (quelques minutes chacun)
RF_PARAMS = {"numTrees": 50, "maxDepth": 8}
GBT_PARAMS = {"maxIter": 30, "maxDepth": 5}

OUT = os.path.join(ROOT, CFG["paths"]["results_local"])
if not os.path.exists(OUT):
    os.makedirs(OUT)
RUN_ID = "a4_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_DATE = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print("[a4_models] " + msg)


def safe_div(a, b):
    if b == 0:
        return 0.0
    return float(a) / b


def evaluate(predictions):
    """Metriques sur la classe fraude. AUC seulement si le modele donne un score
    (rawPrediction) : ce n'est pas le cas de GBT sous Spark 1.6."""
    auc_pr, auc_roc = None, None
    if "rawPrediction" in predictions.columns:
        auc_pr = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderPR").evaluate(predictions)
        auc_roc = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC").evaluate(predictions)
    counts = {}
    for r in predictions.groupBy("label", "prediction").count().collect():
        counts[(int(r[0]), int(r[1]))] = r[2]
    tp = counts.get((1, 1), 0)
    fp = counts.get((0, 1), 0)
    fn = counts.get((1, 0), 0)
    tn = counts.get((0, 0), 0)
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    return {"auc_pr": auc_pr, "auc_roc": auc_roc, "precision": precision,
            "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def fmt(x):
    if x is None:
        return "  n/a "
    return "{0:.4f}".format(x)


conf = SparkConf().setAppName(CFG["spark"]["app_name"] + "_a4_models")
sc = SparkContext(conf=conf)
sc.setLogLevel("WARN")
sqlContext = HiveContext(sc)
sqlContext.setConf("spark.sql.shuffle.partitions", CFG["spark"]["shuffle_partitions"])

# -------------------------------------------------------------
# 1. Donnees (label converti en DOUBLE pour Spark ML 1.6)
# -------------------------------------------------------------
train = sqlContext.table(TABLE_TRAIN).withColumn("label", F.col("label").cast("double")).cache()
val = sqlContext.table(TABLE_VAL).withColumn("label", F.col("label").cast("double")).cache()

# Sous-echantillonnage : TOUTES les fraudes + KEEP_PCT % des legitimes.
# Le tirage utilise un hachage different de celui du decoupage (suffixe "_us")
# pour etre independant, et reste identique sur toutes les machines.
us_bucket = F.crc32(F.concat(F.col("transaction_id").cast("string"), F.lit("_us"))) % 100
train_us = train.filter((F.col("label") == 1.0) | (us_bucket < KEEP_PCT)).cache()

n_tr, f_tr = train.count(), train.filter("label = 1").count()
n_us, f_us = train_us.count(), train_us.filter("label = 1").count()
log("Train complet       : {0} lignes, {1} fraudes ({2:.3f} %)".format(n_tr, f_tr, 100.0 * f_tr / n_tr))
log("Train sous-echant.  : {0} lignes, {1} fraudes ({2:.3f} %)".format(n_us, f_us, 100.0 * f_us / n_us))
log("Validation          : {0} lignes, {1} fraudes".format(val.count(), val.filter("label = 1").count()))

# -------------------------------------------------------------
# 2. regParam de la regression logistique : le meilleur trouve en A3
# -------------------------------------------------------------
lr_reg = 0.01
try:
    best_rows = sqlContext.sql("""
        SELECT params FROM {0}
        WHERE model = 'logistic_regression' AND balancing = 'none' AND is_best = 'yes'
        ORDER BY run_date DESC LIMIT 1
    """.format(TABLE_METRICS)).collect()
    if best_rows:
        lr_reg = float(best_rows[0][0].split("=")[1])
except Exception:
    pass
log("regParam utilise pour la regression logistique : {0} (meilleur de A3)".format(lr_reg))

# -------------------------------------------------------------
# 3. Les configurations a comparer
# -------------------------------------------------------------
assembler = VectorAssembler(inputCols=FEATURES, outputCol="raw_features")
scaler = StandardScaler(inputCol="raw_features", outputCol="features")
# Spark 1.6 : les arbres (RF, GBT) exigent un label avec le nombre de classes
# en metadonnees. StringIndexer l'ajoute (0 -> 0.0, la classe la plus frequente ;
# 1 -> 1.0), donc les predictions restent comparables a la colonne label.
indexer = StringIndexer(inputCol="label", outputCol="indexedLabel")
TREE_MODELS = ("random_forest", "gbt")


def make_lr():
    return LogisticRegression(featuresCol="features", labelCol="label", maxIter=100,
                              regParam=lr_reg, elasticNetParam=0.0, threshold=THRESHOLD)


def make_rf():
    return RandomForestClassifier(featuresCol="features", labelCol="indexedLabel", seed=SEED,
                                  numTrees=RF_PARAMS["numTrees"], maxDepth=RF_PARAMS["maxDepth"])


def make_gbt():
    return GBTClassifier(featuresCol="features", labelCol="indexedLabel", seed=SEED,
                         maxIter=GBT_PARAMS["maxIter"], maxDepth=GBT_PARAMS["maxDepth"])


configs = [
    ("logistic_regression", "undersampling", make_lr, "regParam={0}".format(lr_reg)),
    ("random_forest", "none", make_rf, "numTrees={0},maxDepth={1}".format(RF_PARAMS["numTrees"], RF_PARAMS["maxDepth"])),
    ("random_forest", "undersampling", make_rf, "numTrees={0},maxDepth={1}".format(RF_PARAMS["numTrees"], RF_PARAMS["maxDepth"])),
    ("gbt", "none", make_gbt, "maxIter={0},maxDepth={1}".format(GBT_PARAMS["maxIter"], GBT_PARAMS["maxDepth"])),
    ("gbt", "undersampling", make_gbt, "maxIter={0},maxDepth={1}".format(GBT_PARAMS["maxIter"], GBT_PARAMS["maxDepth"])),
]

# -------------------------------------------------------------
# 4. Entrainement + evaluation sur la validation
# -------------------------------------------------------------
results = []
log("modele              reequil.       AUC-PR  AUC-ROC  precis.  rappel   F1      TP  FP  FN  temps")
for model_name, balancing, make, params in configs:
    data = train_us if balancing == "undersampling" else train
    stages = [assembler, scaler]
    if model_name in TREE_MODELS:
        stages.append(indexer)
    stages.append(make())
    pipeline = Pipeline(stages=stages)
    t0 = time.time()
    model = pipeline.fit(data)
    train_time = time.time() - t0
    m = evaluate(model.transform(val))
    m.update({"model": model_name, "balancing": balancing, "params": params, "train_time": train_time})
    results.append(m)
    log("{0:<19} {1:<13} {2} {3}  {4}   {5}   {6} {7:>3} {8:>3} {9:>3}  {10:.1f}s".format(
        model_name, balancing, fmt(m["auc_pr"]), fmt(m["auc_roc"]), fmt(m["precision"]),
        fmt(m["recall"]), fmt(m["f1"]), m["tp"], m["fp"], m["fn"], train_time))

# Meilleur F1 (critere commun a tous, y compris GBT qui n'a pas d'AUC en Spark 1.6)
best = sorted(results, key=lambda r: r["f1"], reverse=True)[0]
log("Meilleur F1 sur la validation : {0} / {1} (F1={2:.4f})".format(best["model"], best["balancing"], best["f1"]))
log("Rappel : le baseline LR sans reequilibrage (A3) est deja dans {0}.".format(TABLE_METRICS))

# -------------------------------------------------------------
# 5. Enregistrement dans Hive (meme table et meme schema qu'en A3)
# -------------------------------------------------------------
sqlContext.sql("""
    CREATE TABLE IF NOT EXISTS {0} (
        run_id STRING, model STRING, params STRING, balancing STRING,
        threshold DOUBLE, eval_set STRING,
        precision_fraud DOUBLE, recall_fraud DOUBLE, f1_fraud DOUBLE,
        auc_roc DOUBLE, auc_pr DOUBLE, train_time_s DOUBLE,
        tp BIGINT, fp BIGINT, fn BIGINT, tn BIGINT,
        is_best STRING, run_date STRING
    ) STORED AS PARQUET
""".format(TABLE_METRICS))

schema = StructType([
    StructField("run_id", StringType()), StructField("model", StringType()),
    StructField("params", StringType()), StructField("balancing", StringType()),
    StructField("threshold", DoubleType()), StructField("eval_set", StringType()),
    StructField("precision_fraud", DoubleType()), StructField("recall_fraud", DoubleType()),
    StructField("f1_fraud", DoubleType()), StructField("auc_roc", DoubleType()),
    StructField("auc_pr", DoubleType()), StructField("train_time_s", DoubleType()),
    StructField("tp", LongType()), StructField("fp", LongType()),
    StructField("fn", LongType()), StructField("tn", LongType()),
    StructField("is_best", StringType()), StructField("run_date", StringType()),
])


def as_float(x):
    if x is None:
        return None
    return float(x)


rows = []
for r in results:
    rows.append((RUN_ID, r["model"], r["params"], r["balancing"], float(THRESHOLD), "validation",
                 float(r["precision"]), float(r["recall"]), float(r["f1"]),
                 as_float(r["auc_roc"]), as_float(r["auc_pr"]), float(r["train_time"]),
                 int(r["tp"]), int(r["fp"]), int(r["fn"]), int(r["tn"]),
                 "yes" if r is best else "no", RUN_DATE))
metrics_df = sqlContext.createDataFrame(rows, schema)
sqlContext.registerDataFrameAsTable(metrics_df, "new_metrics")
cols = [f.name for f in schema.fields]
sqlContext.sql("INSERT INTO TABLE {0} SELECT {1} FROM new_metrics".format(TABLE_METRICS, ", ".join(cols)))
log("{0} lignes ajoutees dans {1} (run_id={2})".format(len(rows), TABLE_METRICS, RUN_ID))

f = open(os.path.join(OUT, "a4_models_validation.csv"), "wb")
w = csv.writer(f)
w.writerow(cols)
for row in rows:
    w.writerow(["" if v is None else v for v in row])
f.close()
log("Export : results/a4_models_validation.csv")
sc.stop()
