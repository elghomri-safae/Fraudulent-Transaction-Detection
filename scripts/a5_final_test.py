# -*- coding: utf-8 -*-
# =============================================================
# scripts/a5_final_test.py - Partie A : evaluation finale sur le TEST
# Les reglages ont tous ete choisis sur la validation (A3, A4).
# Ici, pour chacune des 6 configurations :
#   1. on reentraine sur train + validation (plus de donnees),
#   2. on evalue UNE SEULE FOIS sur fraud.tx_test,
#   3. on enregistre les metriques (eval_set = 'test') dans Hive.
# Exporte aussi les courbes precision-rappel (modeles avec probabilites)
# pour les graphiques du rapport.
#
# Compatible Python 2.6 / Spark 1.6 (VM Cloudera QuickStart).
# Lancement, depuis la racine du depot :
#     spark-submit --driver-memory 2g scripts/a5_final_test.py 2>&1 | grep "\[a5_final_test\]"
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
TABLE_TEST = T.get("test", "fraud.tx_test")
TABLE_METRICS = T["model_metrics"]
FEATURES = feature_columns()
SEED = CFG["seed"]
KEEP_PCT = CFG["balancing"]["undersampling_keep_pct"]
THRESHOLD = 0.5
RF_PARAMS = {"numTrees": 50, "maxDepth": 8}      # memes reglages qu'en A4
GBT_PARAMS = {"maxIter": 30, "maxDepth": 5}
TREE_MODELS = ("random_forest", "gbt")

OUT = os.path.join(ROOT, CFG["paths"]["results_local"])
if not os.path.exists(OUT):
    os.makedirs(OUT)
RUN_ID = "a5_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_DATE = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print("[a5_final_test] " + msg)


def safe_div(a, b):
    if b == 0:
        return 0.0
    return float(a) / b


def fmt(x):
    if x is None:
        return "  n/a "
    return "{0:.4f}".format(x)


def evaluate(predictions):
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


def pr_curve(predictions, n_points=100):
    """Points (seuil, precision, rappel) de la courbe precision-rappel.
    Le test fait ~57 000 lignes : on peut ramener les scores sur le driver."""
    rows = predictions.select("label", "probability").collect()
    scored = sorted([(float(r[1][1]), int(r[0])) for r in rows], reverse=True)
    total_pos = sum(1 for s in scored if s[1] == 1)
    step = max(1, len(scored) // n_points)
    points = []
    tp = 0
    fp = 0
    for i, (score, label) in enumerate(scored):
        if label == 1:
            tp += 1
        else:
            fp += 1
        if (i + 1) % step == 0 or i == len(scored) - 1:
            points.append((score, safe_div(tp, tp + fp), safe_div(tp, total_pos)))
    return points


conf = SparkConf().setAppName(CFG["spark"]["app_name"] + "_a5_final_test")
sc = SparkContext(conf=conf)
sc.setLogLevel("WARN")
sqlContext = HiveContext(sc)
sqlContext.setConf("spark.sql.shuffle.partitions", CFG["spark"]["shuffle_partitions"])

# -------------------------------------------------------------
# 1. Donnees : train + validation pour l'entrainement final, test pour la mesure
# -------------------------------------------------------------
def load(table):
    return sqlContext.table(table).withColumn("label", F.col("label").cast("double"))

train_full = load(TABLE_TRAIN).unionAll(load(TABLE_VAL)).cache()
test = load(TABLE_TEST).cache()

us_bucket = F.crc32(F.concat(F.col("transaction_id").cast("string"), F.lit("_us"))) % 100
train_us = train_full.filter((F.col("label") == 1.0) | (us_bucket < KEEP_PCT)).cache()

n_full, f_full = train_full.count(), train_full.filter("label = 1").count()
n_us, f_us = train_us.count(), train_us.filter("label = 1").count()
n_test, f_test = test.count(), test.filter("label = 1").count()
log("Entrainement (train+val) : {0} lignes, {1} fraudes".format(n_full, f_full))
log("Entrainement sous-echant.: {0} lignes, {1} fraudes ({2:.2f} %)".format(n_us, f_us, 100.0 * f_us / n_us))
log("TEST                     : {0} lignes, {1} fraudes".format(n_test, f_test))

# -------------------------------------------------------------
# 2. Reglages choisis sur la validation
# -------------------------------------------------------------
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

chosen = None
try:
    r = sqlContext.sql("""
        SELECT model, balancing, max(f1_fraud) AS f1 FROM {0}
        WHERE eval_set = 'validation'
        GROUP BY model, balancing ORDER BY f1 DESC LIMIT 1
    """.format(TABLE_METRICS)).collect()
    if r:
        chosen = (r[0][0], r[0][1])
except Exception:
    pass
log("regParam (LR) : {0} | Configuration retenue sur la validation : {1}".format(
    lr_reg, "{0} / {1}".format(chosen[0], chosen[1]) if chosen else "inconnue"))

assembler = VectorAssembler(inputCols=FEATURES, outputCol="raw_features")
scaler = StandardScaler(inputCol="raw_features", outputCol="features")
indexer = StringIndexer(inputCol="label", outputCol="indexedLabel")


def make(model_name):
    if model_name == "logistic_regression":
        return LogisticRegression(featuresCol="features", labelCol="label", maxIter=100,
                                  regParam=lr_reg, elasticNetParam=0.0, threshold=THRESHOLD)
    if model_name == "random_forest":
        return RandomForestClassifier(featuresCol="features", labelCol="indexedLabel", seed=SEED,
                                      numTrees=RF_PARAMS["numTrees"], maxDepth=RF_PARAMS["maxDepth"])
    return GBTClassifier(featuresCol="features", labelCol="indexedLabel", seed=SEED,
                         maxIter=GBT_PARAMS["maxIter"], maxDepth=GBT_PARAMS["maxDepth"])


def params_of(model_name):
    if model_name == "logistic_regression":
        return "regParam={0}".format(lr_reg)
    if model_name == "random_forest":
        return "numTrees={0},maxDepth={1}".format(RF_PARAMS["numTrees"], RF_PARAMS["maxDepth"])
    return "maxIter={0},maxDepth={1}".format(GBT_PARAMS["maxIter"], GBT_PARAMS["maxDepth"])


configs = [("logistic_regression", "none"), ("logistic_regression", "undersampling"),
           ("random_forest", "none"), ("random_forest", "undersampling"),
           ("gbt", "none"), ("gbt", "undersampling")]

# -------------------------------------------------------------
# 3. Reentrainement + evaluation unique sur le test
# -------------------------------------------------------------
results = []
curves = []
log("modele              reequil.       AUC-PR  AUC-ROC  precis.  rappel   F1      TP  FP  FN  temps")
for model_name, balancing in configs:
    data = train_us if balancing == "undersampling" else train_full
    stages = [assembler, scaler]
    if model_name in TREE_MODELS:
        stages.append(indexer)
    stages.append(make(model_name))
    t0 = time.time()
    model = Pipeline(stages=stages).fit(data)
    train_time = time.time() - t0
    pred = model.transform(test).cache()
    m = evaluate(pred)
    m.update({"model": model_name, "balancing": balancing,
              "params": params_of(model_name), "train_time": train_time})
    results.append(m)
    log("{0:<19} {1:<13} {2} {3}  {4}   {5}   {6} {7:>3} {8:>3} {9:>3}  {10:.1f}s".format(
        model_name, balancing, fmt(m["auc_pr"]), fmt(m["auc_roc"]), fmt(m["precision"]),
        fmt(m["recall"]), fmt(m["f1"]), m["tp"], m["fp"], m["fn"], train_time))
    if "probability" in pred.columns:
        for score, p, rc in pr_curve(pred):
            curves.append((model_name, balancing, round(score, 6), round(p, 6), round(rc, 6)))
    pred.unpersist()

if chosen:
    for r in results:
        if (r["model"], r["balancing"]) == chosen:
            log("===== Modele retenu ({0} / {1}) sur le TEST : rappel={2:.4f} precision={3:.4f} F1={4:.4f} "
                "({5} fraudes detectees sur {6}, {7} fausses alertes) =====".format(
                    r["model"], r["balancing"], r["recall"], r["precision"], r["f1"],
                    r["tp"], r["tp"] + r["fn"], r["fp"]))

# -------------------------------------------------------------
# 4. Enregistrement dans Hive (eval_set = 'test') et exports
# -------------------------------------------------------------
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
    is_best = "yes" if chosen and (r["model"], r["balancing"]) == chosen else "no"
    rows.append((RUN_ID, r["model"], r["params"], r["balancing"], float(THRESHOLD), "test",
                 float(r["precision"]), float(r["recall"]), float(r["f1"]),
                 as_float(r["auc_roc"]), as_float(r["auc_pr"]), float(r["train_time"]),
                 int(r["tp"]), int(r["fp"]), int(r["fn"]), int(r["tn"]), is_best, RUN_DATE))
metrics_df = sqlContext.createDataFrame(rows, schema)
sqlContext.registerDataFrameAsTable(metrics_df, "new_metrics")
cols = [f.name for f in schema.fields]
sqlContext.sql("INSERT INTO TABLE {0} SELECT {1} FROM new_metrics".format(TABLE_METRICS, ", ".join(cols)))
log("{0} lignes ajoutees dans {1} (eval_set=test, run_id={2})".format(len(rows), TABLE_METRICS, RUN_ID))

f = open(os.path.join(OUT, "a5_final_test.csv"), "wb")
w = csv.writer(f)
w.writerow(cols)
for row in rows:
    w.writerow(["" if v is None else v for v in row])
f.close()

f = open(os.path.join(OUT, "a5_pr_curves.csv"), "wb")
w = csv.writer(f)
w.writerow(["model", "balancing", "threshold", "precision", "recall"])
for row in curves:
    w.writerow(list(row))
f.close()
log("Exports : results/a5_final_test.csv et results/a5_pr_curves.csv")
sc.stop()
