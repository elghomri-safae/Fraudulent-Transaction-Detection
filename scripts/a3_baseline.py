# -*- coding: utf-8 -*-
# =============================================================
# scripts/a3_baseline.py - Partie A, tache A3 : baseline
# Regression logistique SANS reequilibrage :
#   Pipeline = VectorAssembler -> StandardScaler -> LogisticRegression
# - entraine sur fraud.tx_train
# - teste plusieurs regParam et les evalue sur fraud.tx_val
# - garde le meilleur (AUC-PR sur la validation)
# - enregistre toutes les metriques dans fraud.fraud_model_metrics
# Le jeu de TEST n'est PAS utilise ici (il sert a la fin seulement).
#
# Compatible Python 2.6 / Spark 1.6 (VM Cloudera QuickStart).
# Lancement, depuis la racine du depot :
#     spark-submit --driver-memory 2g scripts/a3_baseline.py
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
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator

T = CFG["hive"]["tables"]
TABLE_TRAIN = T.get("train", "fraud.tx_train")
TABLE_VAL = T.get("val", "fraud.tx_val")
TABLE_METRICS = T["model_metrics"]
FEATURES = feature_columns()               # v1..v28, time_s, amount, hour_of_day
REG_VALUES = [0.0, 0.001, 0.01, 0.1]       # valeurs de regParam a comparer
THRESHOLD = 0.5                            # seuil de decision (par defaut)
OUT = os.path.join(ROOT, CFG["paths"]["results_local"])
if not os.path.exists(OUT):
    os.makedirs(OUT)

RUN_ID = "a3_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_DATE = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print("[a3_baseline] " + msg)


def safe_div(a, b):
    if b == 0:
        return 0.0
    return float(a) / b


def evaluate(predictions):
    """Metriques sur la classe fraude (label = 1), a partir des predictions."""
    auc_pr = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderPR").evaluate(predictions)
    auc_roc = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC").evaluate(predictions)

    # Matrice de confusion : chaque partition compte, le driver additionne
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


conf = SparkConf().setAppName(CFG["spark"]["app_name"] + "_a3_baseline")
sc = SparkContext(conf=conf)
sc.setLogLevel("WARN")
sqlContext = HiveContext(sc)
sqlContext.setConf("spark.sql.shuffle.partitions", CFG["spark"]["shuffle_partitions"])

# -------------------------------------------------------------
# 1. Donnees : train et validation, gardees en memoire
# -------------------------------------------------------------
# Spark 1.6 exige un label de type DOUBLE (la table le stocke en INT)
train = sqlContext.table(TABLE_TRAIN).withColumn("label", F.col("label").cast("double")).cache()
val = sqlContext.table(TABLE_VAL).withColumn("label", F.col("label").cast("double")).cache()
n_train, n_val = train.count(), val.count()
n_val_fraud = val.filter("label = 1").count()
log("Train : {0} lignes | Validation : {1} lignes dont {2} fraudes".format(n_train, n_val, n_val_fraud))

# -------------------------------------------------------------
# 2. Etapes du pipeline (comme dans le cours)
# -------------------------------------------------------------
assembler = VectorAssembler(inputCols=FEATURES, outputCol="raw_features")
scaler = StandardScaler(inputCol="raw_features", outputCol="features")

# -------------------------------------------------------------
# 3. Un modele complet par valeur de regParam, evalue sur la validation
# -------------------------------------------------------------
results = []
for reg in REG_VALUES:
    lr = LogisticRegression(featuresCol="features", labelCol="label",
                            maxIter=100, regParam=reg, elasticNetParam=0.0,
                            threshold=THRESHOLD)
    pipeline = Pipeline(stages=[assembler, scaler, lr])

    t0 = time.time()
    model = pipeline.fit(train)                 # toutes les iterations, sur le train seulement
    train_time = time.time() - t0

    m = evaluate(model.transform(val))          # une evaluation, sur la validation
    m["reg"] = reg
    m["train_time"] = train_time
    m["model"] = model
    results.append(m)
    log("regParam={0:<6} AUC-PR={1:.4f} AUC-ROC={2:.4f} precision={3:.4f} rappel={4:.4f} "
        "F1={5:.4f} (TP={6} FP={7} FN={8}) temps={9:.1f}s".format(
            reg, m["auc_pr"], m["auc_roc"], m["precision"], m["recall"], m["f1"],
            m["tp"], m["fp"], m["fn"], train_time))

best = sorted(results, key=lambda r: r["auc_pr"], reverse=True)[0]
log("===== Meilleur reglage sur la validation : regParam={0} (AUC-PR={1:.4f}) =====".format(
    best["reg"], best["auc_pr"]))

# -------------------------------------------------------------
# 4. Coefficients du meilleur modele (pour le rapport)
# -------------------------------------------------------------
lr_model = best["model"].stages[-1]
coefs = getattr(lr_model, "coefficients", None)
if coefs is None:
    coefs = lr_model.weights
coef_rows = sorted(zip(FEATURES, [float(c) for c in coefs]), key=lambda x: abs(x[1]), reverse=True)
log("Intercept : {0:.4f}".format(lr_model.intercept))
log("10 coefficients les plus grands (en valeur absolue) :")
for name, c in coef_rows[:10]:
    log("  {0:<12} {1:>9.4f}".format(name, c))

f = open(os.path.join(OUT, "a3_lr_coefficients.csv"), "wb")
w = csv.writer(f)
w.writerow(["feature", "coefficient"])
for row in coef_rows:
    w.writerow(list(row))
f.close()

# -------------------------------------------------------------
# 5. Enregistrement des metriques dans Hive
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

rows = []
for r in results:
    rows.append((RUN_ID, "logistic_regression", "regParam={0}".format(r["reg"]), "none",
                 float(THRESHOLD), "validation",
                 float(r["precision"]), float(r["recall"]), float(r["f1"]),
                 float(r["auc_roc"]), float(r["auc_pr"]), float(r["train_time"]),
                 int(r["tp"]), int(r["fp"]), int(r["fn"]), int(r["tn"]),
                 "yes" if r is best else "no", RUN_DATE))
cols = ["run_id", "model", "params", "balancing", "threshold", "eval_set",
        "precision_fraud", "recall_fraud", "f1_fraud", "auc_roc", "auc_pr", "train_time_s",
        "tp", "fp", "fn", "tn", "is_best", "run_date"]
metrics_df = sqlContext.createDataFrame(rows, cols)
sqlContext.registerDataFrameAsTable(metrics_df, "new_metrics")
sqlContext.sql("INSERT INTO TABLE {0} SELECT {1} FROM new_metrics".format(TABLE_METRICS, ", ".join(cols)))
log("{0} lignes ajoutees dans {1} (run_id={2})".format(len(rows), TABLE_METRICS, RUN_ID))

# Copie lisible pour le rapport
f = open(os.path.join(OUT, "a3_baseline_validation.csv"), "wb")
w = csv.writer(f)
w.writerow(cols)
for row in rows:
    w.writerow(list(row))
f.close()
log("Exports : results/a3_baseline_validation.csv et results/a3_lr_coefficients.csv")
sc.stop()
