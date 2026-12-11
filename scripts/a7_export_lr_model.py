# -*- coding: utf-8 -*-
# =============================================================
# scripts/a7_export_lr_model.py - Partie A : export du modele pour l'interface
# Reentraine la regression logistique (meilleur regParam, train + validation)
# et exporte TOUT ce qu'il faut pour refaire la prediction hors de Spark :
#   - coefficients et intercept,
#   - ecarts-types du StandardScaler (les variables sont divisees par eux),
#   - deux profils types (mediane de chaque variable chez les normales / fraudes).
# La prediction est une simple formule :
#   p = 1 / (1 + exp(-(intercept + somme(coef_j * x_j / std_j))))
# Le script verifie que la formule redonne les probabilites de Spark.
#   -> results/a7_lr_model.json  (lu par l'application Streamlit)
#
# Compatible Python 2.6 / Spark 1.6 (VM Cloudera QuickStart).
# Lancement, depuis la racine du depot :
#     spark-submit --driver-memory 2g scripts/a7_export_lr_model.py 2>&1 | grep "\[a7_export\]"
# =============================================================
from __future__ import print_function

import os
import sys
import math
import json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from config import CFG, feature_columns

from pyspark import SparkContext, SparkConf
from pyspark.sql import HiveContext
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression

T = CFG["hive"]["tables"]
TABLE_TRAIN = T.get("train", "fraud.tx_train")
TABLE_VAL = T.get("val", "fraud.tx_val")
TABLE_TEST = T.get("test", "fraud.tx_test")
TABLE_METRICS = T["model_metrics"]
FEATURES = feature_columns()
OUT = os.path.join(ROOT, CFG["paths"]["results_local"])
if not os.path.exists(OUT):
    os.makedirs(OUT)


def log(msg):
    print("[a7_export] " + msg)


conf = SparkConf().setAppName(CFG["spark"]["app_name"] + "_a7_export")
sc = SparkContext(conf=conf)
sc.setLogLevel("WARN")
sqlContext = HiveContext(sc)
sqlContext.setConf("spark.sql.shuffle.partitions", CFG["spark"]["shuffle_partitions"])


def load(table):
    return sqlContext.table(table).withColumn("label", F.col("label").cast("double"))

train_full = load(TABLE_TRAIN).unionAll(load(TABLE_VAL)).cache()
test = load(TABLE_TEST)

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
log("Regression logistique, regParam = {0}, entrainee sur {1} lignes".format(lr_reg, train_full.count()))

# -------------------------------------------------------------
# 1. Entrainement (meme pipeline que A3 / A5)
# -------------------------------------------------------------
assembler = VectorAssembler(inputCols=FEATURES, outputCol="raw_features")
scaler = StandardScaler(inputCol="raw_features", outputCol="features")
lr = LogisticRegression(featuresCol="features", labelCol="label", maxIter=100, regParam=lr_reg)
model = Pipeline(stages=[assembler, scaler, lr]).fit(train_full)
scaler_model = model.stages[1]
lr_model = model.stages[2]

coefs = getattr(lr_model, "coefficients", None)
if coefs is None:
    coefs = lr_model.weights
coefs = [float(c) for c in coefs]
intercept = float(lr_model.intercept)

# Ecarts-types utilises par le StandardScaler (lus dans l'objet Java)
try:
    std = [float(v) for v in scaler_model._java_obj.std().toArray()]
    std_source = "StandardScalerModel"
except Exception:
    row = train_full.agg(*[F.stddev(F.col(c)).alias(c) for c in FEATURES]).collect()[0]
    std = [float(row[c]) for c in FEATURES]
    std_source = "stddev_samp (Spark SQL)"
log("Ecarts-types lus depuis : {0}".format(std_source))


def predict(values):
    z = intercept
    for c, x, s in zip(coefs, values, std):
        if s > 0:
            z += c * x / s
    return 1.0 / (1.0 + math.exp(-z))

# -------------------------------------------------------------
# 2. Verification : la formule redonne-t-elle les probabilites de Spark ?
# -------------------------------------------------------------
sample = model.transform(test.limit(2000)).select(FEATURES + ["probability"]).collect()
max_diff = 0.0
for r in sample:
    p_spark = float(r["probability"][1])
    p_formula = predict([float(r[c]) for c in FEATURES])
    max_diff = max(max_diff, abs(p_spark - p_formula))
log("Ecart maximal formule / Spark sur {0} transactions : {1:.2e}".format(len(sample), max_diff))
if max_diff > 1e-6:
    log("ATTENTION : ecart trop grand, la formule ne reproduit pas Spark.")

# -------------------------------------------------------------
# 3. Profils types : mediane de chaque variable, normales vs fraudes
# -------------------------------------------------------------
profiles = {}
for name, cond in [("normal", "label = 0"), ("fraud", "label = 1")]:
    exprs = ", ".join(["percentile_approx({0}, 0.5) AS {0}".format(c) for c in FEATURES])
    sqlContext.registerDataFrameAsTable(train_full, "tf")
    row = sqlContext.sql("SELECT {0} FROM tf WHERE {1}".format(exprs, cond)).collect()[0]
    profiles[name] = dict(zip(FEATURES, [float(row[c]) for c in FEATURES]))
    log("Profil '{0}' : probabilite de fraude = {1:.4f}".format(
        name, predict([profiles[name][c] for c in FEATURES])))

export = {
    "model": "logistic_regression",
    "regParam": lr_reg,
    "trained_on": "train + validation",
    "features": FEATURES,
    "coefficients": coefs,
    "intercept": intercept,
    "std": std,
    "threshold": 0.5,
    "profiles": profiles,
    "check_max_abs_diff": max_diff,
}
f = open(os.path.join(OUT, "a7_lr_model.json"), "w")
f.write(json.dumps(export, indent=2, sort_keys=True))
f.close()
log("Export : results/a7_lr_model.json")
sc.stop()
