# -*- coding: utf-8 -*-
# =============================================================
# scripts/a8_score_new.py - Partie A : notation d'un lot de nouvelles transactions
# Chaine "Big Data" complete, comme dans une banque (traitement par lots) :
#   1. un fichier CSV de nouvelles transactions arrive (format du dataset :
#      Time, V1..V28, Amount ; la colonne Class est facultative),
#   2. il est depose dans HDFS (/user/cloudera/fraud/incoming/),
#   3. Spark le lit et lui applique le modele retenu :
#      Random Forest + sous-echantillonnage (reentraine sur train + validation,
#      car Spark 1.6 ne sait pas sauvegarder un Random Forest en Python),
#   4. les probabilites et les alertes sont ajoutees a la table Hive
#      fraud.new_predictions, et exportees pour l'interface.
#
# Option --demo : fabrique d'abord un fichier d'exemple a partir du jeu de test
# (30 transactions, dont 10 fraudes ; la vraie reponse est gardee dans Class
# pour pouvoir verifier le resultat).
#
# Compatible Python 2.6 / Spark 1.6 (VM Cloudera QuickStart).
# Lancement, depuis la racine du depot :
#     spark-submit --driver-memory 2g scripts/a8_score_new.py --demo 2>&1 | grep "\[a8_score\]"
#     spark-submit --driver-memory 2g scripts/a8_score_new.py /chemin/mes_transactions.csv
# =============================================================
from __future__ import print_function

import os
import sys
import csv
import datetime
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from config import CFG, feature_columns

from pyspark import SparkContext, SparkConf
from pyspark.sql import HiveContext
from pyspark.sql import functions as F
from pyspark.sql.types import (StructType, StructField, StringType, DoubleType,
                               LongType, IntegerType)
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler, StringIndexer
from pyspark.ml.classification import RandomForestClassifier

T = CFG["hive"]["tables"]
TABLE_TRAIN = T.get("train", "fraud.tx_train")
TABLE_VAL = T.get("val", "fraud.tx_val")
TABLE_TEST = T.get("test", "fraud.tx_test")
TABLE_NEW = T.get("new_predictions", "fraud.new_predictions")
PCA = CFG["columns"]["pca"]
FEATURES = feature_columns()
SEED = CFG["seed"]
KEEP_PCT = CFG["balancing"]["undersampling_keep_pct"]
RF_PARAMS = {"numTrees": 50, "maxDepth": 8}
THRESHOLD = 0.5
HDFS_INCOMING = "/user/cloudera/fraud/incoming"
DEFAULT_CSV = os.path.join(os.path.dirname(CFG["paths"]["local_csv"]), "new_transactions.csv")
OUT = os.path.join(ROOT, CFG["paths"]["results_local"])
if not os.path.exists(OUT):
    os.makedirs(OUT)
BATCH_ID = "batch_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
SCORED_AT = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print("[a8_score] " + msg)


demo = "--demo" in sys.argv
args = [a for a in sys.argv[1:] if not a.startswith("--")]
local_csv = args[0] if args else DEFAULT_CSV

conf = SparkConf().setAppName(CFG["spark"]["app_name"] + "_a8_score")
sc = SparkContext(conf=conf)
sc.setLogLevel("WARN")
sqlContext = HiveContext(sc)
sqlContext.setConf("spark.sql.shuffle.partitions", CFG["spark"]["shuffle_partitions"])


def load(table):
    return sqlContext.table(table).withColumn("label", F.col("label").cast("double"))

# -------------------------------------------------------------
# 0. (option --demo) Fabriquer un fichier d'exemple depuis le test
# -------------------------------------------------------------
if demo:
    test = sqlContext.table(TABLE_TEST)
    pick = F.crc32(F.concat(F.col("transaction_id").cast("string"), F.lit("_demo"))) % 1000
    frauds = test.filter("label = 1").orderBy(pick).limit(10).collect()
    normals = test.filter("label = 0").orderBy(pick).limit(20).collect()
    rows = frauds + normals
    rows = sorted(rows, key=lambda r: r["time_s"])
    f = open(local_csv, "wb")
    w = csv.writer(f)
    w.writerow(["Time"] + ["V%d" % i for i in range(1, 29)] + ["Amount", "Class"])
    for r in rows:
        w.writerow([r["time_s"]] + [r[c] for c in PCA] + [r["amount"], r["label"]])
    f.close()
    log("Fichier d'exemple cree : {0} ({1} transactions, dont {2} fraudes)".format(
        local_csv, len(rows), len(frauds)))

if not os.path.exists(local_csv):
    sys.exit("Fichier introuvable : {0} (utilisez --demo pour creer un exemple)".format(local_csv))

# -------------------------------------------------------------
# 1. Depot dans HDFS
# -------------------------------------------------------------
hdfs_file = HDFS_INCOMING + "/" + BATCH_ID + ".csv"
subprocess.check_call(["hdfs", "dfs", "-mkdir", "-p", HDFS_INCOMING])
subprocess.check_call(["hdfs", "dfs", "-put", "-f", local_csv, hdfs_file])
log("Lot depose dans HDFS : {0}".format(hdfs_file))

# -------------------------------------------------------------
# 2. Lecture du CSV depuis HDFS (Spark 1.6 n'a pas de lecteur CSV integre)
# -------------------------------------------------------------
lines = sc.textFile(hdfs_file)
header = [h.strip().strip('"') for h in lines.first().split(",")]
needed = ["Time"] + ["V%d" % i for i in range(1, 29)] + ["Amount"]
missing_cols = [c for c in needed if c not in header]
if missing_cols:
    sys.exit("Colonnes manquantes dans le CSV : {0}".format(", ".join(missing_cols)))
idx = dict((c, header.index(c)) for c in header)
has_class = "Class" in idx


def parse(line_and_id):
    line, i = line_and_id
    v = [x.strip().strip('"') for x in line.split(",")]
    time_s = float(v[idx["Time"]])
    out = [int(i), time_s] + [float(v[idx["V%d" % k]]) for k in range(1, 29)]
    out += [float(v[idx["Amount"]]), int(time_s // 3600) % 24]
    out.append(int(float(v[idx["Class"]])) if has_class and v[idx["Class"]] != "" else None)
    return tuple(out)

data_lines = lines.zipWithIndex().filter(lambda p: p[1] > 0)   # saute l'en-tete
schema = StructType([StructField("new_id", LongType()), StructField("time_s", DoubleType())] +
                    [StructField(c, DoubleType()) for c in PCA] +
                    [StructField("amount", DoubleType()), StructField("hour_of_day", IntegerType()),
                     StructField("true_label", IntegerType())])
new_tx = sqlContext.createDataFrame(data_lines.map(parse), schema).cache()
n_new = new_tx.count()
log("Transactions lues : {0}".format(n_new))

# -------------------------------------------------------------
# 3. Modele retenu : Random Forest + sous-echantillonnage
# -------------------------------------------------------------
train_full = load(TABLE_TRAIN).unionAll(load(TABLE_VAL))
us_bucket = F.crc32(F.concat(F.col("transaction_id").cast("string"), F.lit("_us"))) % 100
train_us = train_full.filter((F.col("label") == 1.0) | (us_bucket < KEEP_PCT)).cache()
pipeline = Pipeline(stages=[
    VectorAssembler(inputCols=FEATURES, outputCol="raw_features"),
    StandardScaler(inputCol="raw_features", outputCol="features"),
    StringIndexer(inputCol="label", outputCol="indexedLabel"),
    RandomForestClassifier(featuresCol="features", labelCol="indexedLabel", seed=SEED,
                           numTrees=RF_PARAMS["numTrees"], maxDepth=RF_PARAMS["maxDepth"]),
])
# StringIndexer a besoin d'une colonne label : on en met une fictive pour la prediction
model = pipeline.fit(train_us)
log("Modele Random Forest (sous-echantillonnage) entraine sur {0} lignes".format(train_us.count()))

scored = model.transform(new_tx.withColumn("label", F.lit(0.0)))
rows = scored.select("new_id", "time_s", "amount", "hour_of_day", "true_label", "probability").collect()

# -------------------------------------------------------------
# 4. Resultats : table Hive + export pour l'interface
# -------------------------------------------------------------
out_rows = []
for r in sorted(rows, key=lambda x: x["new_id"]):
    p = float(r["probability"][1])
    out_rows.append((BATCH_ID, int(r["new_id"]), float(r["time_s"]), float(r["amount"]),
                     int(r["hour_of_day"]), p, "oui" if p >= THRESHOLD else "non",
                     r["true_label"], SCORED_AT))

out_schema = StructType([
    StructField("batch_id", StringType()), StructField("new_id", LongType()),
    StructField("time_s", DoubleType()), StructField("amount", DoubleType()),
    StructField("hour_of_day", IntegerType()), StructField("proba_fraude", DoubleType()),
    StructField("alerte", StringType()), StructField("true_label", IntegerType()),
    StructField("scored_at", StringType()),
])
sqlContext.sql("""
    CREATE TABLE IF NOT EXISTS {0} (
        batch_id STRING, new_id BIGINT, time_s DOUBLE, amount DOUBLE, hour_of_day INT,
        proba_fraude DOUBLE, alerte STRING, true_label INT, scored_at STRING
    ) STORED AS PARQUET
""".format(TABLE_NEW))
res_df = sqlContext.createDataFrame(out_rows, out_schema)
sqlContext.registerDataFrameAsTable(res_df, "new_scores")
cols = [f.name for f in out_schema.fields]
sqlContext.sql("INSERT INTO TABLE {0} SELECT {1} FROM new_scores".format(TABLE_NEW, ", ".join(cols)))
log("{0} predictions ajoutees dans la table Hive {1} (batch_id={2})".format(len(out_rows), TABLE_NEW, BATCH_ID))

n_alert = sum(1 for r in out_rows if r[6] == "oui")
log("Alertes : {0} transaction(s) sur {1} depassent le seuil de {2}".format(n_alert, len(out_rows), THRESHOLD))
known = [r for r in out_rows if r[7] is not None]
if known:
    tp = sum(1 for r in known if r[7] == 1 and r[6] == "oui")
    fn = sum(1 for r in known if r[7] == 1 and r[6] == "non")
    fp = sum(1 for r in known if r[7] == 0 and r[6] == "oui")
    log("Verification (colonne Class presente) : {0} fraudes detectees, {1} ratees, {2} fausses alertes".format(tp, fn, fp))

f = open(os.path.join(OUT, "a8_new_predictions.csv"), "wb")
w = csv.writer(f)
w.writerow(cols)
for r in out_rows:
    w.writerow(["" if v is None else v for v in r])
f.close()
log("Export : results/a8_new_predictions.csv")
sc.stop()
