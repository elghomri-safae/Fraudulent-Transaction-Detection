# -*- coding: utf-8 -*-
from __future__ import print_function
import os
import sys
import time
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from config import CFG

def _get(path, default):
    d = CFG
    for k in path:
        try:
            d = d[k]
        except (KeyError, TypeError):
            return default
    return d

DB = _get(["hive", "database"], "fraud")
CLEAN = _get(["hive", "tables", "clean"], DB + ".transactions_clean")
BENCH_TABLE = _get(["hive", "tables", "benchmark_results"], DB + ".benchmark_results")
HBASE_HIVE = _get(["hive", "tables", "hbase_mapped"], DB + ".tx_hbase")
HBASE_TABLE = _get(["hbase", "table"], "fraud_tx")
HBASE_CF = _get(["hbase", "column_family"], "d")
KEY_WIDTH = 9
WAREHOUSE = _get(["paths", "hive_warehouse"], "/user/hive/warehouse")
RESULTS_DIR = os.path.join(ROOT, _get(["paths", "results_local"], "results"))
B = CFG["benchmark"]
BEELINE_URL = "jdbc:hive2://localhost:10000"
RUN_ID = time.strftime("%Y%m%d_%H%M%S")
NOW = time.strftime("%Y-%m-%d %H:%M:%S")

def fmt_table(fmt):
    return _get(["hive", "tables", fmt], "{0}.tx_{1}".format(DB, fmt))

def table_dir(table):
    db, name = table.split(".")
    return "{0}/{1}.db/{2}".format(WAREHOUSE, db, name)

def log(msg):
    print("[" + time.strftime("%H:%M:%S") + "] " + msg)

def run(cmd, stdin=None):
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    out = p.communicate(stdin)[0]
    return p.returncode, out

def beeline(sql):
    return run(["beeline", "-u", BEELINE_URL, "--silent=true", "-e", sql])

def hbase_shell(cmds):
    return run(["hbase", "shell"], stdin=cmds + "\nexit\n")

def drop_os_cache():
    run(["sudo", "sh", "-c", "sync; echo 3 > /proc/sys/vm/drop_caches"])

def dir_size_mb(path):
    rc, out = run(["hdfs", "dfs", "-du", "-s", path])
    for line in out.splitlines():
        parts = line.split()
        if parts and parts[0].isdigit():
            return int(parts[0]) / 1048576.0
    return None

def clean_rows():
    f = open(os.path.join(RESULTS_DIR, "01_ingest_clean_summary.txt"))
    for line in f:
        if line.startswith("clean_rows="):
            f.close()
            return int(line.strip().split("=")[1])
    f.close()
    raise RuntimeError("clean_rows introuvable dans 01_ingest_clean_summary.txt")

def spark_ctx(name):
    from pyspark import SparkContext, SparkConf
    from pyspark.sql import HiveContext
    sc = SparkContext(conf=SparkConf().setAppName(name))
    sc.setLogLevel("WARN")
    sql = HiveContext(sc)
    sql.setConf("spark.sql.shuffle.partitions",
                str(CFG["spark"]["shuffle_partitions"]))
    return sc, sql

def read_tsv(name):
    out = []
    f = open(os.path.join(RESULTS_DIR, name))
    for line in f:
        p = line.strip().split("\t")
        if len(p) >= 3:
            out.append(p)
    f.close()
    return out

def save_results(sql, rows, test_names):
    from pyspark.sql.types import (StructType, StructField, StringType,
                                   IntegerType, DoubleType, LongType)
    schema = StructType([
        StructField("run_id", StringType(), True),
        StructField("test_name", StringType(), True),
        StructField("storage", StringType(), True),
        StructField("operation", StringType(), True),
        StructField("run_number", IntegerType(), True),
        StructField("duration_s", DoubleType(), True),
        StructField("size_mb", DoubleType(), True),
        StructField("row_count", LongType(), True),
        StructField("run_date", StringType(), True)
    ])
    sql.sql("CREATE TABLE IF NOT EXISTS {0} (run_id STRING, test_name STRING, "
            "storage STRING, operation STRING, run_number INT, duration_s DOUBLE, "
            "size_mb DOUBLE, row_count BIGINT, run_date STRING) STORED AS PARQUET"
            .format(BENCH_TABLE))
    old = [tuple(r) for r in sql.table(BENCH_TABLE).collect()
           if r[1] not in test_names]
    df = sql.createDataFrame(old + rows, schema)
    df.write.mode("overwrite").insertInto(BENCH_TABLE)
    
    allrows = sql.table(BENCH_TABLE).collect()
    if not os.path.exists(RESULTS_DIR):
        os.makedirs(RESULTS_DIR)
    f = open(os.path.join(RESULTS_DIR, "benchmark_results.csv"), "w")
    f.write("run_id,test_name,storage,operation,run_number,duration_s,size_mb,row_count,run_date\n")
    for r in allrows:
        f.write(",".join(["" if v is None else str(v) for v in r]) + "\n")
    f.close()
    log("Resultats ecrits dans {0} et results/benchmark_results.csv".format(BENCH_TABLE))

def print_summary(rows):
    acc = {}
    for r in rows:
        acc.setdefault((r[2], r[3]), []).append(r[5])
    for key in sorted(acc):
        v = acc[key]
        log("{0:8s} {1:18s} moyenne = {2:.3f} s ({3} mesures)".format(
            key[0], key[1], sum(v) / len(v), len(v)))
