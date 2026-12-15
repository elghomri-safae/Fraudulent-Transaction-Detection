# -*- coding: utf-8 -*-
# Tache E4 : benchmark Parquet vs HBase
# Lancement : spark-submit --master local[1] --driver-memory 1g scripts/06_bench_parquet_hbase.py [lectures_hbase] [lectures_parquet]
# (essai rapide : ... 06_bench_parquet_hbase.py 50 20)
from __future__ import print_function
import os
import re
import sys
import time
import random
import httplib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import utils.storage_common as U

PQ = U.fmt_table("parquet")
WARM = U.B["warmup_runs"]
RUNS = U.B["measured_runs"]
N_HB = int(sys.argv[1]) if len(sys.argv) > 1 else U.B["hbase_random_reads"]
N_PQ = int(sys.argv[2]) if len(sys.argv) > 2 else 200
RANGE = U.B["hbase_range_size"]
REST_PORT = 8070
TEST = "parquet_vs_hbase"
AGG = "SELECT hour_of_day, COUNT(*), AVG(amount) FROM {0} GROUP BY hour_of_day"
rows = []


def add(storage, op, run_no, dur, n):
    rows.append((U.RUN_ID, TEST, storage, op, run_no, dur, None, int(n), U.NOW))


def p95(lat):
    s = sorted(lat)
    return s[max(0, int(0.95 * len(s)) - 1)]


def hbase_point(keys):
    conn = httplib.HTTPConnection("localhost", REST_PORT, timeout=30)
    lat = []
    for k in keys:
        path = "/{0}/{1}".format(U.HBASE_TABLE, str(k).zfill(U.KEY_WIDTH))
        t0 = time.time()
        conn.request("GET", path, headers={"Accept": "application/json"})
        r = conn.getresponse()
        r.read()
        lat.append(time.time() - t0)
        if r.status != 200:
            sys.exit("Lecture REST echouee (code {0}) pour la cle {1}".format(r.status, k))
    conn.close()
    return lat


def pq_point(df, keys):
    lat = []
    for k in keys:
        t0 = time.time()
        res = df.filter(df.transaction_id == k).collect()
        lat.append(time.time() - t0)
        if len(res) != 1:
            sys.exit("Parquet : cle {0} introuvable".format(k))
    return lat


def main():
    sc, sql = U.spark_ctx("fraud_06_bench_parquet_hbase")
    total = U.clean_rows()
    rnd = random.Random(U.CFG["seed"])
    df = sql.table(PQ)

    # ---- 1. lectures par cle ----
    U.log("Lectures par cle : HBase {0}, Parquet {1}".format(N_HB, N_PQ))
    warm_keys = [rnd.randint(1, total) for _ in range(20)]
    hbase_point(warm_keys)
    pq_point(df, warm_keys)
    for run_no in range(1, RUNS + 1):
        keys = [rnd.randint(1, total) for _ in range(N_HB)]
        lh = hbase_point(keys)
        add("hbase", "point_read_mean", run_no, sum(lh) / len(lh), len(lh))
        add("hbase", "point_read_p95", run_no, p95(lh), len(lh))
        lp = pq_point(df, keys[:N_PQ])
        add("parquet", "point_read_mean", run_no, sum(lp) / len(lp), len(lp))
        add("parquet", "point_read_p95", run_no, p95(lp), len(lp))
        U.log("run {0} : HBase moy {1:.4f} s | Parquet moy {2:.4f} s".format(
            run_no, sum(lh) / len(lh), sum(lp) / len(lp)))

    # ---- 2. intervalle de 10 000 cles ----
    U.log("Intervalle de {0} cles".format(RANGE))
    base = []
    for _ in range(3):
        t0 = time.time()
        U.hbase_shell("")
        base.append(time.time() - t0)
    startup = sorted(base)[1]
    U.log("Demarrage du shell HBase (soustrait) : {0:.1f} s".format(startup))
    for i in range(WARM + RUNS):
        s = rnd.randint(1, total - RANGE)
        t0 = time.time()
        rc, out = U.hbase_shell("scan '{0}', {{STARTROW => '{1}', LIMIT => {2}}}".format(
            U.HBASE_TABLE, str(s).zfill(U.KEY_WIDTH), RANGE))
        dh = time.time() - t0 - startup
        found = re.findall(r"(\d+) row\(s\)", out)
        nh = int(found[-1]) if found else -1
        t0 = time.time()
        res = df.filter((df.transaction_id >= s) & (df.transaction_id < s + RANGE)).collect()
        dp = time.time() - t0
        U.log("intervalle essai {0} : HBase {1:.2f} s ({2} lignes) | Parquet {3:.2f} s ({4} lignes)".format(
            i, dh, nh, dp, len(res)))
        if i >= WARM:
            add("hbase", "range_read", i - WARM + 1, dh, nh)
            add("parquet", "range_read", i - WARM + 1, dp, len(res))

    # ---- 3. agregation par heure ----
    for storage, table in (("parquet", PQ), ("hbase", U.HBASE_HIVE)):
        for i in range(WARM + RUNS):
            t0 = time.time()
            rc, out = U.beeline(AGG.format(table) + ";")
            d = time.time() - t0
            if rc != 0:
                print(out)
                sys.exit("Agregation Hive echouee sur " + table)
            U.log("agregation Hive {0} essai {1} : {2:.1f} s".format(storage, i, d))
            if i >= WARM:
                add(storage, "agg_hive", i - WARM + 1, d, 24)
    for i in range(WARM + RUNS):
        sql.clearCache()
        t0 = time.time()
        res = sql.sql(AGG.format(PQ)).collect()
        d = time.time() - t0
        if i >= WARM:
            add("parquet", "agg_spark", i - WARM + 1, d, len(res))

    # ---- 4. insertion HBase (issue de E3) ----
    for p in U.read_tsv("05_hbase_load.tsv"):
        rows.append((U.RUN_ID, "hbase_load", "hbase", "insert", 1,
                     float(p[1]), float(p[2]), int(p[3]), U.NOW))

    bk = open(os.path.join(U.RESULTS_DIR, "06_rows_backup.tsv"), "w")
    for r in rows:
        bk.write("\t".join(["" if v is None else str(v) for v in r]) + "\n")
    bk.close()
    U.save_results(sql, rows, ["parquet_vs_hbase", "hbase_load"])
    U.print_summary(rows)
    sc.stop()

if __name__ == "__main__":
    main()
