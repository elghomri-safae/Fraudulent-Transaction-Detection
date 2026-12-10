# -*- coding: utf-8 -*-
# Tache E2 : benchmark Avro / ORC / Parquet
# Lancement : spark-submit --master local[*] --driver-memory 2g scripts/04_bench_formats.py
from __future__ import print_function
import os
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import utils.storage_common as U

FORMATS = U.B["formats"]
WARM = U.B["warmup_runs"]
RUNS = U.B["measured_runs"]
QUERIES = [
    ("count", "SELECT COUNT(*) FROM {t}"),
    ("filter_fraud", "SELECT COUNT(*) FROM {t} WHERE label = 1"),
    ("agg_by_hour", "SELECT hour_of_day, COUNT(*) AS n, AVG(amount) AS avg_amount "
                    "FROM {t} GROUP BY hour_of_day ORDER BY hour_of_day"),
]


def main():
    sc, sql = U.spark_ctx("fraud_04_bench_formats")
    ref = sql.table(U.CLEAN).selectExpr("count(*)", "round(sum(amount),2)").collect()[0]
    n_ref, sum_ref = ref[0], ref[1]
    U.log("Reference : {0} lignes, somme amount = {1}".format(n_ref, sum_ref))

    rows = []
    sizes = {}
    for fmt in FORMATS:
        t = U.fmt_table(fmt)
        r = sql.table(t).selectExpr("count(*)", "round(sum(amount),2)").collect()[0]
        if r[0] != n_ref or abs(r[1] - sum_ref) > 0.05:
            sys.exit("Table {0} differente de la reference : {1}".format(t, r))
        sizes[fmt] = U.dir_size_mb(U.table_dir(t))
        U.log("{0} verifie : meme nombre de lignes et meme somme".format(t))

    # lignes d'ecriture / taille (issues de E1)
    for p in U.read_tsv("03_write_results.tsv"):
        rows.append((U.RUN_ID, "formats_write", p[0], "write", 1,
                     float(p[1]), float(p[2]), int(n_ref), U.NOW))

    for fmt in FORMATS:
        t = U.fmt_table(fmt)
        for qname, q in QUERIES:
            query = q.format(t=t)
            for i in range(WARM + RUNS):
                sql.clearCache()
                U.drop_os_cache()
                t0 = time.time()
                res = sql.sql(query).collect()
                d = time.time() - t0
                U.log("{0} {1} essai {2} : {3:.2f} s".format(fmt, qname, i, d))
                if i >= WARM:
                    cnt = len(res) if qname == "agg_by_hour" else int(res[0][0])
                    rows.append((U.RUN_ID, "formats_query", fmt, qname, i - WARM + 1,
                                 d, sizes[fmt], cnt, U.NOW))

    U.save_results(sql, rows, ["formats_write", "formats_query"])
    U.print_summary(rows)
    sc.stop()

if __name__ == "__main__":
    main()
