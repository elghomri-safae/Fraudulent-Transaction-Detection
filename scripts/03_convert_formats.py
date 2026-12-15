# -*- coding: utf-8 -*-
# Tache E1 : fraud.transactions_clean -> tx_avro, tx_orc, tx_parquet (Snappy)
# Lancement : python scripts/03_convert_formats.py   (sans spark-submit)
from __future__ import print_function
import os
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import utils.storage_common as U

FORMATS = [
    ("avro", "STORED AS AVRO",
     "SET hive.exec.compress.output=true; SET avro.output.codec=snappy;"),
    ("orc", "STORED AS ORC TBLPROPERTIES ('orc.compress'='SNAPPY')", ""),
    ("parquet", "STORED AS PARQUET", "SET parquet.compression=SNAPPY;"),
]


def main():
    if not os.path.exists(U.RESULTS_DIR):
        os.makedirs(U.RESULTS_DIR)
    out = open(os.path.join(U.RESULTS_DIR, "03_write_results.tsv"), "w")
    for fmt, stored, pre in FORMATS:
        t = U.fmt_table(fmt)
        sql = ("{pre} DROP TABLE IF EXISTS {t}; "
               "CREATE TABLE {t} {stored} AS SELECT * FROM {src};").format(
                   pre=pre, t=t, stored=stored, src=U.CLEAN)
        U.log("Ecriture de " + t)
        t0 = time.time()
        rc, txt = U.beeline(sql)
        dur = time.time() - t0
        size = U.dir_size_mb(U.table_dir(t))
        if rc != 0 or size is None:
            print(txt)
            sys.exit("Echec pour " + t + " (voir le message ci-dessus). "
                     "Verifier l'emplacement avec : DESCRIBE FORMATTED " + t)
        U.log("{0} : {1:.1f} s, {2:.2f} Mo".format(fmt, dur, size))
        out.write("{0}\t{1}\t{2}\n".format(fmt, dur, size))
    out.close()
    U.log("Termine. Resultats dans results/03_write_results.tsv")

if __name__ == "__main__":
    main()
