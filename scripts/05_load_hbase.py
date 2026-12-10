# -*- coding: utf-8 -*-
# Tache E3 : cree la table HBase fraud_tx et la remplit depuis fraud.transactions_clean
# Lancement : python scripts/05_load_hbase.py   (HBase doit tourner)
from __future__ import print_function
import os
import re
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import utils.storage_common as U

T = U.HBASE_TABLE
CF = U.HBASE_CF
COLS = ["time_s"] + U.CFG["columns"]["pca"] + ["amount", "hour_of_day", "label"]


def htype(c):
    return "INT" if c in ("hour_of_day", "label") else "DOUBLE"


def main():
    rc, out = U.hbase_shell("status")
    if "servers" not in out:
        sys.exit("HBase ne repond pas :\n" + out)

    rc, out = U.hbase_shell("exists '{0}'".format(T))
    if "does not exist" not in out:
        U.log("Table existante : suppression")
        U.hbase_shell("disable '{0}'\ndrop '{0}'".format(T))
    rc, out = U.hbase_shell("create '{0}', {{NAME => '{1}', VERSIONS => 1}}".format(T, CF))
    if "ERROR" in out:
        sys.exit("Creation HBase impossible :\n" + out)
    U.log("Table HBase {0} creee (famille {1})".format(T, CF))

    ddl = ("DROP TABLE IF EXISTS {h}; "
           "CREATE EXTERNAL TABLE {h} (row_key STRING, {cols}) "
           "STORED BY 'org.apache.hadoop.hive.hbase.HBaseStorageHandler' "
           "WITH SERDEPROPERTIES ('hbase.columns.mapping'=':key,{mapping}') "
           "TBLPROPERTIES ('hbase.table.name'='{t}');").format(
               h=U.HBASE_HIVE,
               cols=", ".join("{0} {1}".format(c, htype(c)) for c in COLS),
               mapping=",".join("{0}:{1}".format(CF, c) for c in COLS),
               t=T)
    rc, out = U.beeline(ddl)
    if rc != 0:
        print(out)
        sys.exit("Creation de la table Hive liee a HBase impossible")
    U.log("Table Hive {0} liee a HBase".format(U.HBASE_HIVE))

    sel = "lpad(CAST(transaction_id AS STRING), {0}, '0'), {1}".format(
        U.KEY_WIDTH, ", ".join(COLS))
    ins = "INSERT OVERWRITE TABLE {0} SELECT {1} FROM {2};".format(
        U.HBASE_HIVE, sel, U.CLEAN)
    U.log("Insertion en cours (peut durer plusieurs minutes)...")
    t0 = time.time()
    rc, out = U.beeline(ins)
    dur = time.time() - t0
    if rc != 0:
        print(out)
        sys.exit("Insertion echouee")
    U.log("Insertion terminee en {0:.1f} s".format(dur))

    U.hbase_shell("flush '{0}'".format(T))
    rc, out = U.hbase_shell("count '{0}', INTERVAL => 1000000".format(T))
    found = re.findall(r"(\d+) row\(s\)", out)
    n = int(found[-1]) if found else -1
    expected = U.clean_rows()
    U.log("Lignes dans HBase : {0} (attendu : {1})".format(n, expected))
    if n != expected:
        sys.exit("Nombre de lignes different : insertion incomplete")

    size = U.dir_size_mb("/hbase/data/default/" + T) or 0.0
    U.log("Taille sur HDFS : {0:.2f} Mo".format(size))
    rc, out = U.hbase_shell("get '{0}', '{1}'".format(T, "1".zfill(U.KEY_WIDTH)))
    print(out[-600:])

    f = open(os.path.join(U.RESULTS_DIR, "05_hbase_load.tsv"), "w")
    f.write("hbase\t{0}\t{1}\t{2}\n".format(dur, size, n))
    f.close()
    U.log("Resultats dans results/05_hbase_load.tsv")

if __name__ == "__main__":
    main()
