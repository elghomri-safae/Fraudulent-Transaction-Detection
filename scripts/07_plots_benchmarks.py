# scripts/07_plots_benchmarks.py  (Python 3, a lancer sur le PC)
import csv, os, sys
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = sys.argv[1] if len(sys.argv) > 1 else "results/benchmark_results.csv"
OUT = "results/figures"
os.makedirs(OUT, exist_ok=True)
COL = {"avro": "#4C72B0", "orc": "#DD8452", "parquet": "#55A868", "hbase": "#C44E52"}

data = defaultdict(list)          # (storage, operation) -> durees
size, rows = {}, list(csv.DictReader(open(SRC)))
for r in rows:
    if not r["duration_s"]:
        continue
    data[(r["storage"], r["operation"])].append(float(r["duration_s"]))
    if r["operation"] in ("write", "insert") and r["size_mb"]:
        size[r["storage"]] = float(r["size_mb"])

def mean(v): return sum(v) / len(v)
def std(v):
    m = mean(v)
    return (sum((x - m) ** 2 for x in v) / len(v)) ** 0.5 if len(v) > 1 else 0

# Figure 1 : taille et temps d'ecriture
st = [s for s in ("avro", "orc", "parquet", "hbase") if s in size]
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].bar(st, [size[s] for s in st], color=[COL[s] for s in st])
ax[0].set_title("Taille sur HDFS (Mo)")
w = [mean(data[(s, "write" if s != "hbase" else "insert")]) for s in st]
ax[1].bar(st, w, color=[COL[s] for s in st])
ax[1].set_title("Temps d'écriture / insertion (s)")
plt.tight_layout(); plt.savefig(OUT + "/fig1_taille_ecriture.png", dpi=150); plt.close()

# Figure 2 : temps par requete et par format
qs = ["count", "filter_fraud", "agg_by_hour"]
fmts = ["avro", "orc", "parquet"]
fig, ax = plt.subplots(figsize=(8, 4.5))
for i, f in enumerate(fmts):
    m = [mean(data[(f, q)]) for q in qs]
    e = [std(data[(f, q)]) for q in qs]
    ax.bar([x + i * 0.27 for x in range(len(qs))], m, 0.27, yerr=e,
           label=f, color=COL[f], capsize=3)
ax.set_xticks([x + 0.27 for x in range(len(qs))]); ax.set_xticklabels(qs)
ax.set_ylabel("Temps (s)"); ax.set_title("Temps par requête et par format"); ax.legend()
plt.tight_layout(); plt.savefig(OUT + "/fig2_requetes_formats.png", dpi=150); plt.close()

# Figure 3 : Parquet vs HBase
panels = [("Lecture par clé (ms)", ["point_read_mean", "point_read_p95"], 1000),
          ("Intervalle de 10 000 clés (s)", ["range_read"], 1),
          ("Agrégation par heure via Hive (s)", ["agg_hive"], 1)]
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
for a, (title, ops, k) in zip(ax, panels):
    for j, s in enumerate(("parquet", "hbase")):
        vals = [mean(data[(s, o)]) * k for o in ops]
        a.bar([x + j * 0.38 for x in range(len(ops))], vals, 0.38, label=s, color=COL[s])
    a.set_xticks([x + 0.19 for x in range(len(ops))]); a.set_xticklabels(ops)
    a.set_title(title)
ax[0].legend()
plt.tight_layout(); plt.savefig(OUT + "/fig3_parquet_vs_hbase.png", dpi=150); plt.close()
print("Figures ecrites dans", OUT)