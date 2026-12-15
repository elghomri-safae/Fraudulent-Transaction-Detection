# -*- coding: utf-8 -*-
"""
Interface Streamlit - Projet 14 : Detection de fraude (binome A + E)

Lit les fichiers produits par les scripts Spark dans le dossier results/
et les presente en 6 pages. A lancer SUR LE PC (Python 3 recent) :

    pip install -r app/requirements.txt
    streamlit run app/streamlit_app.py
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

st.set_page_config(
    page_title="Sentinel · Risque & fraude",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');
:root {
  --ink: #183B38;
  --brand: #126B62;
  --brand-soft: #E7F1EF;
  --canvas: #F3F7F6;
  --paper: #FFFFFF;
  --muted: #6B817E;
  --line: #D9E3E0;
  --alert: #D85A30;
}
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: var(--canvas); color: var(--ink); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: var(--ink); border-right: 0; }
[data-testid="stSidebar"] * { color: #F3F7F6; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { padding: .55rem .75rem; border-radius: .65rem; transition: background .18s ease; }
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover,
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) { background: #28514D; }
input[type="radio"] { accent-color: var(--brand); }
[data-testid="stSidebar"] [data-testid="stExpander"] { background: #234742; border-color: #42605D; }
[data-testid="stSidebar"] [data-testid="stExpander"] * { color: #F3F7F6 !important; }
[data-testid="stSidebar"] [data-testid="stExpander"] code { color: #9DC5BE !important; }
[data-testid="stSidebar"] hr { border-color: #42605D; }
[data-testid="stMainBlockContainer"] { max-width: 1440px; padding-top: 2.1rem; padding-bottom: 3rem; }
h1 { color: var(--ink); font-size: clamp(1.8rem, 3vw, 2.5rem) !important; font-weight: 700 !important; letter-spacing: -.045em; }
h2, h3 { color: var(--ink); font-weight: 650 !important; letter-spacing: -.025em; }
p, .stMarkdown { line-height: 1.6; }
[data-testid="stMetric"] { background: var(--paper); border: 1px solid var(--line); border-radius: 1rem; padding: 1.1rem 1.2rem; box-shadow: 0 3px 14px rgba(24,59,56,.035); min-height: 112px; }
[data-testid="stMetricLabel"] { color: var(--muted); font-size: .83rem; font-weight: 600; }
[data-testid="stMetricValue"] { color: var(--ink); font-size: 1.7rem; font-weight: 700; }
[data-testid="stMetricDelta"] { font-size: .78rem; }
[data-testid="stPlotlyChart"] { background: var(--paper); border: 1px solid var(--line); border-radius: 1rem; padding: .45rem; box-shadow: 0 3px 14px rgba(24,59,56,.035); }
[data-testid="stDataFrame"] { background: var(--paper); border: 1px solid var(--line); border-radius: 1rem; overflow: hidden; }
[data-testid="stExpander"] { background: var(--paper); border: 1px solid var(--line); border-radius: .85rem; }
[data-testid="stTabs"] [role="tablist"] { gap: .5rem; }
[data-testid="stTabs"] button[role="tab"] { border-radius: .6rem .6rem 0 0; }
.stButton button, .stDownloadButton button { border-radius: .65rem; font-weight: 600; }
.stButton button[kind="primary"] { background: var(--brand); border-color: var(--brand); }
[data-testid="stSelectbox"] > div > div, [data-testid="stNumberInput"] input, [data-testid="stTextInput"] input { border-radius: .6rem; }
[data-testid="stAlert"] { border-radius: .8rem; background: var(--brand-soft); border: 1px solid var(--line); }
[data-testid="stAlert"] * { color: var(--ink) !important; }
small, [data-testid="stCaptionContainer"] { color: var(--muted); }
@media (max-width: 700px) {
  [data-testid="stMainBlockContainer"] { padding: 1.25rem 1rem 2rem; }
  [data-testid="stMetric"] { padding: .85rem; min-height: 96px; }
  [data-testid="stMetricValue"] { font-size: 1.35rem; }
}
</style>
""", unsafe_allow_html=True)

px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = ["#126B62", "#D85A30", "#6B817E"]

RESULTS = Path(__file__).resolve().parent.parent / "results"

MODEL_NAMES = {"logistic_regression": "Régression logistique",
               "random_forest": "Random Forest", "gbt": "GBT"}
BALANCING_NAMES = {"none": "sans rééquilibrage", "undersampling": "sous-échantillonnage"}
PROBA_MODELS = {"p_rf_us": "Random Forest · sous-échantillonnage (retenu)",
                "p_rf": "Random Forest · sans rééquilibrage",
                "p_lr": "Régression logistique · sans rééquilibrage"}
METRIC_NAMES = {"precision_fraud": "Précision", "recall_fraud": "Rappel",
                "f1_fraud": "F1", "auc_pr": "AUC-PR", "auc_roc": "AUC-ROC"}
FRAUD_COLOR = "#D85A30"
NORMAL_COLOR = "#6B817E"


# -------------------------------------------------------------------
# Lecture des fichiers
# -------------------------------------------------------------------
@st.cache_data
def read_csv(name):
    path = RESULTS / name
    if not path.exists():
        return None
    df = pd.read_csv(path)
    # beeline --outputformat=csv2 prefixe les colonnes par le nom de la table
    df.columns = [c.split(".")[-1] for c in df.columns]
    return df


@st.cache_data
def read_json(name):
    path = RESULTS / name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def read_summary(name):
    path = RESULTS / name
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def missing(name, how):
    st.info("Fichier `results/{}` introuvable. {}".format(name, how))


def config_label(model, balancing):
    return "{} · {}".format(MODEL_NAMES.get(model, model), BALANCING_NAMES.get(balancing, balancing))


def metrics_table(eval_set):
    """Toutes les configurations evaluees sur 'validation' ou 'test'."""
    if eval_set == "test":
        df = read_csv("a5_final_test.csv")
    else:
        parts = []
        a3 = read_csv("a3_baseline_validation.csv")
        if a3 is not None:
            parts.append(a3[a3["is_best"] == "yes"])
        a4 = read_csv("a4_models_validation.csv")
        if a4 is not None:
            parts.append(a4)
        df = pd.concat(parts, ignore_index=True) if parts else None
    if df is None or df.empty:
        return None
    df = df.copy()
    df["configuration"] = [config_label(m, b) for m, b in zip(df["model"], df["balancing"])]
    df["fraudes"] = df["tp"] + df["fn"]
    return df


def confusion(y, p, threshold):
    pred = (p >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return tp, fp, fn, tn, precision, recall, f1


def confusion_figure(tp, fp, fn, tn, title):
    z = [[tn, fp], [fn, tp]]
    text = [["Vrais normaux<br><b>{:,}</b>".format(tn), "Fausses alertes<br><b>{:,}</b>".format(fp)],
            ["Fraudes ratées<br><b>{:,}</b>".format(fn), "Fraudes détectées<br><b>{:,}</b>".format(tp)]]
    colors = [[0.15, 0.55], [0.85, 0.35]]
    fig = go.Figure(go.Heatmap(z=colors, text=text, texttemplate="%{text}", showscale=False,
                               x=["Prédit : normal", "Prédit : fraude"],
                               y=["Réel : normal", "Réel : fraude"],
                               colorscale=[[0, "#F1EFE8"], [1, "#F5C4B3"]], hoverinfo="skip"))
    fig.update_layout(title=title, height=320, margin=dict(l=10, r=10, t=50, b=10),
                      yaxis=dict(autorange="reversed"))
    return fig


# -------------------------------------------------------------------
# Barre laterale
# -------------------------------------------------------------------
st.sidebar.markdown("""
<div style="padding:.9rem .25rem 1.1rem">
  <div style="font-size:.72rem;font-weight:700;letter-spacing:.16em;text-transform:uppercase;color:#9DC5BE">SENTINEL · PROJET 14</div>
  <div style="font-size:1.35rem;font-weight:700;line-height:1.25;margin-top:.55rem;color:#FFFFFF">Centre de risque</div>
  <div style="font-size:.82rem;line-height:1.5;color:#BED0CD;margin-top:.4rem">Détection de fraude<br>Pipeline Spark · Hive · HBase</div>
</div>
""", unsafe_allow_html=True)
page = st.sidebar.radio("ESPACE DE TRAVAIL", [
    "Vue d'ensemble", "Exploration des données", "Comparaison des modèles",
    "Seuil de décision", "Explorer une transaction", "Nouvelles transactions", "Stockage (partie E)"])

expected = ["01_ingest_clean_summary.txt", "a2_split_summary.txt", "a1_classes.csv",
            "a3_baseline_validation.csv", "a4_models_validation.csv", "a5_final_test.csv",
            "a5_pr_curves.csv", "a6_test_predictions.csv", "a7_lr_model.json",
            "a8_new_predictions.csv", "benchmark_results.csv"]
with st.sidebar.expander("Fichiers de résultats"):
    for name in expected:
        status = "Disponible" if (RESULTS / name).exists() else "À générer"
        st.write("**{}** · `{}`".format(status, name))
    if st.button("Recharger les fichiers"):
        st.cache_data.clear()
        st.rerun()


# -------------------------------------------------------------------
# Page 1 : Vue d'ensemble
# -------------------------------------------------------------------
if page == "Vue d'ensemble":
    st.title("Détection de fraude dans les transactions bancaires")
    st.write("Pipeline Big Data sur Cloudera (HDFS, Hive, Spark SQL, Spark ML, HBase) : "
             "données Credit Card Fraud (Kaggle), transactions de clients européens sur 2 jours.")

    s1 = read_summary("01_ingest_clean_summary.txt")
    s2 = read_summary("a2_split_summary.txt")
    if s1:
        c = st.columns(4)
        c[0].metric("Transactions (après nettoyage)", "{:,}".format(int(s1["clean_rows"])).replace(",", " "))
        c[1].metric("Fraudes", s1["fraud_rows"], "{} %".format(s1["fraud_pct"]), delta_color="off")
        c[2].metric("Doublons supprimés", s1["duplicates_removed"])
        c[3].metric("Lignes du CSV d'origine", "{:,}".format(int(s1["csv_rows"])).replace(",", " "))
    else:
        missing("01_ingest_clean_summary.txt", "Lancez `scripts/01_ingest_clean.py` dans la VM.")

    if s2:
        c = st.columns(3)
        for col, name, lab in zip(c, ["train", "validation", "test"], ["Train (70 %)", "Validation (10 %)", "Test (20 %)"]):
            col.metric(lab, "{:,}".format(int(s2[name + "_rows"])).replace(",", " "),
                       "{} fraudes".format(s2[name + "_fraud"]), delta_color="off")

    test = metrics_table("test")
    if test is not None and (test["is_best"] == "yes").any():
        best = test[test["is_best"] == "yes"].iloc[0]
        st.subheader("Modèle retenu, mesuré sur le test")
        st.caption(best["configuration"] + " — choisi sur la validation, évalué une seule fois sur le test.")
        c = st.columns(4)
        c[0].metric("Fraudes détectées", "{} / {}".format(int(best["tp"]), int(best["fraudes"])))
        c[1].metric("Rappel", "{:.1%}".format(best["recall_fraud"]))
        c[2].metric("Précision", "{:.1%}".format(best["precision_fraud"]))
        c[3].metric("Fausses alertes", int(best["fp"]))

    st.subheader("Architecture du pipeline")
    st.graphviz_chart("""
    digraph G {
      rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#F1EFE8", color="#6B817E", fontname="Helvetica"];
      csv [label="creditcard.csv"]; hdfs [label="HDFS"]; raw [label="Hive\\ntransactions_raw"];
      clean [label="Spark SQL\\nnettoyage"]; tc [label="Hive\\ntransactions_clean", fillcolor="#E1F5EE"];
      fmt [label="E : Avro / ORC / Parquet"]; hb [label="E : HBase"];
      ml [label="A : Spark ML\\nLR, RF, GBT", fillcolor="#FAECE7"];
      met [label="Hive\\nfraud_model_metrics"]; bench [label="Hive\\nbenchmark_results"];
      ui [label="Interface Streamlit", fillcolor="#EEEDFE"];
      csv -> hdfs -> raw -> clean -> tc; tc -> fmt -> bench; tc -> hb -> bench; tc -> ml -> met;
      met -> ui; bench -> ui;
    }""")

    with st.expander("Reproduire les résultats"):
        st.code("""# Dans la VM Cloudera, depuis la racine du dépôt
spark-submit --driver-memory 2g scripts/01_ingest_clean.py
spark-submit --driver-memory 2g scripts/a1_exploration.py
spark-submit --driver-memory 2g scripts/a2_split.py
spark-submit --driver-memory 2g scripts/a3_baseline.py
spark-submit --driver-memory 2g scripts/a4_models.py
spark-submit --driver-memory 2g scripts/a5_final_test.py
spark-submit --driver-memory 2g scripts/a6_export_predictions.py
spark-submit --driver-memory 2g scripts/a7_export_lr_model.py
spark-submit --driver-memory 2g scripts/a8_score_new.py --demo

# Sur le PC
streamlit run app/streamlit_app.py""", language="bash")


# -------------------------------------------------------------------
# Page 2 : Exploration
# -------------------------------------------------------------------
elif page == "Exploration des données":
    st.title("Exploration des données")
    howto = "Lancez `scripts/a1_exploration.py` dans la VM."

    classes = read_csv("a1_classes.csv")
    if classes is not None:
        st.subheader("Un déséquilibre extrême")
        n_fraud = int(classes.loc[classes["label"] == 1, "count"].iloc[0])
        n_norm = int(classes.loc[classes["label"] == 0, "count"].iloc[0])
        st.write("**1 fraude pour {:.0f} transactions.** Un modèle qui répond toujours « normale » "
                 "aurait {:.2f} % d'accuracy sans détecter une seule fraude : on évalue donc avec la "
                 "précision, le rappel, le F1 et l'AUC-PR.".format(n_norm / n_fraud, 100 * n_norm / (n_norm + n_fraud)))
        fig = px.bar(x=["Normales", "Fraudes"], y=[n_norm, n_fraud], text=[n_norm, n_fraud],
                     color=["Normales", "Fraudes"], color_discrete_map={"Normales": NORMAL_COLOR, "Fraudes": FRAUD_COLOR},
                     log_y=st.checkbox("Échelle logarithmique", value=True))
        fig.update_layout(showlegend=False, height=320, xaxis_title=None, yaxis_title="Transactions")
        st.plotly_chart(fig, width="stretch")
    else:
        missing("a1_classes.csv", howto)

    c1, c2 = st.columns(2)
    bins = read_csv("a1_amount_bins.csv")
    with c1:
        st.subheader("Taux de fraude par montant")
        if bins is not None:
            bins = bins.copy()
            bins["taux"] = 100 * bins["n_fraud"] / (bins["n_fraud"] + bins["n_normal"])
            fig = px.bar(bins, x="amount_bin", y="taux", text=bins["taux"].round(2),
                         color_discrete_sequence=[FRAUD_COLOR])
            fig.update_layout(height=360, xaxis_title="Montant (€)", yaxis_title="% de fraudes")
            st.plotly_chart(fig, width="stretch")
            st.caption("Les très petits montants (≤ 1 €) concentrent plus d'un tiers des fraudes.")
        else:
            missing("a1_amount_bins.csv", howto)

    hours = read_csv("a1_fraud_by_hour.csv")
    with c2:
        st.subheader("Volume et taux de fraude par heure")
        if hours is not None:
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            fig.add_bar(x=hours["hour_of_day"], y=hours["n_total"], name="Transactions",
                        marker_color="#D9E3E0", secondary_y=False)
            fig.add_scatter(x=hours["hour_of_day"], y=hours["fraud_rate_pct"], name="% de fraudes",
                            mode="lines+markers", line_color=FRAUD_COLOR, secondary_y=True)
            fig.update_layout(height=360, legend=dict(orientation="h", y=1.12))
            fig.update_xaxes(title="hour_of_day (heures depuis la 1re transaction, modulo 24)")
            fig.update_yaxes(title="Transactions", secondary_y=False)
            fig.update_yaxes(title="% de fraudes", secondary_y=True)
            st.plotly_chart(fig, width="stretch")
            st.caption("Le taux de fraude monte quand l'activité est la plus faible (probablement la nuit).")
        else:
            missing("a1_fraud_by_hour.csv", howto)

    sep = read_csv("a1_feature_separation.csv")
    st.subheader("Variables qui séparent le mieux fraudes et transactions normales")
    if sep is not None:
        n = st.slider("Nombre de variables affichées", 5, len(sep), 12)
        top = sep.sort_values("separation_score", ascending=False).head(n)
        fig = px.bar(top, x="feature", y="separation_score", color_discrete_sequence=["#126B62"],
                     hover_data=["mean_fraud", "mean_normal", "std_all"])
        fig.update_layout(height=360, xaxis_title=None, yaxis_title="|moy. fraudes − moy. normales| / écart-type")
        st.plotly_chart(fig, width="stretch")
    else:
        missing("a1_feature_separation.csv", howto)

    stats = read_csv("a1_amount_stats.csv")
    if stats is not None:
        with st.expander("Statistiques du montant (fraudes vs normales)"):
            s = stats.copy()
            s["label"] = s["label"].map({0: "Normales", 1: "Fraudes"})
            st.dataframe(s.set_index("label").round(2), width="stretch")


# -------------------------------------------------------------------
# Page 3 : Comparaison des modeles
# -------------------------------------------------------------------
elif page == "Comparaison des modèles":
    st.title("Comparaison des modèles")
    eval_set = st.radio("Jeu d'évaluation", ["test", "validation"], horizontal=True,
                        format_func=lambda x: "Test (résultats finaux)" if x == "test" else "Validation (choix des réglages)")
    df = metrics_table(eval_set)
    if df is None:
        missing("a5_final_test.csv" if eval_set == "test" else "a4_models_validation.csv",
                "Lancez les scripts A3 à A5 dans la VM.")
        st.stop()

    c1, c2 = st.columns(2)
    models = c1.multiselect("Modèles", list(MODEL_NAMES), default=list(MODEL_NAMES), format_func=MODEL_NAMES.get)
    bals = c2.multiselect("Rééquilibrage", list(BALANCING_NAMES), default=list(BALANCING_NAMES),
                          format_func=BALANCING_NAMES.get)
    df = df[df["model"].isin(models) & df["balancing"].isin(bals)]
    if df.empty:
        st.warning("Aucune configuration ne correspond aux filtres.")
        st.stop()

    n_fraud = int(df["fraudes"].iloc[0])
    st.caption("{} fraudes dans ce jeu : une fraude détectée de plus ou de moins = {:.1f} points de rappel.".format(
        n_fraud, 100.0 / n_fraud))

    table = df[["configuration", "precision_fraud", "recall_fraud", "f1_fraud", "auc_pr", "tp", "fp", "fn", "train_time_s"]].copy()
    table.columns = ["Configuration", "Précision", "Rappel", "F1", "AUC-PR", "Fraudes détectées",
                     "Fausses alertes", "Fraudes ratées", "Temps (s)"]
    st.dataframe(table.style.format({"Précision": "{:.1%}", "Rappel": "{:.1%}", "F1": "{:.3f}",
                                     "AUC-PR": lambda v: "n/a" if pd.isna(v) else "{:.3f}".format(v),
                                     "Temps (s)": "{:.1f}"})
                 .highlight_max(subset=["F1"], color="#E1F5EE"),
                 width="stretch", hide_index=True)

    chosen = st.multiselect("Métriques à comparer", list(METRIC_NAMES), default=["precision_fraud", "recall_fraud", "f1_fraud"],
                            format_func=METRIC_NAMES.get)
    if chosen:
        long = df.melt(id_vars="configuration", value_vars=chosen, var_name="métrique", value_name="score")
        long["métrique"] = long["métrique"].map(METRIC_NAMES)
        fig = px.bar(long, x="configuration", y="score", color="métrique", barmode="group",
                     color_discrete_sequence=["#126B62", FRAUD_COLOR, "#126B62", "#6B817E", "#6B817E"])
        fig.update_layout(height=420, yaxis_range=[0, 1], xaxis_title=None, legend_title=None)
        st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Précision contre rappel")
        fig = px.scatter(df, x="recall_fraud", y="precision_fraud", text="configuration", size="f1_fraud",
                         color="model", color_discrete_map={"logistic_regression": "#126B62",
                                                            "random_forest": "#126B62", "gbt": "#6B817E"})
        fig.update_traces(textposition="top center")
        fig.update_layout(height=420, xaxis_title="Rappel", yaxis_title="Précision", showlegend=False,
                          xaxis_range=[0.4, 1.0], yaxis_range=[0.3, 1.05])
        st.plotly_chart(fig, width="stretch")
        st.caption("En haut à droite : beaucoup de fraudes détectées et peu de fausses alertes.")
    with c2:
        st.subheader("Temps d'entraînement")
        fig = px.bar(df.sort_values("train_time_s"), x="train_time_s", y="configuration", orientation="h",
                     color_discrete_sequence=["#6B817E"])
        fig.update_layout(height=420, xaxis_title="Secondes", yaxis_title=None)
        st.plotly_chart(fig, width="stretch")

    st.subheader("Matrice de confusion")
    pick = st.selectbox("Configuration", df["configuration"].tolist())
    r = df[df["configuration"] == pick].iloc[0]
    st.plotly_chart(confusion_figure(int(r["tp"]), int(r["fp"]), int(r["fn"]), int(r["tn"]), pick),
                    width="stretch")

    val, tst = metrics_table("validation"), metrics_table("test")
    if val is not None and tst is not None:
        st.subheader("Le choix fait sur la validation tient-il sur le test ?")
        both = pd.concat([val.assign(jeu="Validation"), tst.assign(jeu="Test")])
        both = both[both["model"].isin(models) & both["balancing"].isin(bals)]
        fig = px.bar(both, x="configuration", y="f1_fraud", color="jeu", barmode="group",
                     color_discrete_map={"Validation": "#6B817E", "Test": "#126B62"})
        fig.update_layout(height=380, yaxis_title="F1", xaxis_title=None, yaxis_range=[0, 1], legend_title=None)
        st.plotly_chart(fig, width="stretch")

    coefs = read_csv("a3_lr_coefficients.csv")
    if coefs is not None:
        with st.expander("Coefficients de la régression logistique (variables standardisées)"):
            n = st.slider("Nombre de coefficients", 5, len(coefs), 12, key="coefs")
            top = coefs.reindex(coefs["coefficient"].abs().sort_values(ascending=False).index).head(n)
            fig = px.bar(top, x="coefficient", y="feature", orientation="h",
                         color=np.where(top["coefficient"] > 0, "augmente le risque", "diminue le risque"),
                         color_discrete_map={"augmente le risque": FRAUD_COLOR, "diminue le risque": "#126B62"})
            fig.update_layout(height=30 * n + 120, yaxis=dict(autorange="reversed"), yaxis_title=None, legend_title=None)
            st.plotly_chart(fig, width="stretch")


# -------------------------------------------------------------------
# Page 4 : Seuil de decision
# -------------------------------------------------------------------
elif page == "Seuil de décision":
    st.title("Seuil de décision")
    st.write("Le modèle donne une **probabilité de fraude**. Au-dessus du seuil, la transaction déclenche une alerte. "
             "Baisser le seuil détecte plus de fraudes, mais crée plus de fausses alertes.")
    preds = read_csv("a6_test_predictions.csv")
    if preds is None:
        missing("a6_test_predictions.csv", "Lancez `scripts/a6_export_predictions.py` dans la VM.")
        st.stop()

    c1, c2 = st.columns([2, 1])
    model = c1.selectbox("Modèle", list(PROBA_MODELS), format_func=PROBA_MODELS.get)
    threshold = c2.slider("Seuil", 0.01, 0.99, 0.50, 0.01)
    y = preds["label"].to_numpy()
    p = preds[model].to_numpy()
    tp, fp, fn, tn, precision, recall, f1 = confusion(y, p, threshold)

    c = st.columns(5)
    c[0].metric("Fraudes détectées", "{} / {}".format(tp, tp + fn))
    c[1].metric("Fausses alertes", fp)
    c[2].metric("Rappel", "{:.1%}".format(recall))
    c[3].metric("Précision", "{:.1%}".format(precision))
    c[4].metric("F1", "{:.3f}".format(f1))

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(confusion_figure(tp, fp, fn, tn, "Sur le test, seuil = {:.2f}".format(threshold)),
                        width="stretch")
    with c2:
        fig = go.Figure()
        for name, lab in PROBA_MODELS.items():
            order = np.argsort(-preds[name].to_numpy())
            ys = y[order]
            ctp = np.cumsum(ys)
            prec = ctp / np.arange(1, len(ys) + 1)
            rec = ctp / ys.sum()
            fig.add_scatter(x=rec, y=prec, mode="lines", name=lab, line=dict(width=3 if name == model else 1.5))
        fig.add_scatter(x=[recall], y=[precision], mode="markers", name="Seuil actuel",
                        marker=dict(size=13, color=FRAUD_COLOR, line=dict(color="white", width=2)))
        fig.update_layout(title="Courbes précision-rappel (test)", height=320, xaxis_title="Rappel",
                          yaxis_title="Précision", xaxis_range=[0, 1.02], yaxis_range=[0, 1.05],
                          margin=dict(l=10, r=10, t=50, b=10), legend=dict(font=dict(size=10)))
        st.plotly_chart(fig, width="stretch")

    st.subheader("Quel seuil coûte le moins cher ?")
    c1, c2 = st.columns(2)
    cost_fn = c1.number_input("Coût d'une fraude ratée (€)", 0.0, 100000.0, 500.0, 50.0)
    cost_fp = c2.number_input("Coût de vérification d'une fausse alerte (€)", 0.0, 10000.0, 10.0, 5.0)
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    rows = []
    for t in grid:
        a, b, cc, d, *_ = confusion(y, p, t)
        rows.append((t, cc * cost_fn + b * cost_fp, a, b))
    costs = pd.DataFrame(rows, columns=["seuil", "coût", "détectées", "fausses alertes"])
    best = costs.loc[costs["coût"].idxmin()]
    fig = px.line(costs, x="seuil", y="coût", hover_data=["détectées", "fausses alertes"])
    fig.add_vline(x=threshold, line_dash="dash", line_color="#6B817E")
    fig.add_scatter(x=[best["seuil"]], y=[best["coût"]], mode="markers", marker=dict(size=12, color=FRAUD_COLOR),
                    name="Minimum", showlegend=False)
    fig.update_layout(height=340, yaxis_title="Coût total sur le test (€)", xaxis_title="Seuil")
    st.plotly_chart(fig, width="stretch")
    st.write("Avec ces coûts, le seuil le moins cher est **{:.2f}** : {:,.0f} € "
             "({} fraudes détectées, {} fausses alertes). Au seuil actuel : {:,.0f} €.".format(
                 best["seuil"], best["coût"], int(best["détectées"]), int(best["fausses alertes"]),
                 fn * cost_fn + fp * cost_fp).replace(",", " "))
    st.caption("Les coûts sont des hypothèses à saisir : ils servent à montrer que le bon seuil dépend du métier.")


# -------------------------------------------------------------------
# Page 5 : Explorer une transaction
# -------------------------------------------------------------------
elif page == "Explorer une transaction":
    st.title("Explorer une transaction du test")
    preds = read_csv("a6_test_predictions.csv")
    if preds is None:
        missing("a6_test_predictions.csv", "Lancez `scripts/a6_export_predictions.py` dans la VM.")
        st.stop()

    c1, c2, c3 = st.columns([2, 2, 1])
    model = c1.selectbox("Modèle de référence", list(PROBA_MODELS), format_func=PROBA_MODELS.get)
    category = c2.selectbox("Afficher", ["Fraudes ratées", "Fausses alertes", "Fraudes détectées",
                                         "Toutes les fraudes", "Transactions les plus suspectes"])
    threshold = c3.number_input("Seuil", 0.01, 0.99, 0.50, 0.05)

    alert = preds[model] >= threshold
    is_fraud = preds["label"] == 1
    subsets = {"Fraudes ratées": preds[is_fraud & ~alert],
               "Fausses alertes": preds[~is_fraud & alert],
               "Fraudes détectées": preds[is_fraud & alert],
               "Toutes les fraudes": preds[is_fraud],
               "Transactions les plus suspectes": preds.nlargest(200, model)}
    sub = subsets[category].sort_values(model, ascending=False)
    st.caption("{} transaction(s) dans cette catégorie.".format(len(sub)))
    if sub.empty:
        st.info("Aucune transaction dans cette catégorie avec ce seuil.")
        st.stop()

    view = sub[["transaction_id", "label", "amount", "hour_of_day", "p_lr", "p_rf", "p_rf_us"]].rename(columns={
        "transaction_id": "ID", "label": "Fraude réelle", "amount": "Montant (€)", "hour_of_day": "Heure",
        "p_lr": "Proba LR", "p_rf": "Proba RF", "p_rf_us": "Proba RF sous-éch."})
    st.dataframe(view.head(300).style.format({"Proba LR": "{:.1%}", "Proba RF": "{:.1%}",
                                              "Proba RF sous-éch.": "{:.1%}", "Montant (€)": "{:.2f}"}),
                 width="stretch", hide_index=True, height=260)

    tid = st.selectbox("Transaction à détailler", sub["transaction_id"].head(300).tolist())
    r = preds[preds["transaction_id"] == tid].iloc[0]
    c = st.columns(4)
    c[0].metric("Réalité", "FRAUDE" if r["label"] == 1 else "normale")
    c[1].metric("Montant", "{:.2f} €".format(r["amount"]))
    c[2].metric("hour_of_day", int(r["hour_of_day"]))
    c[3].metric("time_s", "{:,.0f} s".format(r["time_s"]).replace(",", " "))

    c1, c2 = st.columns(2)
    with c1:
        probs = pd.DataFrame({"modèle": list(PROBA_MODELS.values()),
                              "probabilité": [r[k] for k in PROBA_MODELS]})
        fig = px.bar(probs, x="probabilité", y="modèle", orientation="h", text=probs["probabilité"].map("{:.1%}".format),
                     color=probs["probabilité"] >= threshold,
                     color_discrete_map={True: FRAUD_COLOR, False: NORMAL_COLOR})
        fig.add_vline(x=threshold, line_dash="dash", annotation_text="seuil")
        fig.update_layout(title="Probabilité de fraude selon chaque modèle", height=300, xaxis_range=[0, 1],
                          showlegend=False, yaxis_title=None)
        st.plotly_chart(fig, width="stretch")
    with c2:
        sep = read_csv("a1_feature_separation.csv")
        feats = ["v4", "v10", "v12", "v14", "v17"]
        vals = pd.DataFrame({"variable": feats, "cette transaction": [r[f] for f in feats]})
        if sep is not None:
            m = sep.set_index("feature")
            vals["moyenne des fraudes"] = [m.loc[f, "mean_fraud"] for f in feats]
            vals["moyenne des normales"] = [m.loc[f, "mean_normal"] for f in feats]
        long = vals.melt(id_vars="variable", var_name="série", value_name="valeur")
        fig = px.bar(long, x="variable", y="valeur", color="série", barmode="group",
                     color_discrete_map={"cette transaction": "#126B62", "moyenne des fraudes": FRAUD_COLOR,
                                         "moyenne des normales": NORMAL_COLOR})
        fig.update_layout(title="Variables les plus discriminantes", height=300, legend_title=None,
                          xaxis_title=None)
        st.plotly_chart(fig, width="stretch")
    st.caption("Une transaction dont les valeurs ressemblent aux moyennes des fraudes reçoit en général une forte probabilité.")


# -------------------------------------------------------------------
# Page 6 : Nouvelles transactions
# -------------------------------------------------------------------
elif page == "Nouvelles transactions":
    st.title("Nouvelles transactions")
    st.write("Le modèle juge chaque transaction à partir de ses variables, sans connaître le client : "
             "une transaction d'une personne nouvelle est traitée comme les autres. "
             "Les variables V1 à V28 doivent être fournies telles que la banque les calcule.")
    tab_live, tab_batch = st.tabs(["Saisie d'une transaction (en direct)", "Lot noté par Spark (Random Forest)"])

    # ---------- A. Saisie en direct : regression logistique ----------
    with tab_live:
        lr = read_json("a7_lr_model.json")
        if lr is None:
            missing("a7_lr_model.json", "Lancez `scripts/a7_export_lr_model.py` dans la VM.")
        else:
            feats, coefs, std = lr["features"], lr["coefficients"], lr["std"]
            st.caption("Modèle : régression logistique (regParam = {}), entraînée sur {}. La probabilité est "
                       "recalculée ici par la formule exportée de Spark (écart vérifié : {:.0e}).".format(
                           lr["regParam"], lr["trained_on"], lr["check_max_abs_diff"]))

            preds = read_csv("a6_test_predictions.csv")
            starts = ["Transaction normale typique", "Fraude typique"]
            if preds is not None:
                starts.append("Une transaction du test")
            start = st.radio("Point de départ", starts, horizontal=True)
            base = dict(lr["profiles"]["fraud" if start == "Fraude typique" else "normal"])
            base_key = start
            if start == "Une transaction du test":
                c1, c2 = st.columns(2)
                kind = c1.selectbox("Parmi", ["les fraudes", "les transactions normales"])
                pool = preds[preds["label"] == (1 if kind == "les fraudes" else 0)].head(300)
                tid = c2.selectbox("Transaction", pool["transaction_id"].tolist())
                row = preds[preds["transaction_id"] == tid].iloc[0]
                for k in ["amount", "time_s", "v4", "v10", "v12", "v14", "v17"]:
                    base[k] = float(row[k])
                base_key = "test_{}".format(tid)
                st.caption("Le fichier d'export ne contient que 5 variables V : les autres reprennent "
                           "la valeur médiane d'une transaction normale.")

            values = dict(base)
            st.subheader("Caractéristiques de la transaction")
            c1, c2, c3 = st.columns(3)
            values["amount"] = c1.number_input("Montant (€)", 0.0, 30000.0, float(round(base["amount"], 2)), 1.0,
                                               key=base_key + "_amount")
            day0 = 2 if base["time_s"] >= 86400 else 1
            day = c2.selectbox("Jour", [1, 2], index=day0 - 1, key=base_key + "_day")
            hour = c3.slider("Heure (hour_of_day)", 0, 23, int(base["time_s"] // 3600) % 24, key=base_key + "_hour")
            values["time_s"] = (day - 1) * 86400 + hour * 3600 + 1800
            values["hour_of_day"] = hour

            key_feats = ["v4", "v10", "v12", "v14", "v17"]
            cols = st.columns(len(key_feats))
            for col, f in zip(cols, key_feats):
                values[f] = col.slider(f, -30.0, 15.0, float(round(base[f], 2)), 0.1, key=base_key + "_" + f)
            with st.expander("Autres variables (V1 à V28)"):
                others = [f for f in feats if f.startswith("v") and f not in key_feats]
                grid = st.columns(4)
                for i, f in enumerate(others):
                    values[f] = grid[i % 4].number_input(f, -60.0, 60.0, float(round(base[f], 3)), 0.1,
                                                         key=base_key + "_" + f)

            contrib = {f: c * values[f] / s if s else 0.0 for f, c, s in zip(feats, coefs, std)}
            z = lr["intercept"] + sum(contrib.values())
            proba = 1.0 / (1.0 + math.exp(-z))
            threshold = st.slider("Seuil d'alerte", 0.01, 0.99, float(lr.get("threshold", 0.5)), 0.01)

            c1, c2 = st.columns([1, 2])
            with c1:
                fig = go.Figure(go.Indicator(
                    mode="gauge+number", value=100 * proba, number={"suffix": " %", "valueformat": ".2f"},
                    title={"text": "Probabilité de fraude"},
                    gauge={"axis": {"range": [0, 100]},
                           "bar": {"color": FRAUD_COLOR if proba >= threshold else NORMAL_COLOR},
                           "threshold": {"line": {"color": "black", "width": 3}, "value": 100 * threshold}}))
                fig.update_layout(height=280, margin=dict(l=20, r=20, t=60, b=10))
                st.plotly_chart(fig, width="stretch")
                if proba >= threshold:
                    st.error("ALERTE : transaction à vérifier")
                else:
                    st.success("Transaction acceptée")
            with c2:
                top = sorted(contrib.items(), key=lambda kv: abs(kv[1]), reverse=True)[:10]
                cdf = pd.DataFrame(top, columns=["variable", "contribution"])
                fig = px.bar(cdf, x="contribution", y="variable", orientation="h",
                             color=np.where(cdf["contribution"] > 0, "pousse vers la fraude", "pousse vers normal"),
                             color_discrete_map={"pousse vers la fraude": FRAUD_COLOR, "pousse vers normal": "#126B62"})
                fig.update_layout(title="Ce qui pèse le plus dans la décision", height=340,
                                  yaxis=dict(autorange="reversed"), yaxis_title=None, legend_title=None,
                                  xaxis_title="coefficient × valeur / écart-type")
                st.plotly_chart(fig, width="stretch")
            st.caption("Score = intercept ({:.2f}) + somme des contributions = {:.2f} ; probabilité = 1 / (1 + e^(−score)).".format(
                lr["intercept"], z))

    # ---------- B. Lot note par Spark : Random Forest ----------
    with tab_batch:
        batch = read_csv("a8_new_predictions.csv")
        if batch is None:
            missing("a8_new_predictions.csv", "Lancez dans la VM :")
            st.code("spark-submit --driver-memory 2g scripts/a8_score_new.py --demo 2>&1 | grep \"\\[a8_score\\]\"",
                    language="bash")
        else:
            st.write("Les transactions du fichier ont été déposées dans HDFS, notées par Spark avec le modèle retenu "
                     "(Random Forest + sous-échantillonnage), puis enregistrées dans la table Hive `fraud.new_predictions`.")
            batches = sorted(batch["batch_id"].unique(), reverse=True)
            bid = st.selectbox("Lot", batches)
            b = batch[batch["batch_id"] == bid].copy()
            known = b["true_label"].notna().any()
            alerts = b["alerte"] == "oui"
            c = st.columns(4)
            c[0].metric("Transactions", len(b))
            c[1].metric("Alertes", int(alerts.sum()))
            if known:
                y = b["true_label"].fillna(0).astype(int)
                c[2].metric("Fraudes détectées", "{} / {}".format(int(((y == 1) & alerts).sum()), int((y == 1).sum())))
                c[3].metric("Fausses alertes", int(((y == 0) & alerts).sum()))
                b["réalité"] = np.where(y == 1, "fraude", "normale")
            b = b.sort_values("proba_fraude", ascending=False)
            fig = px.bar(b, x=b["new_id"].astype(str), y="proba_fraude", color="alerte",
                         color_discrete_map={"oui": FRAUD_COLOR, "non": NORMAL_COLOR},
                         hover_data=["amount", "hour_of_day"] + (["réalité"] if known else []),
                         pattern_shape="réalité" if known else None,
                         pattern_shape_map={"fraude": "/", "normale": ""} if known else None)
            fig.add_hline(y=0.5, line_dash="dash", annotation_text="seuil 0,5")
            fig.update_layout(height=380, xaxis_title="Transaction (new_id), triées par probabilité",
                              yaxis_title="Probabilité de fraude", yaxis_range=[0, 1], legend_title=None)
            st.plotly_chart(fig, width="stretch")
            if known:
                st.caption("Rayures : fraudes réelles (colonne Class du fichier d'exemple).")
            show = b[["new_id", "amount", "hour_of_day", "proba_fraude", "alerte"] + (["réalité"] if known else [])]
            st.dataframe(show.style.format({"proba_fraude": "{:.1%}", "amount": "{:.2f}"}),
                         width="stretch", hide_index=True)
            with st.expander("Retrouver ces résultats dans Hive"):
                st.code('beeline -u jdbc:hive2://localhost:10000 -e "SELECT * FROM fraud.new_predictions '
                        "WHERE batch_id = '{}' ORDER BY proba_fraude DESC\"".format(bid), language="bash")


# -------------------------------------------------------------------
# Page 7 : Stockage (partie E)
# -------------------------------------------------------------------
elif page == "Stockage (partie E)":
    st.title("Stockage : formats et Parquet vs HBase")
    bench = read_csv("benchmark_results.csv")
    if bench is None:
        missing("benchmark_results.csv",
                "Quand E aura rempli la table `fraud.benchmark_results`, exportez-la dans la VM avec :")
        st.code('beeline -u jdbc:hive2://localhost:10000 --outputformat=csv2 --silent=true \\\n'
                '  -e "SELECT * FROM fraud.benchmark_results" > results/benchmark_results.csv', language="bash")
        st.write("Colonnes attendues : `test_name, storage, operation, run_number, duration_s, size_mb, row_count`.")
        st.stop()

    timed = bench.dropna(subset=["duration_s"])
    agg = timed.groupby(["test_name", "storage", "operation"], as_index=False)["duration_s"].agg(["median", "min", "max", "count"])
    agg = agg.reset_index() if "storage" not in agg.columns else agg
    tests = sorted(agg["test_name"].unique())
    test_name = st.radio("Comparaison", tests, horizontal=True)
    sel = agg[agg["test_name"] == test_name]
    fig = px.bar(sel, x="operation", y="median", color="storage", barmode="group",
                 error_y=sel["max"] - sel["median"], error_y_minus=sel["median"] - sel["min"],
                 color_discrete_sequence=["#126B62", "#126B62", "#6B817E", FRAUD_COLOR])
    fig.update_layout(height=420, yaxis_title="Durée médiane (s), min–max en barre d'erreur",
                      xaxis_title=None, legend_title=None)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(sel.round(3), width="stretch", hide_index=True)

    if "size_mb" in bench.columns and bench["size_mb"].notna().any():
        st.subheader("Taille sur disque")
        size = bench.dropna(subset=["size_mb"]).groupby("storage", as_index=False)["size_mb"].max()
        fig = px.bar(size, x="storage", y="size_mb", text=size["size_mb"].round(1),
                     color_discrete_sequence=["#6B817E"])
        fig.update_layout(height=340, yaxis_title="Mo", xaxis_title=None)
        st.plotly_chart(fig, width="stretch")
