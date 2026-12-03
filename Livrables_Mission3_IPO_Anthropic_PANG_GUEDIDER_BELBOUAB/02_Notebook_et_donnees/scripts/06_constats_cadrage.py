"""Constats exploratoires et test de faisabilité qui fondent la fiche de cadrage."""
import pandas as pd, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
m = pd.read_csv("data/historique_ipo_us_2010_2026.csv", parse_dates=["date_ipo", "date_1er_cours"])
k = m[m.echantillon_modelisation].copy()
c = pd.read_csv("data/cours_ajustes_large.csv", parse_dates=["date"]).set_index("date")["^NDX"]
def ndx(d, h):
    i = c.index.searchsorted(d)
    return c.iloc[i + h - 1] / c.iloc[i] - 1 if i + h - 1 < len(c) else np.nan
for h in [20, 120]:
    k[f"exc{h}"] = (k[f"cloture_j{h}"] / k.cloture_j1 - 1) - k.date_1er_cours.apply(lambda d: ndx(d, h))
k["mega"] = k.montant_leve_usd >= 1e9; k["tech"] = (k.secteur == "Technology")
rows = []
for g, s in [("Toutes", k), ("Tech", k[k.tech]), ("Levée ≥ 1 Md$", k[k.mega]), ("Tech et ≥ 1 Md$", k[k.mega & k.tech])]:
    rows.append(dict(groupe=g, n=len(s), med_j1=s.rdt_1er_jour.median(), p20=s.hausse_sup_20pct.mean(),
                     exc20=s.exc20.median(), exc120=s.exc120.median(), part_sous_ndx_120=(s.exc120 < 0).mean()))
print(pd.DataFrame(rows).round(3).to_string())
for col, lab in [("vc", "VC"), ("internet", "Internet")]:
    print(lab, k.groupby(k[col] == 1).agg(n=("ticker", "size"), p20=("hausse_sup_20pct", "mean")).round(3).to_dict())
k["ndxq"] = pd.qcut(k.ndx_rdt_60j_avant, 4, labels=["Q1", "Q2", "Q3", "Q4"])
print("NDX 60j", k.groupby("ndxq").agg(lo=("ndx_rdt_60j_avant", "min"), hi=("ndx_rdt_60j_avant", "max"), p20=("hausse_sup_20pct", "mean")).round(3).to_dict())
k["vixq"] = pd.qcut(k.vix_veille, 4, labels=["Q1", "Q2", "Q3", "Q4"])
print("VIX", k.groupby("vixq").agg(lo=("vix_veille", "min"), hi=("vix_veille", "max"), p20=("hausse_sup_20pct", "mean")).round(3).to_dict())
X = pd.DataFrame({"lm": np.log(k.montant_leve_usd), "p": np.log(k.prix_offre), "vc": (k.vc == 1).astype(int),
                  "dc": (k.double_classe == 1).astype(int), "net": (k.internet == 1).astype(int), "tech": k.tech.astype(int),
                  "vix": k.vix_veille, "n60": k.ndx_rdt_60j_avant, "hot": k.nb_ipo_3m_precedents,
                  "age": np.log1p(k.age_a_ipo.clip(lower=0))}).fillna(0)
y = k.hausse_sup_20pct.astype(int); tr = k.date_ipo < "2023-01-01"
print("train", tr.sum(), "test", (~tr).sum(), "taux test", round(y[~tr].mean(), 3))
for mod in [LogisticRegression(max_iter=3000), RandomForestClassifier(400, min_samples_leaf=10, random_state=0)]:
    mod.fit(X[tr], y[tr]); print(type(mod).__name__, round(roc_auc_score(y[~tr], mod.predict_proba(X[~tr])[:, 1]), 3))
print(k.mega.sum(), k[k.mega].montant_leve_usd.max())
