"""Yahoo ajuste les cours passés des fractionnements / regroupements d'actions. On « désajuste » les cours
du 1er jour et des horizons J5…J180 en multipliant par le produit des ratios de splits postérieurs à chaque date."""
import os, pickle, numpy as np, pandas as pd, yfinance as yf
from concurrent.futures import ThreadPoolExecutor
F = "data/historique_ipo_us_2010_2026.csv"; C = "raw/splits_cache.pkl"
m = pd.read_csv(F, parse_dates=["date_ipo", "date_1er_cours"])
tks = sorted(m.loc[m.statut_cours == "ok", "ticker_yahoo"].unique())
import requests, time
C = "raw/splits_cache_v2.pkl"
cache = pickle.load(open(C, "rb")) if os.path.exists(C) else {}
def get(tk):
    """API chart de Yahoo, événements de split uniquement ; None si la requête échoue."""
    for k in range(4):
        try:
            r = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{tk}",
                             params={"range": "max", "interval": "3mo", "events": "split"},
                             headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
            if r.status_code == 429: time.sleep(5 * (k + 1)); continue
            res = (r.json().get("chart") or {}).get("result")
            if not res: return tk, None
            ev = (res[0].get("events") or {}).get("splits") or {}
            return tk, pd.Series({pd.to_datetime(v["date"], unit="s"): v["numerator"] / v["denominator"] for v in ev.values()}, dtype=float)
        except Exception:
            time.sleep(2)
    return tk, None
todo = [t for t in tks if cache.get(t) is None]
with ThreadPoolExecutor(4) as ex:
    for tk, s in ex.map(get, todo): cache[tk] = s
pickle.dump(cache, open(C, "wb"))
HOR = [5, 20, 60, 120, 180]
def factor(tk, d):
    s = cache.get(tk)
    if s is None or len(s) == 0: return 1.0
    s.index = pd.to_datetime(s.index).tz_localize(None)
    return float(np.prod(s[s.index > d].values)) if (s.index > d).any() else 1.0
m["facteur_split_post_ipo"] = [factor(t, d) if st == "ok" else np.nan for t, d, st in zip(m.ticker_yahoo, m.date_1er_cours, m.statut_cours)]
m["splits_inconnus"] = [cache.get(t) is None if st == "ok" else np.nan for t, st in zip(m.ticker_yahoo, m.statut_cours)]
for c in ["ouverture_j1", "cloture_j1", "plus_haut_j1", "plus_bas_j1"] + [f"cloture_j{h}" for h in HOR]:
    m[c] = m[c] * m["facteur_split_post_ipo"]   # approximation : un split entre J1 et Jh n'est corrigé qu'au niveau de J1
m["rdt_1er_jour"] = m["cloture_j1"] / m["prix_offre"] - 1
m["rdt_ouverture"] = m["ouverture_j1"] / m["prix_offre"] - 1
for h in HOR: m[f"rdt_j{h}_vs_offre"] = m[f"cloture_j{h}"] / m["prix_offre"] - 1
m["hausse_sup_20pct"] = (m["rdt_1er_jour"] > 0.20).astype("Int64").where(m["rdt_1er_jour"].notna())
# garde-fou : écarts extrêmes restants marqués, pas supprimés
m["rdt_aberrant"] = (m["rdt_1er_jour"] > 5) | (m["rdt_1er_jour"] < -0.9)
m["echantillon_modelisation"] = (m.statut_cours == "ok") & ~m.est_spac_ou_vehicule & ~m.cotation_directe & ~m.penny_stock & ~m.rdt_aberrant & m.rdt_1er_jour.notna()
m.to_csv(F, index=False)
k = m[m.echantillon_modelisation]
print(len(k), k.rdt_1er_jour.describe().round(3).to_dict(), "aberrants:", int(m.rdt_aberrant.sum()))
