"""Ajoute secteur et industrie (classification Nasdaq) aux IPO dont le cours est vérifié."""
import os, json, time, requests, pandas as pd
from concurrent.futures import ThreadPoolExecutor
F = "data/historique_ipo_us_2010_2026.csv"; C = "raw/secteurs_cache.json"
m = pd.read_csv(F)
cache = json.load(open(C)) if os.path.exists(C) else {}
def get(tk):
    for k in range(3):
        try:
            r = requests.get(f"https://api.nasdaq.com/api/quote/{tk}/summary?assetclass=stocks",
                             headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"}, timeout=20)
            d = (r.json().get("data") or {}).get("summaryData") or {}
            return tk, [(d.get("Sector") or {}).get("value"), (d.get("Industry") or {}).get("value")]
        except Exception: time.sleep(2)
    return tk, [None, None]
todo = [t for t in m.loc[m.statut_cours == "ok", "ticker_yahoo"].unique() if t not in cache]
with ThreadPoolExecutor(8) as ex:
    for tk, v in ex.map(get, todo): cache[tk] = v
json.dump(cache, open(C, "w"))
m["secteur"] = m.ticker_yahoo.map(lambda t: (cache.get(t) or [None, None])[0])
m["industrie"] = m.ticker_yahoo.map(lambda t: (cache.get(t) or [None, None])[1])
m.loc[m.statut_cours != "ok", ["secteur", "industrie"]] = None
m["tech"] = (m.secteur == "Technology").astype("Int64").where(m.secteur.notna())
m.to_csv(F, index=False)
k = m[m.echantillon_modelisation]
print(k.secteur.isna().mean().round(3)); print(k.groupby("secteur").agg(n=("ticker","size"), med=("rdt_1er_jour","median"), p20=("hausse_sup_20pct","mean")).round(3).sort_values("n", ascending=False))
