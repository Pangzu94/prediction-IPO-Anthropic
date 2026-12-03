"""Collecte des cours quotidiens (Yahoo Finance via yfinance) et des séries FRED.
Mission 3 - IPO d'Anthropic (ANT). Réexécutable : relancer chaque jour pour enrichir ANT.
"""
import io, datetime as dt
import pandas as pd, requests, yfinance as yf

OUT = "data"
START = "2016-01-01"
TODAY = dt.date.today().isoformat()

TICKERS = {
    # cible
    "ANT": ("Anthropic, PBC", "Cible (IPO 19/11/2026)"),
    # comparables cités par le dossier
    "NVDA": ("NVIDIA", "Semi-conducteurs IA"), "MSFT": ("Microsoft", "Hyperscaler / logiciel"),
    "GOOGL": ("Alphabet", "Hyperscaler / modèles IA"), "AMZN": ("Amazon", "Hyperscaler"),
    "AVGO": ("Broadcom", "Semi-conducteurs IA"), "CBRS": ("Cerebras Systems", "IPO IA 2026"),
    # comparables complémentaires
    "AMD": ("Advanced Micro Devices", "Semi-conducteurs IA"), "META": ("Meta Platforms", "Modèles IA"),
    "ORCL": ("Oracle", "Cloud IA"), "PLTR": ("Palantir", "Logiciel IA"),
    "CRWV": ("CoreWeave", "Néo-cloud IA (IPO 2025)"), "SPCX": ("SpaceX", "Méga-IPO 2026"),
    # indices
    "^NDX": ("Nasdaq-100", "Indice"), "^SOX": ("PHLX Semiconductor", "Indice"),
    "^VIX": ("CBOE Volatility Index", "Indice"), "^GSPC": ("S&P 500", "Indice"),
}

rows = []
for tk, (name, group) in TICKERS.items():
    h = yf.Ticker(tk).history(start=START, end=None, auto_adjust=False, actions=False)
    if h.empty:
        print(f"{tk}: aucune donnée (pas encore coté ?)"); continue
    h = h.reset_index()
    h["Date"] = pd.to_datetime(h["Date"]).dt.tz_localize(None).dt.date
    h = h[h["Date"] < dt.date.today()]  # exclut la séance en cours (cotation partielle)
    h.insert(0, "ticker", tk); h.insert(1, "nom", name); h.insert(2, "groupe", group)
    rows.append(h[["ticker", "nom", "groupe", "Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]])
    print(f"{tk}: {len(h)} jours, {h['Date'].min()} -> {h['Date'].max()}")

cours = pd.concat(rows).rename(columns=str.lower).rename(columns={"adj close": "adj_close"})
cours = cours.sort_values(["ticker", "date"])
cours["rendement_log"] = cours.groupby("ticker")["adj_close"].transform(lambda s: (s / s.shift()).apply(lambda x: pd.NA if pd.isna(x) else __import__("math").log(x)))
cours.to_csv(f"{OUT}/cours_quotidiens_long.csv", index=False)
cours.pivot(index="date", columns="ticker", values="adj_close").to_csv(f"{OUT}/cours_ajustes_large.csv")

# Instantané fondamentaux des comparables (multiples, croissance)
snap = []
for tk, (name, group) in TICKERS.items():
    if tk.startswith("^") or tk == "ANT": continue  # ANT : multiples calculés dans ant_operation.csv
    try: i = yf.Ticker(tk).info
    except Exception: i = {}
    snap.append({"ticker": tk, "nom": name, "groupe": group, "date_extraction": TODAY,
                 "capitalisation_usd": i.get("marketCap"), "valeur_entreprise_usd": i.get("enterpriseValue"),
                 "ca_ttm_usd": i.get("totalRevenue"), "croissance_ca_yoy": i.get("revenueGrowth"),
                 "marge_brute": i.get("grossMargins"), "marge_operationnelle": i.get("operatingMargins"),
                 "ev_sur_ca": i.get("enterpriseToRevenue"), "prix_sur_ca": i.get("priceToSalesTrailing12Months"),
                 "per_ttm": i.get("trailingPE"), "beta": i.get("beta")})
pd.DataFrame(snap).to_csv(f"{OUT}/comparables_fondamentaux.csv", index=False)

# FRED (CSV public, sans clé)
FRED = {"DGS10": "Taux du Trésor US à 10 ans (%)", "VIXCLS": "VIX clôture",
        "FEDFUNDS": "Taux effectif des Fed Funds (%, mensuel)", "T10Y2Y": "Écart 10 ans - 2 ans (pts)",
        "NASDAQCOM": "Indice Nasdaq Composite", "BAMLH0A0HYM2": "Spread high yield US (pts)"}
fr = []
for sid, lib in FRED.items():
    r = requests.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd={START}", timeout=60)
    d = pd.read_csv(io.StringIO(r.text)); d.columns = ["date", "valeur"]
    d["valeur"] = pd.to_numeric(d["valeur"], errors="coerce"); d.insert(0, "serie", sid); d.insert(1, "libelle", lib)
    fr.append(d); print(f"FRED {sid}: {len(d)} obs -> {d['date'].max()}")
pd.concat(fr).to_csv(f"{OUT}/fred_macro.csv", index=False)
