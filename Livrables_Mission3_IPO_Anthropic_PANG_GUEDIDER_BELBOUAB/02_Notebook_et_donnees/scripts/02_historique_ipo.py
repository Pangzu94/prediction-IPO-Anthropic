"""Base historique des IPO américaines (2010 -> aujourd'hui) avec rendement du premier jour.

Sources :
  1. Calendrier IPO Nasdaq (api.nasdaq.com) : IPO « priced » mois par mois -> prix d'offre, actions, montant.
  2. Yahoo Finance (yfinance) : ouverture / clôture du 1er jour, clôtures J+5, J+20, J+60, J+120, J+180.
  3. Jay Ritter (IPO-age.xlsx) : année de fondation, VC, double classe, Internet, ADR (jusqu'à 2025).
  4. Jay Ritter (IPOALL.xlsx) : série mensuelle du rendement moyen du 1er jour depuis 1960 (état du marché).
Limite assumée : les sociétés radiées / rachetées ne sont plus sur Yahoo -> biais du survivant (colonne statut_cours).
"""
import time, re, datetime as dt, warnings
import numpy as np, pandas as pd, requests, yfinance as yf
warnings.filterwarnings("ignore")
OUT, RAW = "data", "raw"
# --- Fichiers sources de J. Ritter : fournis dans raw/, retéléchargés s'ils manquent ---
import os as _os, subprocess as _sp, requests as _rq
_RITTER = "https://site.warrington.ufl.edu/ritter/files/"
def source_ritter(nom, pdf=None):
    """Garantit la présence de raw/<nom>. Pour un .txt, télécharge le PDF puis l'extrait avec pdftotext (poppler)."""
    chemin = f"raw/{nom}"
    if _os.path.exists(chemin): return chemin
    _os.makedirs("raw", exist_ok=True)
    cible = f"raw/{pdf}" if pdf else chemin
    if not _os.path.exists(cible):
        open(cible, "wb").write(_rq.get(_RITTER + (pdf or nom), timeout=60).content)
    if pdf:
        try: _sp.run(["pdftotext", "-layout", cible, chemin], check=True)
        except (FileNotFoundError, _sp.CalledProcessError):
            raise SystemExit(f"{chemin} manquant : installez poppler (macOS : brew install poppler) ou reprenez le dossier raw/ de l'archive.")
    return chemin

H = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}

# ---------- 1. Calendrier Nasdaq ----------
import os, pickle
from concurrent.futures import ThreadPoolExecutor
os.makedirs(f"{RAW}/cache_yahoo", exist_ok=True)
CAL = f"{RAW}/nasdaq_calendrier_brut.csv"
def get_month(m):
    for attempt in range(3):
        try:
            j = requests.get(f"https://api.nasdaq.com/api/ipo/calendar?date={m}", headers=H, timeout=30).json()
            pr = (((j or {}).get("data") or {}).get("priced") or {}).get("rows") or []
            return [dict(r, mois_calendrier=str(m)) for r in pr]
        except Exception:
            time.sleep(2)
    return []
if os.path.exists(CAL):
    cal0 = pd.read_csv(CAL, dtype=str)
else:
    months = pd.period_range("2010-01", dt.date.today().strftime("%Y-%m"), freq="M")
    with ThreadPoolExecutor(8) as ex:
        rows = [r for lst in ex.map(get_month, months) for r in lst]
    cal0 = pd.DataFrame(rows); cal0.to_csv(CAL, index=False)
rows = cal0.to_dict("records")
cal = pd.DataFrame(rows).drop_duplicates("dealID")
num = lambda s: pd.to_numeric(s.astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce")
ipo = pd.DataFrame({
    "deal_id": cal["dealID"], "ticker": cal["proposedTickerSymbol"].str.strip(),
    "societe": cal["companyName"].str.strip(), "marche": cal["proposedExchange"],
    "date_ipo": pd.to_datetime(cal["pricedDate"], errors="coerce"),
    "prix_offre": num(cal["proposedSharePrice"]), "actions_offertes": num(cal["sharesOffered"]),
    "montant_leve_usd": num(cal["dollarValueOfSharesOffered"]),
})
# Filtres « IPO opérationnelle » à la Ritter : pas de SPAC / blank check / unités / fonds / prix < 5 $
pat = r"acquisition|acq\b|capital corp|\bspac\b|blank check|trust\b|fund\b|units?\b|merger corp|holdings? corp i+\b"
ipo["est_spac_ou_vehicule"] = ipo["societe"].str.lower().str.contains(pat, regex=True) | ipo["ticker"].str.endswith(("U", ".U"))
ipo["penny_stock"] = ipo["prix_offre"] < 5
# Cotations directes (J. Ritter, Direct-Listings.pdf) : prix de référence, pas un prix d'offre -> exclues de l'échantillon
import re as _re
DL = set(_re.findall(r"\(([A-Z]{1,5})\)\s+(?:20\d{6})", open(source_ritter("direct.txt", "Direct-Listings.pdf")).read()))
ipo["cotation_directe"] = ipo["ticker"].isin(DL)
# Symboles changés depuis l'IPO (sinon absents de Yahoo) : symbole actuel utilisé pour les cours
RENOMMES = {"FB": "META", "SQ": "XYZ", "TWTR": None}
ipo["ticker_yahoo"] = ipo["ticker"].map(lambda t: RENOMMES.get(t, t) if t in RENOMMES else t)
print("IPO Nasdaq calendrier :", len(ipo))

# ---------- 2. Cours Yahoo autour de l'IPO ----------
ipo = ipo.dropna(subset=["ticker", "date_ipo"]).reset_index(drop=True)
HOR = [1, 5, 20, 60, 120, 180]
res = {}
MAXB = int(os.environ.get("MAX_BATCHES", "1000")); nb = 0
for (y, mth), g in ipo.groupby([ipo.date_ipo.dt.year, ipo.date_ipo.dt.month]):
    cf = f"{RAW}/cache_yahoo/{y}-{mth:02d}.pkl"
    if os.path.exists(cf):
        res.update(pickle.load(open(cf, "rb"))); continue
    if nb >= MAXB or not (int(os.environ.get("YMIN", 0)) <= y <= int(os.environ.get("YMAX", 9999))): continue
    nb += 1
    tks = sorted(set(g.ticker_yahoo.dropna()))
    start = dt.date(y, mth, 1) - dt.timedelta(days=5)
    end = (pd.Timestamp(start) + pd.Timedelta(days=300)).date()
    try:
        d = yf.download(tks, start=start, end=min(end, dt.date.today() + dt.timedelta(days=1)),
                        auto_adjust=False, progress=False, group_by="ticker", threads=True, timeout=20)
    except Exception:
        d = pd.DataFrame()
    part = {}
    for _, r in g.iterrows():
        tk = r.ticker_yahoo
        if not isinstance(tk, str): continue
        try:
            s_ = d[tk] if isinstance(d.columns, pd.MultiIndex) else d
            s_ = s_.dropna(subset=["Close"])
        except Exception:
            continue
        s_ = s_[s_.index >= r.date_ipo - pd.Timedelta(days=1)]
        if s_.empty: continue
        first = s_.index[0]
        rec = {"date_1er_cours": first.date(), "ouverture_j1": s_["Open"].iloc[0], "cloture_j1": s_["Close"].iloc[0],
               "volume_j1": s_["Volume"].iloc[0], "plus_haut_j1": s_["High"].iloc[0], "plus_bas_j1": s_["Low"].iloc[0]}
        for h in HOR[1:]:
            rec[f"cloture_j{h}"] = s_["Close"].iloc[h - 1] if len(s_) >= h else np.nan
        part[r.deal_id] = rec
    pickle.dump(part, open(cf, "wb")); res.update(part)
    print(y, mth, len(tks), "tickers", len(part), "trouvés", flush=True)
pending = sum(1 for (y, mth), _ in ipo.groupby([ipo.date_ipo.dt.year, ipo.date_ipo.dt.month])
              if not os.path.exists(f"{RAW}/cache_yahoo/{y}-{mth:02d}.pkl"))
if pending:
    print("lots restants :", pending); raise SystemExit(0)
px = pd.DataFrame.from_dict(res, orient="index"); px.index.name = "deal_id"
ipo = ipo.merge(px.reset_index(), on="deal_id", how="left")
ipo["ecart_jours_1er_cours"] = (pd.to_datetime(ipo["date_1er_cours"]) - ipo["date_ipo"]).dt.days
# un ticker réattribué à une autre société donne un 1er cours très éloigné -> invalide
ok = ipo["ecart_jours_1er_cours"].between(0, 4)
ipo["statut_cours"] = np.where(ipo["cloture_j1"].isna(), "absent_yahoo (radiée/rachetée/renommée ?)",
                       np.where(ok, "ok", "suspect (ticker réattribué ?)"))
for c in ["ouverture_j1", "cloture_j1", "plus_haut_j1", "plus_bas_j1"] + [f"cloture_j{h}" for h in HOR[1:]]:
    ipo.loc[~ok, c] = np.nan
ipo["rdt_1er_jour"] = ipo["cloture_j1"] / ipo["prix_offre"] - 1
ipo["rdt_ouverture"] = ipo["ouverture_j1"] / ipo["prix_offre"] - 1
for h in HOR[1:]:
    ipo[f"rdt_j{h}_vs_offre"] = ipo[f"cloture_j{h}"] / ipo["prix_offre"] - 1
ipo["hausse_sup_20pct"] = (ipo["rdt_1er_jour"] > 0.20).astype("Int64").where(ipo["rdt_1er_jour"].notna())
ipo["capitalisation_offre_usd"] = np.nan  # complétée via Ritter (post-issue shares)

# ---------- 3. Variables Ritter ----------
rit = pd.read_excel(source_ritter("IPO-age.xlsx"))
rit = rit.rename(columns={"offer date": "date_offre_ritter", "Ticker": "ticker", "VC": "vc", "Dual": "double_classe",
                          "Internet": "internet", "Founding": "annee_fondation", "ADR (2=ADR)": "adr",
                          "Post-issue shares": "actions_post_ipo", "Rollup": "rollup"})
rit["date_offre_ritter"] = pd.to_datetime(rit["date_offre_ritter"].astype(str), format="%Y%m%d", errors="coerce")
rit = rit[rit.date_offre_ritter >= "2009-12-01"]
for c in ["vc", "double_classe", "internet", "annee_fondation", "adr", "actions_post_ipo", "rollup"]:
    rit[c] = pd.to_numeric(rit[c], errors="coerce")
m = ipo.merge(rit[["ticker", "date_offre_ritter", "vc", "double_classe", "internet", "annee_fondation", "adr",
                   "actions_post_ipo", "rollup"]], on="ticker", how="left")
m = m[(m.date_offre_ritter.isna()) | ((m.date_offre_ritter - m.date_ipo).dt.days.abs() <= 5)]
m = m.sort_values("date_offre_ritter").drop_duplicates("deal_id")
m["dans_base_ritter"] = m["date_offre_ritter"].notna()
m["age_a_ipo"] = m["date_ipo"].dt.year - m["annee_fondation"].where(m["annee_fondation"] > 1800)
m["capitalisation_offre_usd"] = m["actions_post_ipo"] * m["prix_offre"]
m["annee"] = m["date_ipo"].dt.year; m["mois"] = m["date_ipo"].dt.month

# ---------- 4. État du marché : série mensuelle Ritter + Nasdaq-100 / VIX ----------
a = pd.read_excel(source_ritter("IPOALL.xlsx"), header=None).iloc[:, :6]
a.columns = ["mois", "annee2", "rdt_moyen_1er_jour_pct", "nb_ipo_brut", "nb_ipo_net", "pct_au_dessus_milieu_fourchette"]
a = a[pd.to_numeric(a["mois"], errors="coerce").between(1, 12) & pd.to_numeric(a["annee2"], errors="coerce").notna()].copy()
a["mois"] = a["mois"].astype(int); a["annee2"] = a["annee2"].astype(int)
a["annee"] = np.where(a["annee2"] >= 60, 1900 + a["annee2"], 2000 + a["annee2"])
for c in ["rdt_moyen_1er_jour_pct", "nb_ipo_brut", "nb_ipo_net", "pct_au_dessus_milieu_fourchette"]:
    a[c] = pd.to_numeric(a[c], errors="coerce")
a = a[["annee", "mois", "rdt_moyen_1er_jour_pct", "nb_ipo_brut", "nb_ipo_net", "pct_au_dessus_milieu_fourchette"]]
a.to_csv(f"{OUT}/ritter_ipo_mensuel_1960_2026.csv", index=False)

ndx = yf.download(["^NDX", "^VIX"], start="2009-06-01", auto_adjust=True, progress=False)["Close"]
ndx["ndx_rdt_20j_avant"] = ndx["^NDX"].pct_change(20); ndx["ndx_rdt_60j_avant"] = ndx["^NDX"].pct_change(60)
ndx = ndx.rename(columns={"^VIX": "vix_veille"})[["vix_veille", "ndx_rdt_20j_avant", "ndx_rdt_60j_avant"]].shift(1)
ndx.index = ndx.index.tz_localize(None) if ndx.index.tz is not None else ndx.index
m["date_ipo"] = m["date_ipo"].astype("datetime64[ns]")
ndx.index = ndx.index.astype("datetime64[ns]"); ndx.index.name = "Date"
m = pd.merge_asof(m.sort_values("date_ipo"), ndx.reset_index().rename(columns={"Date": "date_ipo"}).sort_values("date_ipo"),
                  on="date_ipo", direction="backward")
# activité IPO des 3 mois précédents (proxy « marché chaud »), calculée sur le calendrier lui-même
cnt = ipo[~ipo.est_spac_ou_vehicule].set_index("date_ipo").resample("ME").size()
m["nb_ipo_3m_precedents"] = m["date_ipo"].apply(lambda d: cnt[(cnt.index < d.to_period("M").to_timestamp()) &
                                                          (cnt.index >= (d - pd.DateOffset(months=3)))].sum())
m["log_montant_leve"] = np.log(m["montant_leve_usd"])
m.to_csv(f"{OUT}/historique_ipo_us_2010_2026.csv", index=False)
print(m["statut_cours"].value_counts())
print("Échantillon modélisable (hors SPAC, prix >= 5$, cours ok):",
      ((~m.est_spac_ou_vehicule) & (~m.penny_stock) & (m.statut_cours == "ok")).sum())
