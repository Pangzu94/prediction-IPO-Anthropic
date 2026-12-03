"""Construit le notebook de la mission 3 (cellules Markdown + code commenté) avec nbformat."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

# =====================================================================================
md(r"""
# Mission 3 – L'introduction en bourse d'Anthropic (ANT)
**Mastère 2 Data & IA · Projet d'analyse sectorielle prédictive · NEXA Digital School**

> **Avertissement.** Exercice pédagogique d'analyse de données. Ce notebook ne constitue ni un conseil en investissement, ni une recommandation d'achat ou de vente de titres.

**Équipe :** Gwanael PANG, Mehdi GUEDIDER, Moufdi BELBOUAB · **Version :** 19 novembre 2026, avant le premier échange d'ANT sur le Nasdaq.

| Section | Contenu |
|---|---|
| 1. Cadrage | Question de décision, question prédictive, hypothèses, métriques |
| 2. Données et nettoyage | Chargement, diagnostic, filtres documentés (journal des décisions), variables |
| 3. Exploration | Rendement du premier jour, tests des hypothèses, comparables cotés |
| 4. Modélisation | 3 modèles de classification + 3 de régression, choix du modèle, **prédiction ANT figée** |
| 5. Évaluation sur le réel | À exécuter dès que le premier cours d'ANT est disponible |
| 6. Conclusions | Réponse au comité, limites |

**Reproductibilité.** Le notebook ne lit que les fichiers du dossier `data/` (produits par les scripts du dossier `scripts/`). Il s'exécute de bout en bout avec *Restart & Run All*.
""")

code(r"""
%pip install numpy pandas scipy matplotlib scikit-learn statsmodels yfinance requests openpyxl beautifulsoup4 lxml jinja2
""")

code(r"""
# ---------------------------------------------------------------------------
# Imports et réglages communs
# ---------------------------------------------------------------------------
import json, hashlib, warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from scipy import stats

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
                              HistGradientBoostingClassifier, HistGradientBoostingRegressor)
from sklearn.metrics import (roc_auc_score, recall_score, precision_score, f1_score, brier_score_loss,
                             roc_curve, mean_absolute_error, mean_squared_error)
from sklearn.inspection import permutation_importance
from sklearn.base import clone
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller, grangercausalitytests
from statsmodels.stats.diagnostic import acorr_ljungbox

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200, "display.max_columns", 40)
plt.rcParams.update({"figure.figsize": (9, 4.5), "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 12, "axes.titleweight": "bold"})

DATA = Path("data")                 # dossier des CSV produits par les scripts de collecte
SEED = 42                           # graine fixe : mêmes résultats à chaque exécution
GRIS, BLEU = "#B8B8B0", "#2878D8"   # gris pour le contexte, bleu pour ce qui concerne ANT
pct = mtick.PercentFormatter(1.0)   # affiche 0.25 sous la forme 25 %
""")

# =====================================================================================
md(r"""
## 1. Cadrage

**Commanditaire.** Comité d'investissement d'une société de gestion européenne, fonds thématique « intelligence artificielle ».

**Question de décision.** Faut-il entrer sur ANT dès les premiers jours de cotation, ou attendre, et avec quel poids d'ici la fin du lock-up (17 mai 2027) ?

**Question prédictive.** À partir des IPO américaines de 2010 à 2026, peut-on prédire, **avant le premier échange**, si une IPO gagne plus de 20 % le premier jour ? Que prédit ce modèle pour ANT, comparé à son premier cours réel ?

| Élément | Choix |
|---|---|
| Cible principale | `hausse_sup_20pct` : 1 si la clôture du 1er jour dépasse le prix d'offre de plus de 20 % (classification binaire) |
| Cible secondaire | `rdt_1er_jour` = clôture J1 / prix d'offre − 1 (régression) |
| Horizon | Clôture du premier jour de cotation |
| Découpage | Entraînement 2010-2022, test 2023-2026 (chronologique, jamais aléatoire) |
| Métrique et seuil | AUC ≥ 0,65 sur le test, contre 0,50 pour un modèle naïf ; rappel des hausses > 20 % ≥ 60 %. Régression : MAE inférieure à celle de la médiane historique |

**Hypothèses (formulées avant l'exploration).**
- **H1 – Taille :** les grosses offres dépassent plus souvent +20 % que les petites.
- **H2 – Secteur :** les IPO technologiques et soutenues par du capital-risque dépassent plus souvent +20 %.
- **H3 – Marché :** un Nasdaq-100 en hausse dans les 60 jours précédents augmente la probabilité d'un premier jour au-dessus de +20 %.
- **H4 – Après le premier jour :** une IPO fait moins bien que le Nasdaq-100 dans les 120 jours qui suivent son premier cours.
- **H5 – Forme du marché (ajoutée en deuxième itération) :** une skewness négative ou une kurtosis élevée des rendements du Nasdaq-100 sur 60 jours réduit la probabilité d'un premier jour au-dessus de +20 %.

**Moments d'ordre 3 et 4.** La skewness et la kurtosis servent trois fois : décrire la cible (section 3.1), décrire le risque des comparables (3.6), et tester deux variables de marché supplémentaires (4.8).
""")

# =====================================================================================
md(r"""
## 2. Données et nettoyage

### 2.1 Chargement des tables
Trois familles de tables, décrites dans l'onglet DICTIONNAIRE du classeur Excel :
- **Opération** : chiffres clés de l'IPO d'ANT tirés du prospectus (SEC EDGAR) ;
- **Cours** : cours quotidiens des comparables et des indices (Yahoo Finance), séries macro (FRED) ;
- **Historique des IPO** : calendrier IPO du Nasdaq croisé avec Yahoo et avec les bases de Jay Ritter.
""")

code(r"""
# Lecture de toutes les tables. Les dates sont converties dès la lecture pour éviter les comparaisons de chaînes.
ipo_brut   = pd.read_csv(DATA / "historique_ipo_us_2010_2026.csv", parse_dates=["date_ipo", "date_1er_cours"])
operation  = pd.read_csv(DATA / "ant_operation.csv")
trim       = pd.read_csv(DATA / "ant_financier_trimestriel.csv")
comparab   = pd.read_csv(DATA / "comparables_fondamentaux.csv")
cours_long = pd.read_csv(DATA / "cours_quotidiens_long.csv", parse_dates=["date"])
cours      = pd.read_csv(DATA / "cours_ajustes_large.csv", parse_dates=["date"]).set_index("date")
ritter_m   = pd.read_csv(DATA / "ritter_ipo_mensuel_1960_2026.csv")
macro      = pd.read_csv(DATA / "fred_macro.csv", parse_dates=["date"])        # taux à 10 ans (DGS10) : section 4.9 et alertes
risques    = pd.read_csv(DATA / "ant_facteurs_risque.csv")                     # facteurs de risque du S-1 : section 6

# Tableau récapitulatif : une ligne par table, avec sa taille.
pd.DataFrame({
    "table": ["historique IPO", "opération ANT", "ANT trimestriel", "comparables", "cours (long)", "cours (large)", "Ritter mensuel", "FRED macro", "risques S-1"],
    "lignes": [len(ipo_brut), len(operation), len(trim), len(comparab), len(cours_long), len(cours), len(ritter_m), len(macro), len(risques)],
    "colonnes": [ipo_brut.shape[1], operation.shape[1], trim.shape[1], comparab.shape[1], cours_long.shape[1], cours.shape[1], ritter_m.shape[1], macro.shape[1], risques.shape[1]],
})
""")

md(r"""
### 2.2 Diagnostic rapide de l'historique des IPO
On vérifie les doublons, les valeurs manquantes des colonnes utiles et la cohérence des dates.
""")

code(r"""
# Doublons : un même deal ne doit apparaître qu'une fois ; un même symbole peut revenir (réattribution), on le compte à part.
print("Doublons de deal_id :", ipo_brut.duplicated("deal_id").sum())
print("Doublons (symbole, date) :", ipo_brut.duplicated(["ticker", "date_ipo"]).sum())

# Taux de valeurs manquantes des colonnes qui serviront à la modélisation.
cols_utiles = ["prix_offre", "montant_leve_usd", "cloture_j1", "rdt_1er_jour", "secteur", "vc",
               "double_classe", "internet", "age_a_ipo", "vix_veille", "ndx_rdt_60j_avant"]
manquants = ipo_brut[cols_utiles].isna().mean().sort_values(ascending=False)
display(manquants.to_frame("part manquante").style.format("{:.0%}"))

# Répartition des statuts de cours : « absent_yahoo » = société radiée, rachetée ou SPAC disparue.
display(ipo_brut["statut_cours"].value_counts().to_frame("nombre d'IPO"))
""")

md(r"""
### 2.3 Filtres documentés et journal des décisions
Chaque filtre est appliqué l'un après l'autre. Pour chacun, on enregistre le problème constaté, la règle, la décision, sa justification métier et le nombre de lignes conservées. Le journal fait partie du livrable.
""")

code(r"""
journal = []   # une entrée par décision de nettoyage

def filtrer(df, masque_a_garder, probleme, regle, decision, justification):
    # Applique un filtre et l'inscrit dans le journal avec le nombre de lignes avant et après.
    apres = df[masque_a_garder].copy()
    journal.append({"problème constaté": probleme, "règle appliquée": regle, "décision": decision,
                    "justification métier": justification, "lignes avant": len(df), "lignes après": len(apres)})
    return apres

d = ipo_brut.copy()
d = filtrer(d, ~d["est_spac_ou_vehicule"], "SPAC, fonds, unités dans le calendrier",
            "Nom ou symbole de véhicule (acquisition, trust, unités…)", "Exclues",
            "Une SPAC n'a pas d'activité : son 1er jour ne dit rien d'une IPO opérationnelle comme ANT")
d = filtrer(d, ~d["cotation_directe"], "Cotations directes (Spotify, Coinbase, Palantir…)",
            "Liste de J. Ritter (Direct-Listings.pdf)", "Exclues",
            "Le « prix » est un prix de référence, pas un prix d'offre : le rendement du 1er jour n'a pas de sens")
d = filtrer(d, ~d["penny_stock"], "Prix d'offre inférieur à 5 $", "prix_offre < 5", "Exclues",
            "Convention académique (Ritter) : micro-capitalisations très spéculatives, sans rapport avec ANT")
d = filtrer(d, d["statut_cours"].eq("ok"), "Cours absent de Yahoo ou symbole réattribué",
            "statut_cours différent de « ok »", "Exclues et signalées",
            "Pas de cours fiable pour calculer la cible. Limite : biais du survivant (les échecs disparaissent)")
n_aberrants = int(d["rdt_aberrant"].astype(bool).sum())   # compté à cette étape (18 dans toute la base, moins après les filtres précédents)
d = filtrer(d, ~d["rdt_aberrant"].astype(bool), "Rendements du 1er jour aberrants",
            "rdt_1er_jour > +500 % ou < −90 % après correction des splits", "Exclues",
            f"Erreurs de cours résiduelles (regroupements d'actions mal corrigés), {n_aberrants} cas")
d = filtrer(d, d["rdt_1er_jour"].notna(), "Cible manquante", "rdt_1er_jour vide", "Exclues", "Pas de cible, pas d'apprentissage")

ipo = d.sort_values("date_ipo").reset_index(drop=True)
# Contrôle : on retrouve exactement l'échantillon préparé par les scripts.
assert len(ipo) == ipo_brut["echantillon_modelisation"].sum(), "Le filtrage ne correspond pas à echantillon_modelisation"

# Décisions qui ne suppriment pas de ligne mais transforment des valeurs : elles vont aussi au journal.
journal += [
    {"problème constaté": "Cours Yahoo ajustés des splits", "règle appliquée": "Produit des ratios de splits postérieurs au 1er jour",
     "décision": "Cours « désajustés » (script 02b)", "justification métier": "Le prix d'offre n'est jamais ajusté : sans correction, la cible est fausse",
     "lignes avant": len(ipo), "lignes après": len(ipo)},
    {"problème constaté": "Variables Ritter (VC, âge, double classe, Internet) absentes pour 2026",
     "règle appliquée": "Base Ritter arrêtée à fin 2025", "décision": "Imputation par la médiane + indicateur de valeur manquante, dans le pipeline",
     "justification métier": "Garder les IPO récentes, les plus proches d'ANT ; la médiane est calculée sur l'entraînement seulement",
     "lignes avant": len(ipo), "lignes après": len(ipo)},
]
journal_df = pd.DataFrame(journal)
journal_df.to_csv("journal_decisions.csv", index=False)   # exporté pour le livrable
journal_df
""")

md(r"""
### 2.3 bis Quantifier le biais du survivant
Plus de la moitié des IPO du calendrier n'ont plus de cours sur Yahoo. On compare notre échantillon à la référence exhaustive de Jay Ritter (toutes les IPO américaines, 2010-2025), année par année.

**Prudence de lecture.** L'écart mélange deux effets : le biais du survivant, et des définitions un peu différentes (Ritter exclut aussi les ADR, les banques et les REIT). Il donne un ordre de grandeur, pas une mesure exacte.
""")

code(r"""
rm_ref = ritter_m[(ritter_m.annee >= 2010) & (ritter_m.annee <= 2025)].dropna(subset=["rdt_moyen_1er_jour_pct", "nb_ipo_net"])
# Moyenne de Ritter pondérée par le nombre d'IPO du mois = moyenne par IPO, comme celle de notre échantillon.
moy_ritter = np.average(rm_ref["rdt_moyen_1er_jour_pct"], weights=rm_ref["nb_ipo_net"]) / 100
ech = ipo[ipo.date_ipo.dt.year <= 2025]
moy_ech = ech["rdt_1er_jour"].mean()
print(f"Rendement moyen du 1er jour, J. Ritter (exhaustif, {int(rm_ref.nb_ipo_net.sum())} IPO) : {moy_ritter:.1%}")
print(f"Rendement moyen du 1er jour, notre échantillon ({len(ech)} IPO)          : {moy_ech:.1%}")
print(f"Écart : {moy_ech - moy_ritter:+.1%} → couverture de {len(ech) / rm_ref.nb_ipo_net.sum():.0%} des IPO de Ritter")

# Les IPO disparues de Yahoo sont-elles différentes ? On compare ce qui est connu pour toutes : la taille de l'offre.
base = ipo_brut[~ipo_brut.est_spac_ou_vehicule & ~ipo_brut.cotation_directe & ~ipo_brut.penny_stock]
print(f"Montant levé médian : {base.loc[base.statut_cours == 'ok', 'montant_leve_usd'].median() / 1e6:.0f} M$ (présentes) "
      f"contre {base.loc[base.statut_cours != 'ok', 'montant_leve_usd'].median() / 1e6:.0f} M$ (disparues)")

par_an = pd.DataFrame({
    "J. Ritter (exhaustif)": rm_ref.groupby("annee").apply(lambda g: np.average(g.rdt_moyen_1er_jour_pct, weights=g.nb_ipo_net) / 100),
    "Notre échantillon": ech.groupby(ech.date_ipo.dt.year)["rdt_1er_jour"].mean()})
ax = par_an.plot(kind="bar", color=[GRIS, BLEU], rot=0, figsize=(10, 4))
ax.yaxis.set_major_formatter(pct)
ax.set_title(f"Notre échantillon sous-estime légèrement le rendement du 1er jour ({moy_ech - moy_ritter:+.1%} sur 2010-2025) : pas de biais optimiste")
ax.set_ylabel("Rendement moyen du 1er jour"); plt.show()
""")

md(r"""
**Lecture.** On aurait pu craindre l'inverse : que les « survivantes » aient eu de meilleurs premiers jours. Ce n'est pas le cas en moyenne. Les IPO disparues sont surtout plus petites, et la taille est déjà une variable du modèle. Le biais du survivant pèse donc davantage sur l'analyse **après** le premier jour (H4) : les sociétés radiées ou en faillite manquent, donc la sous-performance réelle est probablement **plus forte** que celle mesurée.
""")

md(r"""
### 2.4 Variables explicatives
Règle d'or : **n'utiliser que ce qui est connu avant le premier échange**. Le cours d'ouverture, le volume du jour ou les rendements ultérieurs seraient une fuite de données.
""")

code(r"""
# Construction des variables métier.
ipo["log_montant"]  = np.log(ipo["montant_leve_usd"])            # la taille est très asymétrique : on passe au log
ipo["log_prix"]     = np.log(ipo["prix_offre"])                  # un prix d'offre élevé signale souvent une société plus établie
ipo["tech"]         = (ipo["secteur"] == "Technology").astype(int)
ipo["log_age"]      = np.log1p(ipo["age_a_ipo"].clip(lower=0))  # âge à l'IPO (années), log car 1 an ≠ 30 ans de la même façon
for c in ["vc", "double_classe", "internet"]:
    ipo[c] = ipo[c].where(ipo[c].isna(), (ipo[c] == 1).astype(float))   # 1 = oui, 0 = non, NaN = inconnu (gardé tel quel)

VARIABLES = ["log_montant", "log_prix", "tech", "vc", "double_classe", "internet", "log_age",
             "vix_veille", "ndx_rdt_60j_avant", "ndx_rdt_20j_avant", "nb_ipo_3m_precedents"]
CIBLE_CLF, CIBLE_REG = "hausse_sup_20pct", "rdt_1er_jour"

# Garde-fou anti-fuite : aucune variable calculée avec les cours du jour de l'IPO ou après.
interdites = [c for c in ipo.columns if c.startswith(("rdt_", "cloture_", "ouverture_", "plus_", "volume_"))]
assert not set(VARIABLES) & set(interdites), "Fuite de données : une variable utilise un cours postérieur à l'offre"

# Variables de moments du marché (utilisées en section 4.8, hypothèse H5) : skewness et kurtosis des rendements
# quotidiens du Nasdaq-100 sur les 60 séances qui précèdent l'IPO. Décalage d'une séance : valeur connue la veille.
r_ndx_jour = np.log(cours["^NDX"].dropna()).diff()
mom_ndx = pd.DataFrame({"ndx_skew_60j": r_ndx_jour.rolling(60).skew(),
                        "ndx_kurt_60j": r_ndx_jour.rolling(60).kurt()}).shift(1).dropna()
mom_ndx.index = mom_ndx.index.astype("datetime64[ns]")
ipo["date_ipo"] = ipo["date_ipo"].astype("datetime64[ns]")
ipo["_ordre"] = np.arange(len(ipo))          # merge_asof retrie les lignes : on mémorise l'ordre d'origine...
ipo = pd.merge_asof(ipo.sort_values("date_ipo", kind="stable"), mom_ndx.rename_axis("date_ipo").reset_index(),
                    on="date_ipo", direction="backward")
ipo = ipo.sort_values("_ordre").drop(columns="_ordre").reset_index(drop=True)   # ...et on le rétablit (reproductibilité)
VARIABLES_MOMENTS = VARIABLES + ["ndx_skew_60j", "ndx_kurt_60j"]

ipo[VARIABLES_MOMENTS + [CIBLE_CLF, CIBLE_REG]].describe().T.round(3)
""")

# =====================================================================================
md(r"""
## 3. Exploration
Chaque graphique est titré par sa conclusion.

### 3.1 Le rendement du premier jour
""")

code(r"""
r = ipo[CIBLE_REG]
fig, ax = plt.subplots()
ax.hist(r.clip(upper=2), bins=60, color=GRIS)                     # écrêté à +200 % pour la lisibilité (quelques valeurs au-delà)
ax.axvline(0.20, color=BLEU, ls="--"); ax.text(0.22, ax.get_ylim()[1] * 0.9, "seuil +20 %", color=BLEU)
ax.xaxis.set_major_formatter(pct)
ax.set_title(f"La médiane est de +{r.median():.0%}, mais {ipo[CIBLE_CLF].mean():.0%} des IPO dépassent +20 % le premier jour")
ax.set_xlabel("Rendement du premier jour (clôture / prix d'offre − 1)"); ax.set_ylabel("Nombre d'IPO")
plt.show()
print(f"n = {len(r)} · moyenne {r.mean():.1%} · médiane {r.median():.1%} · asymétrie {stats.skew(r):.1f} (forte queue à droite)")
""")

md(r"""
#### Asymétrie (skewness) et aplatissement (kurtosis) de la cible
- **Skewness** (moment d'ordre 3) : 0 pour une loi symétrique. Positive = longue queue à droite (quelques très fortes hausses).
- **Kurtosis en excès** (moment d'ordre 4 moins 3) : 0 pour une loi normale. Positive = queues épaisses, valeurs extrêmes plus fréquentes que prévu.
- **Test de Jarque-Bera** : combine les deux pour tester la normalité (H0 : la loi est normale).

Ces moments guident trois choix de modélisation : la métrique (MAE plutôt que RMSE), le résumé (médiane plutôt que moyenne) et la cible principale (classification plutôt que régression).
""")

code(r"""
def moments(x):
    # Quatre moments + test de normalité de Jarque-Bera. bias=False : estimateurs corrigés (échantillon fini).
    x = pd.Series(x).dropna()
    jb = stats.jarque_bera(x)
    return pd.Series({"n": len(x), "moyenne": x.mean(), "médiane": x.median(), "écart-type": x.std(),
                      "skewness": stats.skew(x, bias=False), "kurtosis (excès)": stats.kurtosis(x, fisher=True, bias=False),
                      "p-value Jarque-Bera": jb.pvalue})

# Moments du rendement brut, de son logarithme (log(1 + r) réduit l'asymétrie), et par sous-groupe.
mom = pd.DataFrame({
    "rendement J1 (toutes)": moments(ipo[CIBLE_REG]),
    "log(1 + rendement J1)": moments(np.log1p(ipo[CIBLE_REG])),
    "tech": moments(ipo.loc[ipo.tech == 1, CIBLE_REG]),
    "hors tech": moments(ipo.loc[ipo.tech == 0, CIBLE_REG]),
    "levée ≥ 1 Md$": moments(ipo.loc[ipo.montant_leve_usd >= 1e9, CIBLE_REG]),
    "2010-2022": moments(ipo.loc[ipo.date_ipo < "2023-01-01", CIBLE_REG]),
    "2023-2026": moments(ipo.loc[ipo.date_ipo >= "2023-01-01", CIBLE_REG]),
}).T
display(mom.style.format({"n": "{:.0f}", "moyenne": "{:.1%}", "médiane": "{:.1%}", "écart-type": "{:.1%}",
                          "skewness": "{:.2f}", "kurtosis (excès)": "{:.1f}", "p-value Jarque-Bera": "{:.1e}"}))

# Diagramme quantile-quantile : si la loi était normale, les points suivraient la droite.
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for a, (x, nom) in zip(ax, [(ipo[CIBLE_REG], "rendement J1"), (np.log1p(ipo[CIBLE_REG]), "log(1 + rendement J1)")]):
    (osm, osr), (pente, orig, _) = stats.probplot(x, dist="norm")
    a.scatter(osm, osr, s=6, color=GRIS); a.plot(osm, pente * osm + orig, color=BLEU)
    a.set_title(f"{nom} : skewness {stats.skew(x, bias=False):.1f}, kurtosis {stats.kurtosis(x, bias=False):.1f}")
    a.set_xlabel("Quantiles d'une loi normale"); a.set_ylabel("Quantiles observés")
fig.suptitle("Le rendement du 1er jour n'est pas normal : queue droite très épaisse, que le log atténue sans l'effacer", fontweight="bold")
plt.tight_layout(); plt.show()
""")

md(r"""
**Lecture.** La moyenne est tirée vers le haut par quelques IPO qui doublent ou triplent : la médiane décrit mieux l'IPO typique. Avec une kurtosis aussi forte, la RMSE serait dominée par une poignée de valeurs extrêmes : on évalue la régression par la MAE. C'est aussi pourquoi la cible principale est binaire (> +20 % ou non), bien plus robuste à ces extrêmes.
""")

md(r"""
### 3.2 Les décennies : la sous-évaluation des IPO est durable, et plus forte que jamais
Série mensuelle de Jay Ritter (rendement moyen du premier jour de toutes les IPO américaines depuis 1960), regroupée par décennie.
""")

code(r"""
rm = ritter_m.dropna(subset=["rdt_moyen_1er_jour_pct", "nb_ipo_net"]).copy()
rm["decennie"] = (rm["annee"] // 10 * 10).astype(str) + "s"
# Moyenne pondérée par le nombre d'IPO du mois : un mois à 50 IPO pèse plus qu'un mois à 2.
dec = rm.groupby("decennie").apply(lambda g: np.average(g["rdt_moyen_1er_jour_pct"], weights=g["nb_ipo_net"].clip(lower=1)) / 100)
fig, ax = plt.subplots()
cols = [BLEU if k == dec.index[-1] else GRIS for k in dec.index]
ax.bar(dec.index, dec.values, color=cols)
for i, v in enumerate(dec.values): ax.text(i, v + 0.005, f"{v:.0%}", ha="center")
ax.yaxis.set_major_formatter(pct)
ax.set_title(f"Le gain moyen du 1er jour n'a jamais été aussi élevé que dans les {dec.index[-1]} ({dec.iloc[-1]:.0%})")
ax.set_ylabel("Rendement moyen du 1er jour")
plt.show()
""")

md(r"""
### 3.3 Test des hypothèses H1 à H3
Pour chaque facteur, on compare la part d'IPO au-dessus de +20 % entre deux groupes, avec un test du χ² d'indépendance. Les seuils du Nasdaq-100 et du VIX sont les quartiles extrêmes de l'échantillon.
""")

code(r"""
q_ndx = ipo["ndx_rdt_60j_avant"].quantile([0.25, 0.75]).values
groupes = {   # facteur : (nom du groupe « bas », masque bas, nom du groupe « haut », masque haut)
    "H1 Taille":      ("Levée < 100 M$", ipo.montant_leve_usd < 1e8, "Levée ≥ 1 Md$", ipo.montant_leve_usd >= 1e9),
    "H2 Secteur":     ("Hors tech", (ipo.tech == 0) & ipo.secteur.notna(), "Technologie", ipo.tech == 1),   # secteur inconnu exclu
    "H2 Financement": ("Sans capital-risque", ipo.vc == 0, "Avec capital-risque", ipo.vc == 1),
    "H3 Nasdaq-100 60 j": (f"< {q_ndx[0]:+.1%}", ipo.ndx_rdt_60j_avant < q_ndx[0], f"> {q_ndx[1]:+.1%}", ipo.ndx_rdt_60j_avant > q_ndx[1]),
}
lignes = []
for facteur, (lb, mb, lh, mh) in groupes.items():
    yb, yh = ipo.loc[mb, CIBLE_CLF], ipo.loc[mh, CIBLE_CLF]
    table = [[yb.sum(), len(yb) - yb.sum()], [yh.sum(), len(yh) - yh.sum()]]   # tableau de contingence 2×2
    chi2, p, _, _ = stats.chi2_contingency(table)
    lignes.append({"facteur": facteur, "groupe bas": lb, "n bas": len(yb), "% > 20 % (bas)": yb.mean(),
                   "groupe haut": lh, "n haut": len(yh), "% > 20 % (haut)": yh.mean(), "p-value χ²": p,
                   "verdict (5 %)": "confirmée" if (p < 0.05 and yh.mean() > yb.mean()) else "non confirmée"})
tests = pd.DataFrame(lignes)
tests.style.format({"% > 20 % (bas)": "{:.0%}", "% > 20 % (haut)": "{:.0%}", "p-value χ²": "{:.1e}"})
""")

code(r"""
# Même information en graphique : barres horizontales, le groupe qui ressemble à ANT en bleu.
fig, ax = plt.subplots(figsize=(9, 4.8))
etiquettes, valeurs, couleurs = [], [], []
profil_ant = {"H1 Taille": "haut", "H2 Secteur": "haut", "H2 Financement": "haut", "H3 Nasdaq-100 60 j": "bas"}
for _, l in tests.iloc[::-1].iterrows():
    for cote in ["haut", "bas"]:
        etiquettes.append(f"{l['facteur']} · {l['groupe ' + cote]}")
        valeurs.append(l[f"% > 20 % ({cote})"])
        couleurs.append(BLEU if profil_ant[l["facteur"]] == cote else GRIS)
ax.barh(etiquettes, valeurs, color=couleurs)
ax.axvline(ipo[CIBLE_CLF].mean(), color="grey", ls="--"); ax.xaxis.set_major_formatter(pct)
for i, v in enumerate(valeurs): ax.text(v + 0.005, i, f"{v:.0%}", va="center")
ax.set_xlim(0, max(valeurs) * 1.15)
ax.set_title("ANT (en bleu) a le profil des IPO qui montent le plus, sauf pour la tendance du marché")
ax.set_xlabel("Part des IPO qui gagnent plus de 20 % le 1er jour (pointillés : ensemble)")
plt.show()
""")

md(r"""
### 3.4 H4 : que se passe-t-il après le premier jour ?
On mesure le rendement **depuis la première clôture** (ce qu'obtient un fonds qui achète en bourse, pas au prix d'offre) moins celui du Nasdaq-100 sur la même période. Test de Wilcoxon : la médiane de cet écart est-elle négative ?
""")

code(r"""
ndx = cours["^NDX"].dropna()

def rdt_ndx(date_depart, h):
    # Rendement du Nasdaq-100 sur h séances à partir de la séance du premier cours de l'IPO.
    i = ndx.index.searchsorted(date_depart)
    return ndx.iloc[i + h - 1] / ndx.iloc[i] - 1 if i + h - 1 < len(ndx) else np.nan

for h in [20, 60, 120]:
    ipo[f"exces_{h}j"] = (ipo[f"cloture_j{h}"] / ipo["cloture_j1"] - 1) - ipo["date_1er_cours"].apply(lambda dt: rdt_ndx(dt, h))

grp = {"Toutes": ipo, "Tech": ipo[ipo.tech == 1], "Levée ≥ 1 Md$": ipo[ipo.montant_leve_usd >= 1e9],
       "Tech et ≥ 1 Md$": ipo[(ipo.tech == 1) & (ipo.montant_leve_usd >= 1e9)]}
res = []
for nom, g in grp.items():
    for h in [20, 60, 120]:
        x = g[f"exces_{h}j"].dropna()
        p = stats.wilcoxon(x, alternative="less").pvalue if len(x) > 10 else np.nan   # H0 : médiane ≥ 0
        res.append({"groupe": nom, "horizon": f"{h} j", "n": len(x), "écart médian vs Nasdaq-100": x.median(),
                    "part sous le Nasdaq-100": (x < 0).mean(), "p-value (médiane < 0)": p})
h4 = pd.DataFrame(res)
display(h4.style.format({"écart médian vs Nasdaq-100": "{:+.1%}", "part sous le Nasdaq-100": "{:.0%}", "p-value (médiane < 0)": "{:.1e}"}))

piv = h4.pivot(index="horizon", columns="groupe", values="écart médian vs Nasdaq-100").loc[["20 j", "60 j", "120 j"], list(grp)]
ax = piv.plot(kind="bar", color=[GRIS, "#8C8C84", "#5E5E58", BLEU], rot=0)
ax.axhline(0, color="black", lw=0.8); ax.yaxis.set_major_formatter(pct)
ax.set_title(f"Après le 1er jour, l'IPO médiane perd {-piv.loc['120 j', 'Toutes']:.0%} face au Nasdaq-100 en 120 séances")
ax.set_ylabel("Écart médian vs Nasdaq-100 (depuis la 1re clôture)"); ax.set_xlabel("")
plt.show()
""")

md(r"""
#### Une distribution « billet de loterie »
Si l'IPO médiane perd face au Nasdaq-100, pourquoi les investisseurs continuent-ils d'en acheter ? La réponse est dans la skewness : quelques IPO font des multiples, ce qui rend la moyenne bien supérieure à la médiane. Un fonds qui achète toutes les IPO gagne parfois en moyenne ; un fonds qui en achète une seule perd le plus souvent.
""")

code(r"""
x = ipo["exces_120j"].dropna()
mom_h4 = pd.DataFrame({nom: moments(g["exces_120j"]) for nom, g in grp.items()}).T
display(mom_h4.style.format({"n": "{:.0f}", "moyenne": "{:+.1%}", "médiane": "{:+.1%}", "écart-type": "{:.1%}",
                             "skewness": "{:.2f}", "kurtosis (excès)": "{:.1f}", "p-value Jarque-Bera": "{:.1e}"}))
fig, ax = plt.subplots()
ax.hist(x.clip(-1, 2), bins=70, color=GRIS)
ax.axvline(x.median(), color=BLEU, label=f"médiane {x.median():+.0%}")
ax.axvline(x.mean(), color="black", ls="--", label=f"moyenne {x.mean():+.0%}")
ax.xaxis.set_major_formatter(pct); ax.legend()
ax.set_title(f"À 120 séances, la majorité des IPO perd face au Nasdaq-100, mais la queue droite (skewness {stats.skew(x, bias=False):.1f}) remonte la moyenne")
ax.set_xlabel("Écart de rendement vs Nasdaq-100 sur 120 séances, depuis la 1re clôture (écrêté à −100 % / +200 %)")
plt.show()
""")

md(r"""
### 3.5 ANT face aux valeurs de l'IA déjà cotées
Multiples de valorisation (capitalisation / chiffre d'affaires des 12 derniers mois) et volatilité récente. Pour ANT, la capitalisation est estimée au prix d'offre de 83 $ (voir `ant_operation.csv`).
""")

code(r"""
op = operation.set_index("indicateur")["valeur"]
capi_ant = float(op["capitalisation_au_prix_offre_musd_estim"]) * 1e6
ca_ttm_ant = float(op["ca_ttm_t3_2026_musd"]) * 1e6
croiss_ant = trim["chiffre_affaires"].iloc[-1] / trim["chiffre_affaires"].iloc[-5] - 1   # T3 2026 vs T3 2025

mult = comparab[["ticker", "nom", "prix_sur_ca", "croissance_ca_yoy"]].dropna().copy()
mult = pd.concat([mult, pd.DataFrame([{"ticker": "ANT", "nom": "Anthropic (au prix d'offre)",
                                       "prix_sur_ca": capi_ant / ca_ttm_ant, "croissance_ca_yoy": croiss_ant}])])
mult = mult.sort_values("prix_sur_ca")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
c = [BLEU if t == "ANT" else GRIS for t in mult.ticker]
ax[0].barh(mult.ticker, mult.prix_sur_ca, color=c)
for i, v in enumerate(mult.prix_sur_ca): ax[0].text(v + 0.5, i, f"{v:.0f}x", va="center")
ax[0].set_title("Capitalisation / CA sur 12 mois")
# Croissance en échelle log : ANT (+1 100 %) écraserait sinon toutes les autres valeurs.
ax[1].scatter(mult.croissance_ca_yoy.clip(lower=0.01), mult.prix_sur_ca, color=c)
decalage = {"GOOGL": (-46, 2), "META": (4, -2), "ORCL": (4, -12)}   # écarte les étiquettes qui se chevauchent
for _, l in mult.iterrows():
    ax[1].annotate(l.ticker, (max(l.croissance_ca_yoy, 0.01), l.prix_sur_ca), xytext=decalage.get(l.ticker, (4, 2)), textcoords="offset points")
ax[1].set_xscale("log"); ax[1].xaxis.set_major_formatter(pct)
ax[1].set_xlabel("Croissance du CA sur un an (échelle log)"); ax[1].set_title("Multiple vs croissance")
fig.suptitle(f"ANT se paie {capi_ant / ca_ttm_ant:.0f} fois son CA, mais sa croissance ({croiss_ant:.0%}) est hors norme", fontweight="bold")
plt.tight_layout(); plt.show()
mult.round(3)
""")

code(r"""
# Volatilité annualisée des comparables : écart-type des rendements quotidiens × √252.
rend = np.log(cours / cours.shift(1))
vol = pd.DataFrame({"sur 60 séances": rend.tail(60).std() * np.sqrt(252),
                    "sur 1 an": rend.tail(252).std() * np.sqrt(252)}).drop(index=["^VIX"], errors="ignore").dropna(how="all")
vol = vol.sort_values("sur 60 séances")
ax = vol.plot(kind="barh", color=["#5E5E58", GRIS], figsize=(9, 5))
ax.xaxis.set_major_formatter(pct)
ax.set_title(f"La volatilité récente des comparables IA dépasse celle du Nasdaq-100 ({vol.loc['^NDX', 'sur 60 séances']:.0%})")
plt.show()
""")

md(r"""
### 3.6 Les queues épaisses des valeurs de l'IA
La volatilité ne suffit pas à décrire le risque : deux titres de même volatilité peuvent avoir des krachs plus ou moins fréquents. On mesure sur les rendements quotidiens (log) depuis 2016 :
- la **skewness** (une valeur négative signale des baisses brutales plus marquées que les hausses) ;
- la **kurtosis en excès** ;
- la fréquence des journées au-delà de 3 écarts-types, comparée aux 0,27 % attendus avec une loi normale.

Ces mesures fixent les **indicateurs d'alerte** du comité et le choix de tests non paramétriques dans l'étude d'événement. Attention : CBRS, SPCX et CRWV n'ont que 100 à 400 séances, leurs moments d'ordre 3 et 4 sont très imprécis.
""")

code(r"""
rend_q = np.log(cours / cours.shift(1)).drop(columns=["^VIX"], errors="ignore")
queues = []
for t in rend_q.columns:
    x = rend_q[t].dropna()
    z = (x - x.mean()) / x.std()
    queues.append({"titre": t, "séances": len(x), "skewness": stats.skew(x, bias=False),
                   "kurtosis (excès)": stats.kurtosis(x, bias=False), "jours au-delà de 3 σ": (z.abs() > 3).mean(),
                   "pire séance": x.min(), "meilleure séance": x.max()})
queues = pd.DataFrame(queues).set_index("titre").sort_values("kurtosis (excès)")
display(queues.style.format({"séances": "{:.0f}", "skewness": "{:.2f}", "kurtosis (excès)": "{:.1f}",
                             "jours au-delà de 3 σ": "{:.2%}", "pire séance": "{:.1%}", "meilleure séance": "{:.1%}"}))

fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
ax[0].barh(queues.index, queues["kurtosis (excès)"], color=[BLEU if t in ("^NDX", "^SOX") else GRIS for t in queues.index])
ax[0].set_title("Kurtosis en excès (loi normale = 0)")
ax[1].barh(queues.index, queues["jours au-delà de 3 σ"], color=[BLEU if t in ("^NDX", "^SOX") else GRIS for t in queues.index])
ax[1].axvline(0.0027, color="black", ls="--"); ax[1].text(0.0029, 0, "loi normale : 0,27 %", fontsize=8)
ax[1].xaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=1)); ax[1].set_title("Part des séances au-delà de 3 écarts-types")
fig.suptitle(f"Les séances extrêmes sont {queues['jours au-delà de 3 σ'].median() / 0.0027:.0f} fois plus fréquentes que ne le prévoit une loi normale", fontweight="bold")
plt.tight_layout(); plt.show()
""")

md(r"""
#### Le marché la veille de l'IPO : moments glissants du Nasdaq-100
Skewness et kurtosis calculées sur les 60 dernières séances, au jour le jour. Elles décrivent l'état de stress du marché au moment où ANT arrive, et deviennent des variables candidates du modèle (hypothèse H5, section 4.8).
""")

code(r"""
r_ndx = np.log(cours["^NDX"].dropna()).diff()
sk60, ku60 = r_ndx.rolling(60).skew(), r_ndx.rolling(60).kurt()   # pandas : estimateurs corrigés, kurtosis en excès
fig, ax = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
ax[0].plot(sk60, color=GRIS, lw=0.8); ax[0].axhline(0, color="black", lw=0.6)
ax[0].scatter(sk60.index[-1], sk60.iloc[-1], color=BLEU, zorder=3); ax[0].set_ylabel("Skewness 60 j")
ax[1].plot(ku60, color=GRIS, lw=0.8); ax[1].axhline(0, color="black", lw=0.6)
ax[1].scatter(ku60.index[-1], ku60.iloc[-1], color=BLEU, zorder=3); ax[1].set_ylabel("Kurtosis 60 j")
pc_sk, pc_ku = (sk60.dropna() <= sk60.iloc[-1]).mean(), (ku60.dropna() <= ku60.iloc[-1]).mean()
fig.suptitle(f"Veille de l'IPO (point bleu) : skewness {sk60.iloc[-1]:+.2f} ({pc_sk * 100:.0f}e centile depuis 2016), "
             f"kurtosis {ku60.iloc[-1]:.1f} ({pc_ku * 100:.0f}e centile) : un marché sous tension", fontweight="bold")
plt.tight_layout(); plt.show()
""")

# =====================================================================================
md(r"""
## 4. Modélisation

### 4.1 Découpage chronologique
On entraîne sur les IPO de 2010 à 2022 et on teste sur celles de 2023 à 2026. Un découpage aléatoire mélangerait passé et futur : le modèle « verrait » des conditions de marché postérieures aux IPO qu'il prédit.
""")

code(r"""
train = ipo[ipo.date_ipo < "2023-01-01"].sort_values("date_ipo")
test  = ipo[ipo.date_ipo >= "2023-01-01"].sort_values("date_ipo")
X_tr, X_te = train[VARIABLES], test[VARIABLES]
y_tr, y_te = train[CIBLE_CLF].astype(int), test[CIBLE_CLF].astype(int)
print(f"Entraînement : {len(train)} IPO ({y_tr.mean():.0%} au-dessus de +20 %) · Test : {len(test)} IPO ({y_te.mean():.0%})")
print("Le taux de hausses > 20 % baisse sur la période de test : un bon modèle doit le capter via les variables de marché.")
""")

md(r"""
### 4.2 Trois modèles de classification, comparés à un modèle naïf
- **Modèle naïf** : prédit toujours le taux moyen de l'entraînement (AUC = 0,50 par construction).
- **Régression logistique** : simple et interprétable, chaque coefficient se lit comme un effet.
- **Forêt aléatoire** : capte les interactions et les effets non linéaires.
- **Gradient boosting** : souvent le plus performant sur des données tabulaires.

Les valeurs manquantes sont imputées **dans** le pipeline : la médiane est apprise sur l'entraînement seulement. Les hyperparamètres sont choisis par validation croisée chronologique (`TimeSeriesSplit`, 5 plis) sur l'entraînement.
""")

code(r"""
def pipeline(modele):
    # Imputation par la médiane + indicateur « valeur manquante », puis standardisation, puis le modèle.
    return Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                     ("echelle", StandardScaler()), ("modele", modele)])

cv = TimeSeriesSplit(n_splits=5)   # chaque pli valide sur une période postérieure à celle d'apprentissage
candidats = {
    "Régression logistique": (pipeline(LogisticRegression(max_iter=5000)),
                              {"modele__C": [0.01, 0.1, 1, 10]}),
    "Forêt aléatoire":       (pipeline(RandomForestClassifier(n_estimators=400, random_state=SEED, n_jobs=-1)),
                              {"modele__min_samples_leaf": [5, 10, 20], "modele__max_depth": [4, 8, None]}),
    "Gradient boosting":     (pipeline(HistGradientBoostingClassifier(random_state=SEED)),
                              {"modele__learning_rate": [0.03, 0.1], "modele__max_depth": [2, 3], "modele__max_iter": [100, 300]}),
}
modeles, auc_cv = {}, {}
for nom, (pipe, grille) in candidats.items():
    gs = GridSearchCV(pipe, grille, cv=cv, scoring="roc_auc", n_jobs=-1).fit(X_tr, y_tr)
    modeles[nom], auc_cv[nom] = gs.best_estimator_, gs.best_score_
    print(f"{nom:24s} AUC en validation croisée = {gs.best_score_:.3f} · paramètres {gs.best_params_}")
modeles["Modèle naïf"] = DummyClassifier(strategy="prior").fit(X_tr, y_tr)
""")

md(r"""
### 4.3 Choix du seuil de décision
Un modèle donne une probabilité ; il faut un seuil pour dire « hausse > 20 % ». On le fixe **sur l'entraînement**, avec des prédictions hors échantillon (chaque pli prédit une période qu'il n'a pas vue), au niveau qui atteint un rappel de 60 %. Fixer le seuil sur le test serait une fuite.
""")

code(r"""
def seuil_rappel(modele, cible_rappel=0.60):
    # Prédictions hors échantillon sur l'entraînement, pli par pli, puis plus haut seuil qui garde un rappel ≥ 60 %.
    probas, verites = [], []
    for i_app, i_val in cv.split(X_tr):
        m = clone(modele).fit(X_tr.iloc[i_app], y_tr.iloc[i_app])
        probas.append(m.predict_proba(X_tr.iloc[i_val])[:, 1]); verites.append(y_tr.iloc[i_val])
    p, v = np.concatenate(probas), np.concatenate(verites)
    for s in np.arange(0.9, 0.0, -0.01):
        if recall_score(v, p >= s) >= cible_rappel:
            return round(float(s), 2)
    return 0.5

seuils = {nom: seuil_rappel(m) for nom, m in modeles.items() if nom != "Modèle naïf"}
seuils["Modèle naïf"] = 0.5
seuils
""")

md(r"""
### 4.4 Comparaison sur la période de test (2023-2026)
On compare aussi l'AUC d'entraînement et de test : un grand écart signale un sur-apprentissage.
""")

code(r"""
lignes = []
for nom, m in modeles.items():
    p_te, p_tr = m.predict_proba(X_te)[:, 1], m.predict_proba(X_tr)[:, 1]
    y_hat = (p_te >= seuils[nom]).astype(int)
    lignes.append({"modèle": nom, "AUC validation croisée": auc_cv.get(nom, 0.5),
                   "AUC entraînement": roc_auc_score(y_tr, p_tr), "AUC test": roc_auc_score(y_te, p_te),
                   "seuil": seuils[nom], "rappel test": recall_score(y_te, y_hat), "précision test": precision_score(y_te, y_hat, zero_division=0),
                   "F1 test": f1_score(y_te, y_hat), "Brier test": brier_score_loss(y_te, p_te)})
comparaison = pd.DataFrame(lignes).set_index("modèle")
comparaison.round(3)
""")

code(r"""
fig, ax = plt.subplots(figsize=(6, 5))
for nom, m in modeles.items():
    fpr, tpr, _ = roc_curve(y_te, m.predict_proba(X_te)[:, 1])
    ax.plot(fpr, tpr, label=f"{nom} (AUC {comparaison.loc[nom, 'AUC test']:.2f})",
            color=GRIS if nom == "Modèle naïf" else None, ls="--" if nom == "Modèle naïf" else "-")
ax.set_xlabel("Taux de fausses alertes"); ax.set_ylabel("Rappel (hausses > 20 % détectées)")
meilleur_test = comparaison.drop("Modèle naïf")["AUC test"].idxmax()
ax.set_title(f"Les trois modèles battent le hasard ; le meilleur atteint une AUC de {comparaison['AUC test'].max():.2f}")
ax.legend(fontsize=8); plt.show()
""")

md(r"""
**Règle de choix.** Le modèle retenu est celui qui a la meilleure AUC **en validation croisée** (sur l'entraînement), et non sur le test : choisir sur le test reviendrait à l'utiliser pour l'apprentissage. Le test sert seulement à mesurer la performance finale. À AUC proche (écart < 0,02), on préfère le modèle le plus interprétable.
""")

code(r"""
cv_tri = pd.Series(auc_cv).sort_values(ascending=False)
retenu = cv_tri.index[0]
if retenu != "Régression logistique" and cv_tri[retenu] - auc_cv["Régression logistique"] < 0.02:
    retenu = "Régression logistique"     # quasi-égalité : on garde le plus lisible pour le comité
modele_retenu = modeles[retenu]
print(f"Modèle retenu : {retenu} · AUC test {comparaison.loc[retenu, 'AUC test']:.3f} · seuil {seuils[retenu]}")
print("Objectif AUC ≥ 0,65 :", "atteint" if comparaison.loc[retenu, "AUC test"] >= 0.65 else "non atteint")
""")

md(r"""
### 4.5 Facteurs qui comptent
Importance par permutation sur le test : de combien l'AUC baisse si l'on mélange une variable au hasard. Plus la baisse est forte, plus le modèle s'appuie sur cette variable.
""")

code(r"""
imp = permutation_importance(modele_retenu, X_te, y_te, scoring="roc_auc", n_repeats=30, random_state=SEED)
imp = pd.Series(imp.importances_mean, index=VARIABLES).sort_values()
noms_fr = {"log_montant": "Taille de l'offre", "log_prix": "Prix d'offre", "tech": "Secteur tech", "vc": "Capital-risque",
           "double_classe": "Double classe d'actions", "internet": "Activité Internet", "log_age": "Âge de la société",
           "vix_veille": "VIX la veille", "ndx_rdt_60j_avant": "Nasdaq-100 sur 60 j", "ndx_rdt_20j_avant": "Nasdaq-100 sur 20 j",
           "nb_ipo_3m_precedents": "Nb d'IPO des 3 mois précédents"}
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.barh([noms_fr[v] for v in imp.index], imp.values, color=[BLEU if v == imp.idxmax() else GRIS for v in imp.index])
ax.set_xlabel("Baisse d'AUC quand la variable est brouillée")
ax.set_title(f"Premier facteur du modèle retenu ({retenu}) : {noms_fr[imp.idxmax()].lower()}")
plt.show()

if retenu == "Régression logistique":
    # Coefficients standardisés : effet d'un écart-type de la variable sur la cote (log-odds) de dépasser +20 %.
    coefs = modele_retenu.named_steps["modele"].coef_[0][:len(VARIABLES)]
    display(pd.Series(coefs, index=[noms_fr[v] for v in VARIABLES]).sort_values().to_frame("coefficient standardisé").round(3))
""")

md(r"""
### 4.6 Cible secondaire : le rendement du premier jour (régression)
Même découpage. Référence : prédire toujours la médiane de l'entraînement. La MAE (erreur absolue moyenne) se lit en points de rendement.
""")

code(r"""
yr_tr, yr_te = train[CIBLE_REG], test[CIBLE_REG]
regs = {
    "Médiane (référence)":  DummyRegressor(strategy="median"),
    "Régression Ridge":     pipeline(Ridge(alpha=10)),
    "Forêt aléatoire":      pipeline(RandomForestRegressor(n_estimators=400, min_samples_leaf=20, random_state=SEED, n_jobs=-1)),
    "Gradient boosting":    pipeline(HistGradientBoostingRegressor(loss="absolute_error", max_depth=3, learning_rate=0.05, random_state=SEED)),
}
lignes = []
for nom, m in regs.items():
    m.fit(X_tr, yr_tr); pr = m.predict(X_te)
    lignes.append({"modèle": nom, "MAE test": mean_absolute_error(yr_te, pr),
                   "RMSE test": mean_squared_error(yr_te, pr) ** 0.5, "MAE entraînement": mean_absolute_error(yr_tr, m.predict(X_tr))})
comp_reg = pd.DataFrame(lignes).set_index("modèle")
display(comp_reg.style.format("{:.1%}"))
gain = 1 - comp_reg["MAE test"].drop("Médiane (référence)").min() / comp_reg.loc["Médiane (référence)", "MAE test"]
print(f"Meilleur gain de MAE face à la médiane : {gain:.0%}. Le rendement exact reste très difficile à prédire.")
""")

md(r"""
### 4.7 Prédiction pour ANT, figée avant le premier échange
Les variables d'ANT sont toutes connues au 18 novembre 2026 au soir. On les calcule **exactement comme pour l'historique**, puis on enregistre la prédiction dans `prediction_ANT_figee.json` avec l'heure et une empreinte (hash). Si le fichier existe déjà, on le relit sans l'écraser : la prédiction reste celle faite à l'aveugle.

**Hypothèses de codage pour ANT** (à défendre à l'oral) : capital-risque = 1 (tours de table menés par des fonds) ; double classe = 1 (classes A, N, T, F, E) ; âge = 2026 − 2021 = 5 ans ; activité Internet : ambiguë, on teste les deux valeurs.
""")

code(r"""
DATE_IPO_ANT = pd.Timestamp("2026-11-19")

# Contexte de marché, calculé comme dans l'historique : valeurs de la veille de l'IPO.
ndx_close = cours["^NDX"].dropna(); vix_close = cours["^VIX"].dropna()
veille = ndx_close.index[ndx_close.index < DATE_IPO_ANT][-1]
i = ndx_close.index.get_loc(veille)
ndx60 = ndx_close.iloc[i] / ndx_close.iloc[i - 60] - 1
ndx20 = ndx_close.iloc[i] / ndx_close.iloc[i - 20] - 1
vix = vix_close.loc[veille]
# Activité IPO des 3 mois précédents (août à octobre 2026), même définition que dans le script 02 : IPO hors SPAC.
cal = ipo_brut[~ipo_brut.est_spac_ou_vehicule]
nb3m = cal[(cal.date_ipo >= "2026-08-01") & (cal.date_ipo < "2026-11-01")].shape[0]

ant = pd.DataFrame([{
    "log_montant": np.log(float(op["montant_brut_offre_publique_musd"]) * 1e6),
    "log_prix": np.log(float(op["prix_offre_usd"])), "tech": 1, "vc": 1.0, "double_classe": 1.0, "internet": 0.0,
    "log_age": np.log1p(2026 - 2021), "vix_veille": vix, "ndx_rdt_60j_avant": ndx60, "ndx_rdt_20j_avant": ndx20,
    "nb_ipo_3m_precedents": nb3m}])[VARIABLES]
print(f"Veille de l'IPO : {veille.date()} · VIX {vix:.1f} · Nasdaq-100 {ndx60:+.1%} sur 60 j, {ndx20:+.1%} sur 20 j · {nb3m} IPO en 3 mois")

# Contrôle d'extrapolation : où se situe ANT dans la distribution d'entraînement ?
rang = {v: (X_tr[v] <= ant[v].iloc[0]).mean() for v in ["log_montant", "log_prix", "vix_veille", "ndx_rdt_60j_avant"]}
print("Percentile d'ANT dans l'entraînement :", {k: f"{v:.0%}" for k, v in rang.items()})
if rang["log_montant"] == 1.0:
    print(f"→ offre de {np.exp(ant.log_montant.iloc[0]) / 1e9:.0f} Md$, au-delà du maximum de l'entraînement "
          f"({np.exp(X_tr.log_montant.max()) / 1e9:.0f} Md$) : la prédiction est une extrapolation.")
""")

code(r"""
# Probabilités de chaque modèle, avec les deux codages de la variable « internet ».
sens = []
for internet in [0.0, 1.0]:
    a = ant.assign(internet=internet)
    for nom, m in modeles.items():
        sens.append({"modèle": nom, "internet": int(internet), "P(hausse > 20 %)": m.predict_proba(a)[:, 1][0],
                     "seuil": seuils[nom]})
sens = pd.DataFrame(sens)
sens["signal"] = np.where(sens["P(hausse > 20 %)"] >= sens["seuil"], "hausse > 20 % attendue", "pas de hausse > 20 %")
display(sens.pivot(index="modèle", columns="internet", values="P(hausse > 20 %)").style.format("{:.0%}"))
rdt_pred = {nom: float(m.predict(ant)[0]) for nom, m in regs.items()}
pd.Series(rdt_pred).to_frame("rendement du 1er jour prédit").style.format("{:+.1%}")
""")

code(r"""
FICHIER_GEL = Path("prediction_ANT_figee.json")
p_ant = float(modele_retenu.predict_proba(ant)[:, 1][0])
gel = {
    "horodatage_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "avant_premier_echange": True,
    "modele_retenu": retenu, "seuil": seuils[retenu],
    "proba_hausse_sup_20pct": round(p_ant, 4),
    "signal": "hausse > 20 % attendue" if p_ant >= seuils[retenu] else "pas de hausse > 20 % attendue",
    "proba_par_modele": {k: round(float(v), 4) for k, v in sens[sens.internet == 0].set_index("modèle")["P(hausse > 20 %)"].items()},
    "rendement_predit_par_modele": {k: round(v, 4) for k, v in rdt_pred.items()},
    "variables_ANT": {k: round(float(v), 6) for k, v in ant.iloc[0].items()},
    "auc_test_modele_retenu": round(float(comparaison.loc[retenu, "AUC test"]), 4),
}
gel["empreinte_sha256"] = hashlib.sha256(json.dumps(gel, sort_keys=True).encode()).hexdigest()

if FICHIER_GEL.exists():
    gel_existant = json.loads(FICHIER_GEL.read_text())
    print("Prédiction déjà figée le", gel_existant["horodatage_utc"], "→ conservée telle quelle (non écrasée).")
    gel = gel_existant
else:
    FICHIER_GEL.write_text(json.dumps(gel, indent=2, ensure_ascii=False))
    print("Prédiction figée et enregistrée dans", FICHIER_GEL)
print(json.dumps({k: gel[k] for k in ["horodatage_utc", "modele_retenu", "proba_hausse_sup_20pct", "signal"]}, indent=2, ensure_ascii=False))
""")

md(r"""
### 4.8 Hypothèse H5 : la forme du marché (skewness, kurtosis) améliore-t-elle la prédiction ?
**H5 (ajoutée en deuxième itération).** Un marché aux rendements récents asymétriques vers le bas ou à queues épaisses rend les investisseurs plus prudents, ce qui réduit la probabilité d'un premier jour au-dessus de +20 %.

**Test.** On réentraîne les trois modèles avec les deux variables `ndx_skew_60j` et `ndx_kurt_60j`, mêmes grilles et même validation croisée. On compare les AUC. Un gain de moins de 0,01 n'est pas considéré comme réel : avec 319 IPO de test, c'est l'ordre de grandeur du bruit.
""")

code(r"""
X_tr_m, X_te_m = train[VARIABLES_MOMENTS], test[VARIABLES_MOMENTS]   # mêmes IPO, deux variables en plus
modeles_m, ablation = {}, []
for nom, (pipe, grille) in candidats.items():
    gs = GridSearchCV(clone(pipe), grille, cv=cv, scoring="roc_auc", n_jobs=-1).fit(X_tr_m, y_tr)
    modeles_m[nom] = gs.best_estimator_
    ablation.append({"modèle": nom,
                     "AUC CV sans moments": auc_cv[nom], "AUC CV avec moments": gs.best_score_,
                     "AUC test sans moments": comparaison.loc[nom, "AUC test"],
                     "AUC test avec moments": roc_auc_score(y_te, gs.best_estimator_.predict_proba(X_te_m)[:, 1])})
ablation = pd.DataFrame(ablation).set_index("modèle")
ablation["gain test"] = ablation["AUC test avec moments"] - ablation["AUC test sans moments"]
display(ablation.round(3))

# Bootstrap apparié sur le test (2 000 tirages) : l'écart d'AUC du modèle retenu est-il distinct de zéro ?
rng = np.random.default_rng(SEED)
p0 = modeles[retenu].predict_proba(X_te)[:, 1]; p1 = modeles_m[retenu].predict_proba(X_te_m)[:, 1]
ecarts = []
for _ in range(2000):
    idx = rng.integers(0, len(y_te), len(y_te))
    if y_te.iloc[idx].nunique() == 2:
        ecarts.append(roc_auc_score(y_te.iloc[idx], p1[idx]) - roc_auc_score(y_te.iloc[idx], p0[idx]))
ic = np.percentile(ecarts, [2.5, 97.5])
print(f"{retenu} : gain d'AUC {np.mean(ecarts):+.3f}, intervalle de confiance à 95 % [{ic[0]:+.3f} ; {ic[1]:+.3f}]")
print("→ apport significatif" if ic[0] > 0 else "→ apport non significatif : l'intervalle contient zéro")

# Effet des deux variables : part des IPO > +20 % par quartile de skewness du Nasdaq-100 la veille.
q = pd.qcut(ipo["ndx_skew_60j"], 4, labels=["Q1 (la plus négative)", "Q2", "Q3", "Q4 (la plus positive)"])
qk = pd.qcut(ipo["ndx_kurt_60j"], 4, labels=["Q1 (queues fines)", "Q2", "Q3", "Q4 (queues épaisses)"])
display(pd.concat({"par skewness": ipo.groupby(q)[CIBLE_CLF].mean(), "par kurtosis": ipo.groupby(qk)[CIBLE_CLF].mean()}).to_frame("% > +20 %").style.format("{:.0%}"))
""")

md(r"""
#### Prédiction ANT avec les variables de moments (version 2, figée à part)
La prédiction initiale (`prediction_ANT_figee.json`) reste la prédiction officielle. La version 2 est enregistrée dans un second fichier, avec sa propre heure, pour montrer l'effet des moments.
""")

code(r"""
# Comme pour l'historique : moments des 60 séances qui se terminent la veille de l'IPO (18/11/2026 inclus).
sk_ant, ku_ant = r_ndx_jour.rolling(60).skew().loc[veille], r_ndx_jour.rolling(60).kurt().loc[veille]
ant_m = ant.assign(ndx_skew_60j=sk_ant, ndx_kurt_60j=ku_ant)[VARIABLES_MOMENTS]
p_v2 = {nom: float(m.predict_proba(ant_m)[:, 1][0]) for nom, m in modeles_m.items()}
print(f"Nasdaq-100 la veille : skewness 60 j {sk_ant:+.2f}, kurtosis 60 j {ku_ant:.2f}")
display(pd.DataFrame({"sans moments (v1)": gel["proba_par_modele"], "avec moments (v2)": p_v2}).dropna().style.format("{:.0%}"))

FICHIER_GEL_V2 = Path("prediction_ANT_figee_v2_moments.json")
gel2 = {"horodatage_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "avant_premier_echange": True,
        "modele": retenu, "seuil": seuils[retenu], "proba_hausse_sup_20pct": round(p_v2[retenu], 4),
        "proba_par_modele": {k: round(v, 4) for k, v in p_v2.items()},
        "ndx_skew_60j": round(float(sk_ant), 4), "ndx_kurt_60j": round(float(ku_ant), 4)}
gel2["empreinte_sha256"] = hashlib.sha256(json.dumps(gel2, sort_keys=True).encode()).hexdigest()
if FICHIER_GEL_V2.exists():
    gel2 = json.loads(FICHIER_GEL_V2.read_text()); print("Version 2 déjà figée le", gel2["horodatage_utc"], "→ conservée.")
else:
    FICHIER_GEL_V2.write_text(json.dumps(gel2, indent=2, ensure_ascii=False)); print("Version 2 figée dans", FICHIER_GEL_V2)
""")

md(r"""
### 4.9 Tests de robustesse demandés en revue
Deux corrections proposées en revue touchent les variables du modèle :
1. **Secteur inconnu.** Dans le modèle de base, une IPO au secteur inconnu (47 cas) est codée « non tech ». Ici, on la laisse manquante : le pipeline l'impute et ajoute un indicateur « secteur manquant ».
2. **Taux à 10 ans (DGS10).** On ajoute le dernier taux publié **strictement avant** le jour de l'IPO (`allow_exact_matches=False`). Le taux du jour J n'est connu qu'à la clôture : l'inclure serait une fuite de données.

On ne remplace pas le modèle de base : la prédiction officielle a été figée à l'aveugle avant ces changements, et la modifier après coup lui ferait perdre sa valeur. On mesure plutôt si ces corrections changent les conclusions.
""")

code(r"""
dgs10 = macro[macro.serie == "DGS10"][["date", "valeur"]].dropna().rename(columns={"valeur": "taux_10ans_veille"})
dgs10["date"] = dgs10["date"].astype("datetime64[ns]")
rob = pd.merge_asof(ipo[["deal_id", "date_ipo"]].sort_values("date_ipo"), dgs10.sort_values("date"),
                    left_on="date_ipo", right_on="date", direction="backward", allow_exact_matches=False).drop(columns="date")
ipo = ipo.merge(rob[["deal_id", "taux_10ans_veille"]], on="deal_id", how="left")
ipo["tech_nan"] = np.where(ipo["secteur"].isna(), np.nan, (ipo["secteur"] == "Technology").astype(float))
train = train.merge(ipo[["deal_id", "taux_10ans_veille", "tech_nan"]], on="deal_id", how="left")
test  = test.merge(ipo[["deal_id", "taux_10ans_veille", "tech_nan"]], on="deal_id", how="left")

variantes = {"Base (v1)": VARIABLES,
             "Secteur inconnu = manquant": [v if v != "tech" else "tech_nan" for v in VARIABLES],
             "+ taux à 10 ans": [v if v != "tech" else "tech_nan" for v in VARIABLES] + ["taux_10ans_veille"]}
pipe_rf, grille_rf = candidats[retenu]
taux_ant = dgs10[dgs10.date < DATE_IPO_ANT].iloc[-1]
ant_rob = ant.assign(tech_nan=1.0, taux_10ans_veille=taux_ant.taux_10ans_veille)
lignes, modeles_rob = [], {}
for nom, cols in variantes.items():
    gs = GridSearchCV(clone(pipe_rf), grille_rf, cv=cv, scoring="roc_auc", n_jobs=-1).fit(train[cols], y_tr)
    modeles_rob[nom] = (gs.best_estimator_, cols)
    lignes.append({"variante": nom, "AUC CV": gs.best_score_, "AUC test": roc_auc_score(y_te, gs.best_estimator_.predict_proba(test[cols])[:, 1]),
                   "P(ANT > +20 %)": gs.best_estimator_.predict_proba(ant_rob[cols])[:, 1][0]})
robustesse = pd.DataFrame(lignes).set_index("variante")
print(f"Taux à 10 ans connu la veille de l'IPO d'ANT : {taux_ant.taux_10ans_veille:.2f} % (publié pour le {taux_ant.date.date()})")
display(robustesse.style.format({"AUC CV": "{:.3f}", "AUC test": "{:.3f}", "P(ANT > +20 %)": "{:.0%}"}))

FICHIER_GEL_V3 = Path("prediction_ANT_figee_v3_robustesse.json")
if not FICHIER_GEL_V3.exists():
    g3 = {"horodatage_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "avant_premier_echange": True,
          "modele": retenu, "variantes": {k: {"auc_test": round(float(v["AUC test"]), 4), "proba_ant": round(float(v["P(ANT > +20 %)"]), 4)}
                                          for k, v in robustesse.iterrows()}}
    g3["empreinte_sha256"] = hashlib.sha256(json.dumps(g3, sort_keys=True).encode()).hexdigest()
    FICHIER_GEL_V3.write_text(json.dumps(g3, indent=2, ensure_ascii=False)); print("Variantes figées dans", FICHIER_GEL_V3)
else:
    print("Variantes déjà figées le", json.loads(FICHIER_GEL_V3.read_text())["horodatage_utc"], "→ conservées.")
""")

md(r"""
## 4 bis. Séries temporelles : interdépendances et étude d'événement
Étape 4 du dossier. ANT n'a pas encore d'historique : comme prévu dans la fiche de cadrage, le VAR est estimé sur ses comparables (Nasdaq-100, semi-conducteurs, VIX, NVIDIA, Microsoft), sur 2023-2026. Il sera réestimé avec ANT après une trentaine de séances.

### 4 bis.1 Stationnarité (test ADF)
Un VAR suppose des séries stationnaires. On teste les **niveaux** (cours) et les **rendements** (log) : les niveaux ne doivent pas l'être, les rendements oui. C'est ce qui justifie de modéliser les rendements.
""")

code(r"""
SERIES_VAR = ["^NDX", "^SOX", "^VIX", "NVDA", "MSFT"]
niveaux = cours[SERIES_VAR].dropna()
niveaux = niveaux[niveaux.index >= "2023-01-01"]
rets = np.log(niveaux).diff().dropna()          # rendements log ; pour le VIX : variation log de l'indice de volatilité

adf = []
for col in SERIES_VAR:
    for nom, x in [("niveau", np.log(niveaux[col])), ("rendement", rets[col])]:
        stat, pval, *_ = adfuller(x, autolag="AIC")
        adf.append({"série": col, "forme": nom, "statistique ADF": stat, "p-value": pval, "stationnaire (5 %)": pval < 0.05})
display(pd.DataFrame(adf).pivot(index="série", columns="forme", values="p-value").style.format("{:.3f}")
        .set_caption("p-values du test ADF (H0 : racine unitaire, donc non stationnaire)"))
""")

md(r"""
### 4 bis.2 Modèle VAR : choix du retard, résidus, prévision à 5 jours
- **Retard** choisi par le critère AIC (jusqu'à 10 séances).
- **Résidus** testés par Ljung-Box (p > 0,05 : pas d'autocorrélation restante).
- **Prévision** des 5 dernières séances, exclues de l'estimation. La MAPE est calculée sur les **niveaux** reconstruits : sur des rendements proches de 0 %, elle exploserait.
- **Référence indispensable** : la marche aléatoire (« demain = aujourd'hui »). Une MAPE de 2 % sur des niveaux paraît excellente, mais ne vaut rien si la marche aléatoire fait aussi bien.
""")

code(r"""
H = 5
app, val = rets.iloc[:-H], rets.iloc[-H:]
var_mod = VAR(app.values)                         # tableau numpy : évite les avertissements sur la fréquence des dates
p_opt = max(1, var_mod.select_order(maxlags=10).aic)
var_fit = var_mod.fit(p_opt)
print(f"Retard retenu par AIC : p = {p_opt} · {len(app)} séances d'estimation (2023 → {app.index[-1].date()})")

lb = {col: acorr_ljungbox(var_fit.resid[:, i], lags=[10], return_df=True)["lb_pvalue"].iloc[0] for i, col in enumerate(SERIES_VAR)}
lb_sq = {col: acorr_ljungbox(var_fit.resid[:, i] ** 2, lags=[10], return_df=True)["lb_pvalue"].iloc[0] for i, col in enumerate(SERIES_VAR)}
display(pd.DataFrame({"Ljung-Box résidus (p)": lb, "Ljung-Box résidus² (p)": lb_sq}).style.format("{:.3f}"))
print("Résidus² autocorrélés = volatilité en grappes (effet ARCH) : le VAR capte la moyenne, pas la variance.")

prev_rdt = pd.DataFrame(var_fit.forecast(app.values[-p_opt:], steps=H), index=val.index, columns=SERIES_VAR)
dernier = niveaux.loc[app.index[-1]]
prev_niv = dernier * np.exp(prev_rdt.cumsum())          # niveaux reconstruits à partir des rendements prévus
reel = niveaux.loc[val.index]
mape_var = ((reel - prev_niv).abs() / reel).mean()
mape_rw = ((reel - dernier).abs() / reel).mean()         # marche aléatoire : le dernier cours connu, répété
cmp = pd.DataFrame({"MAPE VAR": mape_var, "MAPE marche aléatoire": mape_rw})
cmp["VAR meilleur ?"] = cmp["MAPE VAR"] < cmp["MAPE marche aléatoire"]
display(cmp.style.format({"MAPE VAR": "{:.2%}", "MAPE marche aléatoire": "{:.2%}"}))
""")

md(r"""
### 4 bis.3 Causalité de Granger
« X cause Y au sens de Granger » signifie : les rendements passés de X améliorent la prévision de Y. Ce n'est pas une causalité économique. Avec 5 séries, on fait 20 tests : on applique une correction de Bonferroni (seuil 5 % / 20 = 0,25 %), sinon environ un test sur vingt serait « significatif » par hasard.
""")

code(r"""
gr = []
for cible in SERIES_VAR:
    for cause in SERIES_VAR:
        if cible == cause: continue
        res = grangercausalitytests(rets[[cible, cause]].values, maxlag=[p_opt])   # 1re colonne = cible, 2e = cause testée
        gr.append({"cause": cause, "cible": cible, "p-value": res[p_opt][0]["ssr_ftest"][1]})
gr = pd.DataFrame(gr)
seuil_bonf = 0.05 / len(gr)
gr["significatif (Bonferroni)"] = gr["p-value"] < seuil_bonf
display(gr.sort_values("p-value").head(10).style.format({"p-value": "{:.4f}"}))
print(f"{gr['significatif (Bonferroni)'].sum()} relation(s) sur {len(gr)} restent significatives au seuil corrigé de {seuil_bonf:.2%}.")
""")

md(r"""
### 4 bis.4 Étude d'événement : fonction prête pour ANT, validée sur Cerebras et SpaceX
**Rendement anormal** du jour t = rendement du titre − β × rendement du Nasdaq-100. Comme une IPO n'a pas d'historique, β est celui d'un **panier de comparables** (NVDA, MSFT, GOOGL, AMZN, AVGO) estimé sur les 250 séances précédant l'IPO. On cumule les rendements anormaux depuis la première clôture (CAR). Les rendements ont des queues épaisses (section 3.6) : la significativité est jugée par un test des signes, non paramétrique.
""")

code(r"""
PANIER = ["NVDA", "MSFT", "GOOGL", "AMZN", "AVGO"]
r_all = np.log(cours).diff()

def beta_panier(date_ipo, fenetre=250):
    # β moyen du panier face au Nasdaq-100 sur les `fenetre` séances avant l'IPO (régression des moindres carrés).
    hist = r_all.loc[r_all.index < date_ipo, PANIER + ["^NDX"]].dropna().tail(fenetre)   # dropna : jours fériés partiels
    return float(np.mean([np.cov(hist[t], hist["^NDX"], ddof=1)[0, 1] / hist["^NDX"].var() for t in PANIER]))

def etude_evenement(ticker, date_ipo, horizon=30):
    # Rendements anormaux cumulés (CAR) d'une IPO face au Nasdaq-100, depuis sa première clôture.
    beta = beta_panier(pd.Timestamp(date_ipo))
    x = r_all[[ticker, "^NDX"]].dropna()
    x = x[x.index > pd.Timestamp(date_ipo)].head(horizon)     # J+1 à J+horizon (le 1er jour est mesuré à part)
    ar = x[ticker] - beta * x["^NDX"]
    signe_p = stats.binomtest(int((ar > 0).sum()), len(ar), 0.5).pvalue if len(ar) else np.nan
    return pd.DataFrame({"AR": ar, "CAR": ar.cumsum()}), beta, signe_p

fig, ax = plt.subplots()
for tk, d0, col in [("CBRS", "2026-05-14", GRIS), ("SPCX", "2026-06-12", "#5E5E58")]:
    ev, b, pv = etude_evenement(tk, d0)
    ax.plot(range(1, len(ev) + 1), ev["CAR"], color=col, label=f"{tk} (β panier {b:.2f}, CAR J+30 {ev['CAR'].iloc[-1]:+.0%}, test des signes p = {pv:.2f})")
if "ANT" in cours.columns and cours["ANT"].notna().sum() > 1:
    ev, b, pv = etude_evenement("ANT", "2026-11-19")
    ax.plot(range(1, len(ev) + 1), ev["CAR"], color=BLEU, lw=2.5, label=f"ANT (CAR {ev['CAR'].iloc[-1]:+.0%} après {len(ev)} séances)")
ax.axhline(0, color="black", lw=0.8); ax.yaxis.set_major_formatter(pct); ax.legend(fontsize=8)
ax.set_xlabel("Séances après la première clôture"); ax.set_ylabel("Rendement anormal cumulé (CAR)")
ax.set_title("Cerebras et SpaceX ont perdu 25 à 30 % face au Nasdaq-100 dans les 30 séances après leur 1er jour")
plt.show()
""")

# =====================================================================================
md(r"""
## 5. Évaluation sur le réel
À exécuter après avoir relancé `python scripts/01_cours_et_macro.py` (cours d'ANT disponibles après la clôture du 19 novembre, vers 22 h à Paris). La cellule compare la prédiction figée au premier jour réel. L'étude d'événement et le VAR (étape 4 du dossier) viendront dans la version suivante du notebook, une fois quelques séances disponibles.
""")

code(r"""
c_ant = cours_long[cours_long.ticker == "ANT"].sort_values("date")
if c_ant.empty:
    print("Pas encore de cours ANT dans data/cours_quotidiens_long.csv : relancer scripts/01_cours_et_macro.py après la clôture.")
else:
    prix_offre = float(op["prix_offre_usd"])
    j1 = c_ant.iloc[0]
    rdt_reel = j1["close"] / prix_offre - 1
    print(f"Premier jour ({j1['date'].date()}) : ouverture {j1['open']:.2f} $, clôture {j1['close']:.2f} $ → rendement {rdt_reel:+.1%}")
    print(f"Prédiction figée : P(> 20 %) = {gel['proba_hausse_sup_20pct']:.0%} → {gel['signal']}")
    print("Résultat :", "conforme" if (rdt_reel > 0.20) == (gel['proba_hausse_sup_20pct'] >= gel['seuil']) else "non conforme")
""")

md(r"""
### 5.2 Anatomie du premier jour : ANT face à SpaceX et Cerebras
Le rendement de clôture ne dit pas tout. On regarde aussi l'ouverture (le prix payé par ceux qui n'ont pas eu d'actions à l'offre), le repli entre l'ouverture et la clôture, la rotation des titres (volume du jour / actions offertes) et le marché ce jour-là.
""")

code(r"""
hist_ipo = ipo_brut.set_index("ticker")
r_ndx_j = np.log(cours["^NDX"]).diff()
lignes = []
for tk, d0 in [("CBRS", "2026-05-14"), ("SPCX", "2026-06-12"), ("ANT", "2026-11-19")]:
    j1 = cours_long[(cours_long.ticker == tk)].sort_values("date").iloc[0]
    prix = float(op["prix_offre_usd"]) if tk == "ANT" else hist_ipo.loc[tk, "prix_offre"]
    actions = float(op["actions_offertes_final"]) if tk == "ANT" else hist_ipo.loc[tk, "actions_offertes"]
    ndx_jour = np.exp(r_ndx_j.loc[j1["date"]]) - 1
    b = beta_panier(pd.Timestamp(d0))
    lignes.append({"IPO": tk, "date": j1["date"].date(), "prix d'offre ($)": prix,
                   "rendement à l'ouverture": j1["open"] / prix - 1, "rendement à la clôture": j1["close"] / prix - 1,
                   "repli ouverture → clôture": j1["close"] / j1["open"] - 1, "amplitude (haut/bas)": j1["high"] / j1["low"] - 1,
                   "rotation (volume / actions offertes)": j1["volume"] / actions, "Nasdaq-100 ce jour": ndx_jour,
                   "rendement J1 corrigé du marché": (j1["close"] / prix - 1) - b * ndx_jour})
j1_cmp = pd.DataFrame(lignes).set_index("IPO")
display(j1_cmp.style.format({c: "{:+.1%}" for c in j1_cmp.columns if c not in ("date", "prix d'offre ($)", "rotation (volume / actions offertes)")}
                            | {"prix d'offre ($)": "{:.0f}", "rotation (volume / actions offertes)": "{:.0%}"}))

fig, ax = plt.subplots()
x = np.arange(len(j1_cmp))
FONCE = "#5E5E58"
ax.axhline(0.20, color="black", ls="--", lw=0.8, zorder=0); ax.text(-0.45, 0.21, "seuil +20 %", fontsize=8)
ax.bar(x - 0.2, j1_cmp["rendement à l'ouverture"], 0.4, color=GRIS, label="à l'ouverture")
ax.bar(x + 0.2, j1_cmp["rendement à la clôture"], 0.4, color=[BLEU if t == "ANT" else FONCE for t in j1_cmp.index], label="à la clôture (ANT en bleu)")
for i, (o, c) in enumerate(zip(j1_cmp["rendement à l'ouverture"], j1_cmp["rendement à la clôture"])):
    ax.text(i - 0.2, o + 0.015, f"{o:+.0%}", ha="center", fontsize=9)
    ax.text(i + 0.2, c - 0.05, f"{c:+.0%}", ha="center", fontsize=9, color="white", fontweight="bold")   # dans la barre : lisible malgré la ligne du seuil
ax.set_xticks(x); ax.set_xticklabels(j1_cmp.index); ax.yaxis.set_major_formatter(pct); ax.legend(fontsize=8)
a = j1_cmp.loc["ANT"]
ax.set_title(f"ANT a ouvert à {a['rendement à l\'ouverture']:+.0%} puis a reculé de {-a['repli ouverture → clôture']:.0%} : clôture à {a['rendement à la clôture']:+.0%}, sous le seuil de +20 %")
ax.set_ylabel("Rendement vs prix d'offre"); plt.show()
""")

md(r"""
### 5.3 Ce repli était-il prévisible ? Ce que dit l'historique
Deux questions, posées **après coup** (ces informations n'étaient pas connues avant l'ouverture, elles ne peuvent pas entrer dans le modèle) :
1. Parmi les IPO qui ouvrent à plus de +30 %, combien clôturent sous +20 % ?
2. Quand le Nasdaq-100 baisse de plus de 1,5 % le jour de l'IPO, la part des premiers jours au-dessus de +20 % change-t-elle ?
""")

code(r"""
h = ipo.copy()
h["ndx_jour_ipo"] = h["date_1er_cours"].map(lambda d: np.exp(r_ndx_j.get(pd.Timestamp(d), np.nan)) - 1)
ouv30 = h[h["rdt_ouverture"] > 0.30]
print(f"IPO ouvrant à plus de +30 % : {len(ouv30)} · dont clôture sous +20 % : {(ouv30[CIBLE_REG] < 0.20).mean():.0%} "
      f"· repli médian ouverture → clôture : {(ouv30['cloture_j1'] / ouv30['ouverture_j1'] - 1).median():+.1%}")
h["marché ce jour"] = pd.cut(h["ndx_jour_ipo"], [-1, -0.015, 0.015, 1], labels=["Nasdaq-100 < −1,5 %", "entre −1,5 % et +1,5 %", "Nasdaq-100 > +1,5 %"])
cond = h.groupby("marché ce jour", observed=True).agg(n=(CIBLE_CLF, "size"), part_sup_20=(CIBLE_CLF, "mean"), rdt_median=(CIBLE_REG, "median"))
display(cond.style.format({"part_sup_20": "{:.0%}", "rdt_median": "{:+.1%}"}))
print(f"Le 19/11/2026, le Nasdaq-100 a fait {j1_cmp.loc['ANT', 'Nasdaq-100 ce jour']:+.1%} et le VIX est passé de "
      f"{cours['^VIX'].dropna().iloc[-2]:.1f} à {cours['^VIX'].dropna().iloc[-1]:.1f}.")
""")

md(r"""
### 5.4 Valorisation et « argent laissé sur la table »
L'argent laissé sur la table = (cours de clôture du 1er jour − prix d'offre) × actions offertes. C'est le gain immédiat des investisseurs servis à l'offre, que la société n'a pas encaissé. On classe ANT dans la table de J. Ritter (plus grosses IPO américaines depuis 1985).
""")

code(r"""
ritter_big = pd.read_csv(DATA / "ritter_grosses_ipo_argent_laisse.csv")
cl_ant = float(cours_long[cours_long.ticker == "ANT"].sort_values("date").iloc[0]["close"])
argent_ant = (cl_ant - float(op["prix_offre_usd"])) * float(op["actions_offertes_final"])
classement = int((ritter_big["argent_laisse_usd"] > argent_ant).sum()) + 1
capi_close = float(op["actions_toutes_classes_post_offre_estim_83usd"]) * cl_ant
print(f"Argent laissé sur la table par ANT : {argent_ant / 1e9:.1f} Md$ → {classement}e rang de la table Ritter "
      f"(1er : {ritter_big.iloc[0]['societe']}, {ritter_big.iloc[0]['argent_laisse_usd'] / 1e9:.1f} Md$)")
print(f"Capitalisation à la clôture : {capi_close / 1e12:.2f} T$ (estimation hors dilution) · {capi_close / ca_ttm_ant:.0f}× le CA "
      f"sur 12 mois · {capi_close / (float(op['ca_run_rate_fin_octobre_2026_musd']) * 1e6):.1f}× le CA annualisé d'octobre")
top = pd.concat([ritter_big[["societe", "date_ipo", "argent_laisse_usd", "rdt_1er_jour"]].head(6),
                 pd.DataFrame([{"societe": "Anthropic (ANT)", "date_ipo": "2026-11-19", "argent_laisse_usd": argent_ant,
                                "rdt_1er_jour": cl_ant / float(op["prix_offre_usd"]) - 1}])]).sort_values("argent_laisse_usd", ascending=False)
top = top.reset_index(drop=True); top.index = top.index + 1; top.index.name = "rang"
top.style.format({"argent_laisse_usd": lambda v: f"{v / 1e9:.1f} Md$", "rdt_1er_jour": "{:+.0%}"})
""")

md(r"""
### 5.5 Bilan des prédictions figées et alertes au premier jour
Une seule observation ne permet pas de juger un modèle : on la confronte quand même honnêtement à chaque prédiction, avec le score de Brier (erreur quadratique sur une probabilité : 0 = parfait, 0,25 = pile ou face).
""")

code(r"""
reel_sup_20 = int(cl_ant / float(op["prix_offre_usd"]) - 1 > 0.20)
rdt_reel = cl_ant / float(op["prix_offre_usd"]) - 1
g2 = json.loads(Path("prediction_ANT_figee_v2_moments.json").read_text())
g3 = json.loads(Path("prediction_ANT_figee_v3_robustesse.json").read_text())
bilan = pd.DataFrame([
    {"prédiction": "v1 officielle (forêt aléatoire)", "P(> +20 %)": gel["proba_hausse_sup_20pct"]},
    {"prédiction": "v1 régression logistique", "P(> +20 %)": gel["proba_par_modele"]["Régression logistique"]},
    {"prédiction": "v2 avec skewness et kurtosis", "P(> +20 %)": g2["proba_hausse_sup_20pct"]},
    {"prédiction": "v3 + taux à 10 ans", "P(> +20 %)": g3["variantes"]["+ taux à 10 ans"]["proba_ant"]},
    {"prédiction": "Modèle naïf (taux historique)", "P(> +20 %)": gel["proba_par_modele"]["Modèle naïf"]},
])
bilan["Brier"] = (bilan["P(> +20 %)"] - reel_sup_20) ** 2
display(bilan.set_index("prédiction").style.format({"P(> +20 %)": "{:.0%}", "Brier": "{:.3f}"}))
reg = pd.Series(gel["rendement_predit_par_modele"]).to_frame("rendement prédit")
reg["erreur absolue"] = (reg["rendement prédit"] - rdt_reel).abs()
display(reg.style.format("{:+.1%}"))
meilleur = bilan.loc[bilan["Brier"].idxmin(), "prédiction"]
print(f"Réel : {rdt_reel:+.1%} → {'au-dessus' if reel_sup_20 else 'en dessous'} de +20 %. Meilleur score de Brier : {meilleur}.")

vix_j1 = cours["^VIX"].dropna().iloc[-1]
vix_p90 = cours.loc[cours.index < DATE_IPO_ANT, "^VIX"].dropna().quantile(0.90)   # seuil fixé avant l'IPO (section 6 bis)
print(f"\nAlerte VIX : {vix_j1:.1f} contre un seuil de {vix_p90:.1f} → {'DÉCLENCHÉE dès le 1er jour' if vix_j1 > vix_p90 else 'non déclenchée'}")
""")

md(r"""
## 6. Conclusions

### Mise à jour après le premier jour (20/11/2026)
**Le résultat.** ANT a ouvert à 111,50 $ (+34 % sur le prix d'offre de 83 $) puis a reculé de 13 % dans la séance pour clôturer à 97,17 $ (**+17,1 %**). La prédiction officielle (55 % de chances de dépasser +20 %, donc « hausse > 20 % attendue ») est **démentie** ; le rendement prédit (+25 %) surestimait la hausse de 8 points.

**Pourquoi.**
- **Le marché a chuté le jour même** : Nasdaq-100 −2,2 %, semi-conducteurs −2,4 %, VIX de 24,6 à 28,4. Historiquement, les jours où le Nasdaq-100 perd plus de 1,5 %, seules 31 % des IPO dépassent +20 % (contre 41 % les jours calmes). Corrigé du marché, le premier jour d'ANT vaut +19,2 % : juste sous le seuil.
- **Le repli après l'ouverture est rare** : parmi 307 IPO ouvertes à plus de +30 %, seules 12 % ont clôturé sous +20 %. C'est le signe d'une demande qui s'essouffle à ce niveau de prix.
- **Le modèle extrapolait** : taille d'offre 4 fois au-delà de l'entraînement. Le seul signal contraire identifié avant l'IPO (Nasdaq-100 −7 % sur 60 jours, hypothèse H3) était le bon.
- **Calibration** : le modèle naïf (40 %) obtient le meilleur score de Brier. Une observation ne juge pas un modèle, mais elle confirme que les probabilités brutes étaient optimistes.

**Ce que retient le comité.**
- ANT a laissé 13,9 Md$ sur la table, au 2e rang historique derrière SpaceX. Sa capitalisation à la clôture (≈ 1,28 T$, 36 fois le CA sur 12 mois) intègre déjà une forte croissance.
- **L'alerte VIX est déclenchée dès le premier jour** (28,4 > 26,9) : différer la 2e tranche d'achat.
- Avec H4 (les grosses IPO tech perdent en médiane 10 points face au Nasdaq-100 en 20 séances) et les précédents Cerebras (−29 %) et SpaceX (−25 %) à J+30, la recommandation d'attendre avant de renforcer sort renforcée.

### Conclusions établies avant le premier échange (inchangées)

**Réponse courte au comité.** Les données historiques annonçaient un premier jour en forte hausse pour ANT (probabilité de 55 % de dépasser +20 %, contre 27 à 40 % pour une IPO moyenne). Elles annoncent aussi qu'il vaut mieux ne pas acheter au premier cours : les grosses IPO tech font en médiane 28 points de moins que le Nasdaq-100 dans les 120 séances suivantes.

**Hypothèses.**
- **H1, H2, H3 confirmées** (χ², p < 0,001) : les grosses offres, la tech, le capital-risque et un Nasdaq-100 en hausse augmentent la part d'IPO au-dessus de +20 %.
- **H4 confirmée** à 60 et 120 séances (Wilcoxon, p < 0,05), pas à 20 séances : l'excès du premier jour se dégonfle en quelques mois, nettement plus pour les IPO tech de plus de 1 Md$ (22 à 27 cas, à prendre avec prudence).

**Modèles.**
- Classification : la forêt aléatoire est retenue (meilleure AUC en validation croisée, 0,70). Sur 2023-2026, elle atteint une AUC de 0,69 et un rappel de 62 % : les deux objectifs sont atteints. L'écart entre entraînement (0,83) et test (0,69) signale un léger sur-apprentissage.
- Régression : seul le gradient boosting bat la médiane, et de peu (MAE 20,7 % contre 21,9 %). Le **montant exact** du premier jour n'est pas prévisible ; la **probabilité** d'un fort premier jour l'est un peu.
- Le prix d'offre et la taille de l'offre portent l'essentiel du signal, puis la tendance du Nasdaq-100.

**Prédiction ANT figée** (`prediction_ANT_figee.json`, 19/11/2026 à 11 h 05 UTC, avant l'ouverture) : P(> +20 %) = 55 % avec la forêt aléatoire (seuil 0,36) → hausse > 20 % attendue. Les trois modèles concordent (55 % à 63 %). Rendement prédit : +25 % (forêt et gradient boosting).

**Skewness et kurtosis (deuxième itération).**
- La cible est très asymétrique (skewness 3,1) et à queues épaisses (kurtosis 16,7, Jarque-Bera p ≈ 0) : cela justifie la médiane, la MAE et la cible binaire.
- Après le premier jour, l'écart au Nasdaq-100 a une skewness de 7,7 : la médiane (−16 %) est bien pire que la moyenne (−8 %). Une IPO isolée se comporte comme un billet de loterie : quelques gagnants spectaculaires, une majorité de perdants.
- Les comparables IA ont des queues épaisses : les séances au-delà de 3 écarts-types sont environ 5 fois plus fréquentes que sous une loi normale. Les alertes de risque doivent reposer sur des seuils empiriques, pas sur l'hypothèse de normalité.
- **H5 rejetée.** Ajouter la skewness et la kurtosis du Nasdaq-100 n'améliore pas significativement le modèle (gain d'AUC +0,014, intervalle [−0,004 ; +0,032]), et l'effet observé va même dans le sens inverse de l'hypothèse. La prédiction officielle reste la version 1 (55 %). La version 2 (68 %) montre que les modèles réagissent fortement à la situation actuelle du Nasdaq-100, inhabituelle (skewness −1,28, au 5e centile).

**Revue (deuxième itération) : ce que changent les correctifs.**
- **Biais du survivant quantifié** : notre échantillon couvre 57 % des IPO de Ritter et sous-estime le rendement moyen du premier jour de 1,8 point (20,8 % contre 22,5 %). Il n'y a donc pas de biais optimiste sur le premier jour. En revanche, la sous-performance après le premier jour (H4) est probablement sous-estimée, puisque les faillites manquent.
- **Robustesse** : laisser le secteur inconnu manquant, ou ajouter le taux à 10 ans de la veille, ne change ni l'AUC (0,67 à 0,71) ni la prédiction pour ANT (54 % à 57 %). La conclusion tient.
- **Séries temporelles** : les rendements sont stationnaires et les niveaux ne le sont pas (sauf le VIX et NVIDIA). Le VAR retient un seul retard, et ses résidus ne sont pas autocorrélés, mais leurs carrés le sont : la volatilité vient en grappes. À 5 jours, le VAR ne bat la marche aléatoire sur aucune série, et aucune causalité de Granger ne résiste à la correction de Bonferroni. C'est un résultat cohérent avec l'efficience des marchés : le comité ne doit pas attendre de ce type de modèle une prévision de cours.
- **Étude d'événement** : la fonction est prête pour ANT et validée sur les deux méga-IPO de 2026 : Cerebras (−29 %) et SpaceX (−25 %) ont nettement sous-performé le Nasdaq-100 dans les 30 séances suivant leur premier jour. Cela confirme H4 sur les deux cas les plus proches d'ANT, avec seulement deux exemples.

**Limites à annoncer.**
- **Extrapolation** : 81 Md$ levés, près de 4 fois la plus grosse offre de l'entraînement (22 Md$). Les arbres plafonnent l'effet de la taille, la logistique le prolonge : d'où l'écart 55 % / 63 %.
- **Signal contraire** : le Nasdaq-100 a perdu 7 % sur 60 jours, un contexte où seules 28 % des IPO dépassent +20 %.
- **Biais du survivant** : 60 % des IPO du calendrier n'ont plus de cours sur Yahoo.
- **Calibration** : le taux de hausses > 20 % passe de 40 % (2010-2022) à 27 % (2023-2026) ; les probabilités brutes sont donc probablement un peu optimistes.
- **Variable manquante** : l'écart entre la fourchette initiale et le prix final, connu pour être très prédictif, n'est pas disponible IPO par IPO (ANT : +12 %).
""")

md(r"""
### 6 bis. Tableau de suivi des risques du S-1 pour le comité
Chaque catégorie de risque du prospectus est reliée à un indicateur et à un **seuil calculé sur les données**, et non choisi au jugé. Les horizons sont ceux du brief : premier jour, J+30, fin du lock-up.
""")

code(r"""
vix_hist = cours["^VIX"].dropna()
vix_p90 = vix_hist[vix_hist.index < DATE_IPO_ANT].quantile(0.90)   # seuil fixé avec les données d'avant l'IPO
taux_actuel = dgs10.taux_10ans_veille.iloc[-1]
taux_ref = taux_ant.taux_10ans_veille            # seuil fixé sur le taux connu la veille de l'IPO
ecart_mega_tech = h4.set_index(["groupe", "horizon"]).loc[("Tech et ≥ 1 Md$", "20 j"), "écart médian vs Nasdaq-100"]
flottant = float(op["actions_offertes_final"]) + float(op["option_surallocation_greenshoe"])
bloque, liberable = float(op["actions_sous_lockup"]), float(op["actions_liberables_avant_180j"])
crois_t3 = trim["chiffre_affaires"].iloc[-1] / trim["chiffre_affaires"].iloc[-2] - 1
marge_t3 = trim["marge_operationnelle"].iloc[-1]
nb_risques = risques["categorie"].value_counts()

alertes = pd.DataFrame([
    {"risque S-1": f"Marché et sentiment ({nb_risques.get('Marché', 0)} risque(s) « Marché »)", "horizon": "J1 à J+30",
     "indicateur": "VIX de clôture", "dernière valeur": f"{vix_hist.iloc[-1]:.1f} ({vix_hist.index[-1].date()})",
     "seuil d'alerte": f"> {vix_p90:.1f} (90e centile depuis 2016)", "action pour le comité": "Différer la 2e tranche d'achat"},
    {"risque S-1": "Euphorie qui se dégonfle (H4)", "horizon": "J+20 / J+30",
     "indicateur": "CAR d'ANT vs Nasdaq-100 (section 4 bis.4)", "dernière valeur": "calculé à partir de J+1 (20/11)",
     "seuil d'alerte": f"< {ecart_mega_tech:+.0%} (médiane des IPO tech ≥ 1 Md$ à 20 j)", "action pour le comité": "Ne pas renforcer avant J+30"},
    {"risque S-1": "Offre d'actions (lock-up)", "horizon": "17/05/2027",
     "indicateur": "Actions libérables / flottant initial", "dernière valeur": f"{bloque / flottant:.0f}× le flottant ({liberable / 1e9:.1f} Md avant 180 j)",
     "seuil d'alerte": "J−30 avant l'échéance", "action pour le comité": "Réduire ou couvrir si forte surperformance"},
    {"risque S-1": f"Coûts de calcul ({nb_risques.get('Coûts de calcul', 0)} risques) et pertes", "horizon": "1ers résultats trimestriels",
     "indicateur": "Croissance trimestrielle du CA · marge opérationnelle", "dernière valeur": f"{crois_t3:+.0%} · {marge_t3:+.0%} (T3 2026)",
     "seuil d'alerte": "Croissance < +20 % avec marge < −10 %", "action pour le comité": "Réviser la pondération cible à la baisse"},
    {"risque S-1": "Taux et valorisation", "horizon": "Continu",
     "indicateur": "Taux US à 10 ans (DGS10) · multiple vs pairs", "dernière valeur": f"{taux_actuel:.2f} % · {capi_ant / ca_ttm_ant:.0f}× le CA",
     "seuil d'alerte": f"> {taux_ref + 0.5:.2f} % (+50 points de base vs la veille de l'IPO)", "action pour le comité": "Privilégier les acteurs déjà rentables"},
])
alertes
""")

md(r"""
**Lecture.** Le VIX est déjà au 85e centile : il franchirait son seuil d'alerte (90e centile) au premier choc. Le lock-up est le risque le plus mécanique : les actions qui pourront être vendues à partir de mai représentent plus de dix fois le flottant initial.
""")

md(r"""
## Annexe – Usage de l'IA générative
Outils utilisés : Claude (Anthropic) pour la collecte et la structuration des données, l'écriture du code de ce notebook et la relecture. Tous les choix de cadrage, de filtrage et de modélisation ont été relus et doivent pouvoir être expliqués à l'oral par chaque membre de l'équipe (Gwanael PANG, Mehdi GUEDIDER, Moufdi BELBOUAB).
""")

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb["metadata"]["language_info"] = {"name": "python"}
nbf.write(nb, "Mission3_IPO_Anthropic.ipynb")
print("notebook écrit :", len(cells), "cellules")
