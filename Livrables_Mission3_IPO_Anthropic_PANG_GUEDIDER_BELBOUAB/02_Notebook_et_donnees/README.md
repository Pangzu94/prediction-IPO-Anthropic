# Mission 3 – IPO d'Anthropic (ANT) : jeu de données

**Équipe :** Gwanael PANG, Mehdi GUEDIDER, Moufdi BELBOUAB

Exercice pédagogique (Mastère 2 Data & IA, NEXA) – ni conseil en investissement, ni recommandation.
Collecte du 19/11/2026, avant le premier jour de cotation.

## Les trois tables demandées par le dossier
| Table | Fichiers (`data/`) | Source |
|---|---|---|
| Opération | `ant_operation.csv`, `ant_financier_trimestriel.csv`, `ant_financier_annuel.csv`, `ant_facteurs_risque.csv` | SEC EDGAR (S-1/A n°3, S-1MEF), communiqué de prix Anthropic |
| Cours | `cours_quotidiens_long.csv`, `cours_ajustes_large.csv`, `comparables_fondamentaux.csv`, `fred_macro.csv` | Yahoo Finance (yfinance), FRED |
| Historique IPO | `historique_ipo_us_2010_2026.csv`, `ritter_ipo_mensuel_1960_2026.csv`, `ritter_grosses_ipo_argent_laisse.csv` | Calendrier IPO Nasdaq + Yahoo, Jay Ritter (Univ. de Floride) |

Le classeur `Mission3_IPO_Anthropic_donnees.xlsx` regroupe toutes les tables avec un onglet DICTIONNAIRE.

## Mettre à jour
Lancer les commandes **depuis le dossier racine** de l'archive (celui qui contient `data/`, `raw/` et `scripts/`).

```bash
pip install yfinance pandas openpyxl requests beautifulsoup4 lxml scikit-learn statsmodels scipy matplotlib jupyter
python scripts/01_cours_et_macro.py      # SEUL script à relancer au quotidien : ajoute les cours d'ANT
```
Puis, dans le notebook : *Restart & Run All*. Les prédictions figées (`prediction_ANT_figee*.json`) ne sont jamais écrasées.

Les scripts suivants ne servent qu'à reconstruire l'historique des IPO, déjà présent dans `data/`. Grâce aux caches de `raw/`, ils redonnent exactement la même base :
```bash
python scripts/02_historique_ipo.py      # calendrier Nasdaq + Yahoo + J. Ritter (caches dans raw/)
python scripts/02b_correction_splits.py  # juste après 02 : désajuste les splits
python scripts/02c_secteurs.py           # secteur et industrie (Nasdaq)
python scripts/04_ritter_money_left.py   # grosses IPO (J. Ritter)
```
Si un fichier de `raw/` manque, il est retéléchargé sur le site de J. Ritter. Les PDF sont convertis par `pdftotext` (macOS : `brew install poppler`).

## Points de vigilance (à citer dans le journal des décisions)
- Prix final 83 $ (> fourchette 70-78 $), offre relevée à 980 M d'actions : la fiche du dossier est à mettre à jour.
- Le prospectus définitif (424B4) n'était pas encore publié : les chiffres viennent du S-1/A n°3.
- Échantillon de modélisation : filtrer `echantillon_modelisation == True` (1 189 IPO hors SPAC et cotations directes, prix ≥ 5 $, cours vérifiés).
- Biais du survivant : environ 60 % des IPO 2010-2026 n'ont plus de cours sur Yahoo (`statut_cours`).
- `ritter_grosses_ipo_argent_laisse.csv` ne liste que des IPO dont le 1er jour est positif : description uniquement, pas d'entraînement.
- ANT est hors norme (81 Md$ levés, contre 75 Md$ pour SpaceX) : toute prédiction est une extrapolation.
