"""Assemble les tables en un classeur Excel de consultation (les CSV restent la source pour le notebook)."""
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
D = "data"

dico = [
 # fichier, colonne, description
 ("ant_operation.csv", "rubrique / indicateur / valeur / unite / source", "Fiche d'identité de l'opération, une ligne par indicateur, source citée (S-1/A n°3, S-1MEF, communiqué de prix, calculs)."),
 ("ant_financier_trimestriel.csv", "chiffre_affaires … resultat_net", "Compte de résultat trimestriel T1 2025 → T3 2026, en M$ (prospectus). Ratios calculés : croissance, coût du calcul / CA, marge opérationnelle."),
 ("ant_financier_annuel.csv", "periode", "2023, 2024, 2025, 9M 2025, 9M 2026 (M$), BPA dilué en $."),
 ("ant_facteurs_risque.csv", "categorie, risque_resume_fr", "18 risques du résumé des facteurs de risque, traduits et catégorisés (base des indicateurs d'alerte)."),
 ("comparables_fondamentaux.csv", "capitalisation_usd, ca_ttm_usd, croissance_ca_yoy, ev_sur_ca, prix_sur_ca, beta", "Instantané Yahoo Finance du jour d'extraction pour 12 comparables IA (multiples, croissance)."),
 ("cours_quotidiens_long.csv", "ticker, date, open, high, low, close, adj_close, volume, rendement_log", "Cours quotidiens depuis 2016 : comparables, ^NDX, ^SOX, ^VIX, ^GSPC. ANT s'ajoute en relançant 01_cours_et_macro.py à partir du 19/11/2026 au soir."),
 ("cours_ajustes_large.csv", "date × ticker", "Même chose en format large (clôtures ajustées), prêt pour un VAR / une étude d'événement."),
 ("fred_macro.csv", "serie, date, valeur", "FRED : DGS10, VIXCLS, FEDFUNDS, T10Y2Y, NASDAQCOM, BAMLH0A0HYM2 (spread high yield)."),
 ("historique_ipo_us_2010_2026.csv", "prix_offre, cloture_j1, rdt_1er_jour, hausse_sup_20pct", "Toutes les IPO « priced » du calendrier Nasdaq 2010-2026 + cours Yahoo (J1, J5…J180) + variables Ritter (VC, double classe, Internet, âge) + contexte de marché (VIX veille, Nasdaq-100 sur 20/60 j, nb d'IPO des 3 mois précédents)."),
 ("historique_ipo_us_2010_2026.csv", "secteur, industrie, tech, cotation_directe, ticker_yahoo", "Secteur et industrie selon la classification Nasdaq ; cotations directes repérées dans la liste de J. Ritter (exclues de l'échantillon) ; symbole actuel quand il a changé (FB → META, SQ → XYZ)."),
 ("historique_ipo_us_2010_2026.csv", "statut_cours", "ok / absent_yahoo / suspect. Filtrer statut_cours == 'ok', est_spac_ou_vehicule == False, penny_stock == False pour l'échantillon de modélisation. Les absentes = biais du survivant à discuter."),
 ("ritter_ipo_mensuel_1960_2026.csv", "rdt_moyen_1er_jour_pct, nb_ipo_net, pct_au_dessus_milieu_fourchette", "Série mensuelle de J. Ritter (IPOALL.xlsx) : rendement moyen du 1er jour et nombre d'IPO, 1960 → sept. 2026. Pour les analyses par décennie et le « marché chaud »."),
 ("ritter_grosses_ipo_argent_laisse.csv", "prix_offre, cloture_j1, actions_offertes, rdt_1er_jour", "Les ~440 IPO US ayant laissé le plus d'argent sur la table depuis 1985 (dont SpaceX, Cerebras). Complète les méga-IPO absentes de Yahoo. ATTENTION : sélection sur un 1er jour positif, ne pas l'utiliser comme échantillon d'entraînement."),
]

lisez = [
 "Mission 3 – Introduction en bourse d'Anthropic (ANT) – données collectées le " + pd.Timestamp.today().strftime("%d/%m/%Y"),
 "Exercice pédagogique : ni conseil en investissement, ni recommandation d'achat ou de vente.",
 "",
 "Faits vérifiés au 19/11/2026 (avant l'ouverture de Wall Street) :",
 "• Prix d'offre fixé le 18/11/2026 à 83 $, au-dessus de la fourchette 70-78 $ (le dossier de mission indiquait la fourchette).",
 "• Offre relevée de 825 M à 980 M d'actions (956,4 M nouvelles + 23,6 M cédées), option de surallocation de 147 M actions → ~81,3 Md$ levés.",
 "• Placement privé concomitant de 26 Md$ (Google, NVIDIA, AMD, Broadcom, Micron, Microsoft, TSMC) au prix d'IPO, non soumis au lock-up.",
 "• Chiffre d'affaires 9M 2026 : 33,2 Md$ (vs 2,5 Md$) ; T3 2026 : 17,0 Md$ ; perte nette 9M : 104 Md$ dont 94 Md$ de juste valeur des convertibles.",
 "• Lock-up : 180 jours (≈ 17/05/2027), 365 jours pour les fondateurs et porteurs > 0,5 % ; ~3,7 Md d'actions libérables plus tôt.",
 "• Le prospectus définitif (424B4) n'était pas encore sur EDGAR au moment de la collecte : chiffres issus du S-1/A n°3 et du communiqué.",
 "",
 "Trois tables demandées par le dossier : OPÉRATION (ant_*), COURS (cours_*, fred_macro, comparables), HISTORIQUE IPO (historique_ipo_*, ritter_*).",
 "Rafraîchir : python scripts/01_cours_et_macro.py (cours ANT dès le 19/11 au soir) ; 02_historique_ipo.py (reprise sur cache).",
 "Historique IPO : 4 873 IPO du calendrier Nasdaq 2010-2026 ; 1 189 dans l'échantillon de modélisation (colonne echantillon_modelisation : hors SPAC, cotations directes, prix < 5 $ et rendements aberrants). Cours désajustés des splits ; 93 % des rendements du 1er jour concordent à ±2 pts avec J. Ritter sur 156 IPO communes.",
 "Limites : ~60 % des IPO absentes de Yahoo (radiées, rachetées, SPAC) → biais du survivant ; la table Ritter des grosses IPO ne contient que des 1ers jours positifs.",
 "Le tableau DICTIONNAIRE décrit chaque fichier ; chaque ligne de ant_operation cite sa source.",
]

sheets = [
 ("ant_operation", "ant_operation.csv"), ("ant_trimestriel", "ant_financier_trimestriel.csv"),
 ("ant_annuel", "ant_financier_annuel.csv"), ("ant_risques", "ant_facteurs_risque.csv"),
 ("comparables", "comparables_fondamentaux.csv"), ("cours_ajustes", "cours_ajustes_large.csv"),
 ("fred_macro", "fred_macro.csv"), ("ipo_historique", "historique_ipo_us_2010_2026.csv"),
 ("ritter_mensuel", "ritter_ipo_mensuel_1960_2026.csv"), ("ritter_grosses_ipo", "ritter_grosses_ipo_argent_laisse.csv"),
]
out = "livrables/Mission3_IPO_Anthropic_donnees.xlsx"
with pd.ExcelWriter(out, engine="openpyxl") as w:
    pd.DataFrame({"Lisez-moi": lisez}).to_excel(w, "LISEZ-MOI", index=False)
    pd.DataFrame(dico, columns=["fichier", "colonnes clés", "description"]).to_excel(w, "DICTIONNAIRE", index=False)
    for name, f in sheets:
        pd.read_csv(f"{D}/{f}").to_excel(w, name, index=False)

wb = load_workbook(out)
hdr = PatternFill("solid", start_color="1F3864"); hf = Font(name="Arial", bold=True, color="FFFFFF", size=10)
for ws in wb.worksheets:
    for row in ws.iter_rows():
        for c in row:
            c.font = Font(name="Arial", size=10)
    for c in ws[1]:
        c.font = hf; c.fill = hdr; c.alignment = Alignment(wrap_text=True, vertical="center")
    ws.freeze_panes = "A2"
    for col in ws.columns:
        L = max((len(str(c.value)) for c in list(col)[:200] if c.value is not None), default=8)
        ws.column_dimensions[col[0].column_letter].width = min(max(10, L + 2), 60 if ws.title != "LISEZ-MOI" else 140)
for ws_name in ["DICTIONNAIRE"]:
    for row in wb[ws_name].iter_rows(min_row=2):
        for c in row: c.alignment = Alignment(wrap_text=True, vertical="top")
wb.save(out); print("ok", out)
