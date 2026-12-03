"""Table « opération » : chiffres clés de l'IPO d'Anthropic extraits du prospectus S-1/A n°3 (17/11/2026),
du S-1MEF (18/11/2026) et du communiqué de fixation du prix (18/11/2026). Montants en millions de dollars."""
import pandas as pd
OUT = "data"
S1 = "SEC EDGAR – S-1/A n°3 du 17/11/2026 (accession 0001628280-26-074338)"
MEF = "SEC EDGAR – S-1MEF du 18/11/2026 (accession 0001628280-26-074904)"
PR = "Communiqué Anthropic « Anthropic prices initial public offering », 18/11/2026"
CN = "CNBC, 18/11/2026"

op = [
 ("identite", "emetteur", "Anthropic, PBC", "", S1),
 ("identite", "forme_juridique", "Public benefit corporation (Delaware), constituée en janvier 2021", "", S1),
 ("identite", "cik_sec", "2130357", "", "SEC EDGAR"),
 ("identite", "marche_symbole", "Nasdaq Global Select Market – ANT", "", S1),
 ("identite", "chefs_de_file", "Goldman Sachs & Co. LLC ; Morgan Stanley & Co. LLC", "", PR),
 ("calendrier", "depot_confidentiel_drs", "2026-06-01", "date", "SEC EDGAR"),
 ("calendrier", "s1_public", "2026-10-26", "date", "SEC EDGAR"),
 ("calendrier", "s1a_fourchette_de_prix", "2026-11-10", "date", "SEC EDGAR (S-1/A n°2)"),
 ("calendrier", "enregistrement_effectif_et_prix", "2026-11-18", "date", PR),
 ("calendrier", "premier_jour_de_cotation", "2026-11-19", "date", PR),
 ("calendrier", "reglement_livraison", "2026-11-20", "date", PR),
 ("calendrier", "fin_lockup_180j_estimee", "2027-05-17", "date (calcul : prospectus du 18/11/2026 + 180 j ; à confirmer au prospectus définitif)", S1),
 ("calendrier", "fin_lockup_365j_estimee", "2027-11-18", "date (calcul : 18/11/2026 + 365 j ; fondateurs et porteurs > 0,5 %)", S1),
 ("offre", "fourchette_basse_usd", 70.00, "$/action", S1),
 ("offre", "fourchette_haute_usd", 78.00, "$/action", S1),
 ("offre", "prix_offre_usd", 83.00, "$/action", PR),
 ("offre", "revision_prix_vs_milieu_fourchette", round(83/74-1, 4), "ratio (83/74 - 1)", "calcul"),
 ("offre", "actions_offertes_initial", 825_000_000, "actions", S1),
 ("offre", "actions_offertes_final", 980_000_000, "actions", PR),
 ("offre", "dont_actions_nouvelles_emetteur", 956_351_354, "actions", PR),
 ("offre", "dont_actions_cedees_actionnaires", 23_648_646, "actions", PR),
 ("offre", "option_surallocation_greenshoe", 147_000_000, "actions", PR),
 ("offre", "montant_brut_offre_publique_musd", round(980_000_000*83/1e6, 1), "M$ (980 M × 83 $)", "calcul"),
 ("offre", "placement_prive_concomitant_musd", 26_000, "M$ (Google, NVIDIA, AMD, Broadcom, Micron, Microsoft, TSMC)", S1),
 ("offre", "actions_classe_a_post_offre_hyp_74usd", 7_427_991_791, "actions (hypothèse S-1 à 74 $, avant relèvement)", S1),
 ("offre", "actions_toutes_classes_post_offre_hyp_74usd", 13_086_672_593, "actions (hypothèse S-1 à 74 $)", S1),
 ("offre", "actions_toutes_classes_post_offre_estim_83usd", 13_203_574_257, "actions (estimation : +155 M nouvelles, placement privé recalculé à 83 $)", "calcul"),
 ("offre", "capitalisation_au_prix_offre_musd_estim", round(13_203_574_257*83/1e6), "M$ (actions en circulation, hors dilution)", "calcul"),
 ("offre", "capitalisation_diluee_presse_musd", 1_500_000, "M$ (environ, entièrement diluée)", CN),
 ("offre", "derniere_valorisation_privee_musd", 965_000, "M$ (Series H, mai 2026)", "Dossier de mission / presse"),
 ("offre", "actions_sous_lockup", 15_500_000_000, "actions (environ, équivalent classe A)", S1),
 ("offre", "actions_liberables_avant_180j", 3_700_000_000, "actions (environ)", S1),
 ("gouvernance", "droits_de_vote_classe_f_fondateurs", 0.501, "part des voix", S1),
 ("gouvernance", "societe_controlee_nasdaq", "oui", "", S1),
 ("gouvernance", "part_capital_amazon", 0.147, "part du capital post-offre", S1),
 ("gouvernance", "part_capital_google", 0.137, "part du capital post-offre", S1),
 ("financier", "ca_9m_2026_musd", 33_242, "M$", S1),
 ("financier", "ca_9m_2025_musd", 2_545, "M$", S1),
 ("financier", "ca_ttm_t3_2026_musd", 2_040+4_731+11_555+16_956, "M$ (T4 2025 à T3 2026)", "calcul"),
 ("financier", "ca_s1_2026_musd", 4_731+11_555, "M$", "calcul"),
 ("financier", "ca_run_rate_fin_octobre_2026_musd", 81_000, "M$ (environ, annualisé)", "S-1/A n°2 via CNBC"),
 ("financier", "resultat_operationnel_9m_2026_musd", -1_260, "M$", S1),
 ("financier", "resultat_net_9m_2026_musd", -104_039, "M$ (dont -94 324 de variation de juste valeur)", S1),
 ("financier", "tresorerie_30_09_2026_musd", 131_845, "M$", S1),
 ("financier", "tresorerie_pro_forma_ajustee_musd", 212_684, "M$ (hypothèse 74 $)", S1),
 ("financier", "clients_plus_100k_ttm", 11_900, "clients (> 11 900 au 30/09/2026)", S1),
 ("multiples", "capi_sur_ca_ttm", round(13_203_574_257*83/1e6/35_282, 1), "x (capitalisation estimée / CA TTM)", "calcul"),
 ("multiples", "capi_sur_ca_run_rate", round(13_203_574_257*83/1e6/81_000, 1), "x (capitalisation estimée / run-rate octobre)", "calcul"),
]
pd.DataFrame(op, columns=["rubrique", "indicateur", "valeur", "unite", "source"]).to_csv(f"{OUT}/ant_operation.csv", index=False)

q = pd.DataFrame({
 "trimestre": ["2025T1","2025T2","2025T3","2025T4","2026T1","2026T2","2026T3"],
 "fin_periode": ["2025-03-31","2025-06-30","2025-09-30","2025-12-31","2026-03-31","2026-06-30","2026-09-30"],
 "chiffre_affaires": [376,787,1382,2040,4731,11555,16956],
 "calcul_et_infrastructure": [944,1390,2047,2945,3387,5558,9863],
 "personnel": [218,320,489,812,1295,1857,1711],
 "reglement_bartz": [0,0,1500,0,0,0,0],
 "ventes_marketing_partenariats": [24,96,202,246,1033,2135,2361],
 "autres_charges_operationnelles": [125,181,233,873,683,1031,3588],
 "total_charges_operationnelles": [1311,1987,4471,4876,6398,10581,17523],
 "resultat_operationnel": [-935,-1200,-3089,-2836,-1667,974,-567],
 "produits_interets": [51,64,124,192,349,762,1248],
 "variation_juste_valeur_obligations_convertibles": [-5701,-5241,-9165,-14201,-12791,-59597,-21936],
 "resultat_net": [-6592,-6377,-12138,-16858,-14439,-66309,-23291],
 "remuneration_en_actions": [105,181,305,574,924,1300,1100],
})
q["croissance_ca_trimestrielle"] = q["chiffre_affaires"].pct_change().round(3)
q["calcul_en_pct_ca"] = (q["calcul_et_infrastructure"]/q["chiffre_affaires"]).round(3)
q["marge_operationnelle"] = (q["resultat_operationnel"]/q["chiffre_affaires"]).round(3)
q["source"] = S1 + " – Quarterly Results of Operations (M$)"
q.to_csv(f"{OUT}/ant_financier_trimestriel.csv", index=False)

a = pd.DataFrame({
 "periode": ["2023","2024","2025","9M 2025","9M 2026"],
 "chiffre_affaires": [41,386,4585,2545,33242], "calcul_et_infrastructure": [433,2522,7326,4381,18808],
 "personnel": [95,454,1839,1027,4863], "reglement_bartz": [0,0,1500,1500,0],
 "ventes_marketing_partenariats": [2,43,568,322,5529], "autres_charges_operationnelles": [62,347,1412,539,5302],
 "total_charges_operationnelles": [592,3366,12645,7769,34502], "resultat_operationnel": [-551,-2980,-8060,-5224,-1260],
 "variation_juste_valeur": [-1045,-5434,-34308,-20107,-94324], "resultat_net": [-1531,-8309,-41965,-25107,-104039],
 "bpa_dilue_usd": [-1.42,-5.43,-23.04,-13.90,-50.10],
})
a["source"] = S1 + " – Summary Consolidated Financial Data (M$)"
a.to_csv(f"{OUT}/ant_financier_annuel.csv", index=False)

risks = [
 ("Sécurité des modèles", "Comportements non voulus, mal alignés ou autonomes des modèles"),
 ("Technologie", "Capacité à rester à la frontière des modèles les plus avancés"),
 ("Coûts de calcul", "Accès à une puissance de calcul suffisante et bien allouée"),
 ("Coûts de calcul", "Contraintes sur les intrants critiques du calcul (puces, énergie)"),
 ("Personnes clés", "Dépendance aux cofondateurs, dirigeants et chercheurs clés"),
 ("Personnes clés", "Maintien de la culture d'entreprise pendant la croissance"),
 ("Concurrence", "Concurrence intense"),
 ("Marché", "Marché de l'IA se développant plus lentement que prévu"),
 ("Sécurité des modèles", "Préjudices causés par des usages malveillants, défaillance des garde-fous"),
 ("Juridique / réglementaire", "Responsabilité, contentieux et actions réglementaires liés aux préjudices"),
 ("Concentration clients", "Part importante du CA concentrée sur peu de clients et canaux"),
 ("Historique court", "Historique d'exploitation limité dans une industrie naissante"),
 ("Croissance", "Croissance récente non représentative de la croissance future"),
 ("Juridique / réglementaire", "Environnement réglementaire et politique incertain"),
 ("Coûts de calcul", "Dépendance à quelques fournisseurs cloud qui sont aussi actionnaires et clients"),
 ("Gouvernance", "Structure du capital inhabituelle, influence limitée des porteurs de classe A"),
 ("Gouvernance", "Concentration des droits de vote (LTBT et Founder LLC)"),
 ("Gouvernance", "Statut de PBC : arbitrage possible au détriment des intérêts financiers"),
]
r = pd.DataFrame(risks, columns=["categorie", "risque_resume_fr"]); r.insert(0, "rang_dans_resume", range(1, len(r)+1))
r["source"] = S1 + " – Risk Factors Summary (traduction résumée)"
r.to_csv(f"{OUT}/ant_facteurs_risque.csv", index=False)
print("ok")
