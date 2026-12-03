"""Parse la table « Money left on the table in IPOs by firm » de J. Ritter (445 plus grosses IPO US depuis 1985,
mise à jour 12/11/2026) : prix d'offre, 1er cours de clôture, nombre d'actions -> rendement du 1er jour sans biais du survivant."""
import re, pandas as pd, numpy as np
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

rows=[]
pat=re.compile(r"^\s*\$?([\d,]+)\s+(.+?)\s+(\d{6})\s+\$([\d.]+)\s+\$([\d.]+)\s+([\d,]+)\s+(\S+)?\s*$")
for line in open(source_ritter("money.txt", "money-left-on-the-table-in-IPOs.pdf")):
    m=pat.match(line)
    if m:
        amt,name,d,op,cl,sh,tk=m.groups()
        rows.append(dict(argent_laisse_usd=float(amt.replace(",","")),societe=name.strip().rstrip("*"),
            tranche_internationale="*" in name,date_ipo=pd.to_datetime(d,format="%y%m%d"),
            prix_offre=float(op),cloture_j1=float(cl),actions_offertes=float(sh.replace(",","")),ticker=tk))
df=pd.DataFrame(rows)
df["rdt_1er_jour"]=df.cloture_j1/df.prix_offre-1
df["montant_leve_usd"]=df.prix_offre*df.actions_offertes
df["annee"]=df.date_ipo.dt.year
df["source"]="J. Ritter, Money Left on the Table in IPOs by Firm (maj. 12/11/2026)"
df.to_csv("data/ritter_grosses_ipo_argent_laisse.csv",index=False)
print(len(df)); print(df.sort_values("date_ipo").tail(8).to_string())
