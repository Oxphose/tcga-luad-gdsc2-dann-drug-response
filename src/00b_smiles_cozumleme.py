# -*- coding: utf-8 -*-
"""
ADIM 0b: GDSC2 BİLEŞİKLERİ İÇİN RESMİ API'LERDEN (PUBCHEM & CHEMBL) SMILES ÇÖZÜMLEME
- Öncelik: INCHI_KEY -> PubChem PUG-REST -> ChEMBL REST API -> İlaç Adı (yalnızca biyolojik olmayanlar)
- Her SMILES RDKit ile doğrulanır ve kaynak sütunu (smiles_source) kaydedilir.
"""

import sys
import time
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg


def valid_smiles(smi: str):
    if not smi or not isinstance(smi, str):
        return None
    mol = Chem.MolFromSmiles(smi.strip())
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def query_pubchem_inchikey(session: requests.Session, inchikey: str):
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/inchikey/{quote(inchikey)}/property/IsomericSMILES,CanonicalSMILES/JSON"
    r = session.get(url, timeout=15)
    if r.status_code != 200:
        return None
    props = r.json().get("PropertyTable", {}).get("Properties", [])
    if not props:
        return None
    p = props[0]
    return p.get("IsomericSMILES") or p.get("CanonicalSMILES") or p.get("SMILES") or p.get("ConnectivitySMILES")


def query_chembl_id(session: requests.Session, chembl_id: str):
    url = f"https://www.ebi.ac.uk/chembl/api/data/molecule/{quote(chembl_id)}.json"
    r = session.get(url, timeout=15)
    if r.status_code != 200:
        return None
    structs = r.json().get("molecule_structures") or {}
    return structs.get("canonical_smiles")


def query_pubchem_name(session: requests.Session, name: str):
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{quote(name)}/property/IsomericSMILES,CanonicalSMILES/JSON"
    r = session.get(url, timeout=15)
    if r.status_code != 200:
        return None
    props = r.json().get("PropertyTable", {}).get("Properties", [])
    if not props:
        return None
    p = props[0]
    return p.get("IsomericSMILES") or p.get("CanonicalSMILES") or p.get("SMILES") or p.get("ConnectivitySMILES")


def main() -> None:
    out_path = cfg.RAW_GDSC_DIR / "gdsc2_compounds_resolved.csv"
    if out_path.exists() and out_path.stat().st_size > 0:
        df_old = pd.read_csv(out_path)
        print(f"[MEVCUT] {out_path.name} ({len(df_old)} ilaç, SMILES dolu: {df_old['canonical_smiles'].notna().sum()})")
        return

    ic50 = pd.read_excel(
        cfg.GDSC_IC50_RAW,
        usecols=["DRUG_ID", "DRUG_NAME", "PUTATIVE_TARGET", "PATHWAY_NAME"],
    ).drop_duplicates(subset=["DRUG_ID"]).sort_values("DRUG_ID")

    comp = pd.read_csv(cfg.GDSC_COMPOUNDS_RAW)
    df = ic50.merge(comp, on="DRUG_ID", how="left", suffixes=("", "_cmp"))

    session = requests.Session()
    session.headers.update({"User-Agent": "Bioinformatics-Thesis-Pipeline/2.0"})

    # Tekil InChIKey / ChEMBL sorgularını önbellekle (aynı bileşiğin farklı ID'leri için hız)
    cache_ik = {}
    cache_ch = {}
    cache_nm = {}

    smiles_list = []
    source_list = []

    for idx, row in df.iterrows():
        smi = None
        src = "UNRESOLVED"

        ik = str(row["INCHI_KEY"]).strip() if pd.notna(row.get("INCHI_KEY")) else ""
        ch = str(row["CHEMBL_ID"]).strip() if pd.notna(row.get("CHEMBL_ID")) else ""
        nm = str(row["DRUG_NAME"]).strip() if pd.notna(row.get("DRUG_NAME")) else ""

        if ik and ik.lower() != "nan":
            if ik not in cache_ik:
                try:
                    cache_ik[ik] = valid_smiles(query_pubchem_inchikey(session, ik))
                except Exception:
                    cache_ik[ik] = None
                time.sleep(0.12)
            if cache_ik[ik]:
                smi = cache_ik[ik]
                src = "PubChem_InChIKey"

        if smi is None and ch and ch.lower() != "nan":
            if ch not in cache_ch:
                try:
                    cache_ch[ch] = valid_smiles(query_chembl_id(session, ch))
                except Exception:
                    cache_ch[ch] = None
                time.sleep(0.12)
            if cache_ch[ch]:
                smi = cache_ch[ch]
                src = "ChEMBL_ID"

        if smi is None and nm and not nm.isdigit():
            # Biyolojik veya belirsiz kombinasyon isimlerini eleme kontrolü
            if nm.lower() not in {"rtrail", "cetuximab"} and "combo" not in nm.lower():
                if nm not in cache_nm:
                    try:
                        cache_nm[nm] = valid_smiles(query_pubchem_name(session, nm))
                    except Exception:
                        cache_nm[nm] = None
                    time.sleep(0.12)
                if cache_nm[nm]:
                    smi = cache_nm[nm]
                    src = "PubChem_Name"

        smiles_list.append(smi)
        source_list.append(src)

    df["canonical_smiles"] = smiles_list
    df["smiles_source"] = source_list
    df.to_csv(out_path, index=False)

    print(f"[TAMAM] {len(df)} GDSC2 ilacı işlendi -> {out_path.name}")
    print(df["smiles_source"].value_counts().to_string())


if __name__ == "__main__":
    main()
