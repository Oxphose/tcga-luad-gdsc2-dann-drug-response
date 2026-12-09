# -*- coding: utf-8 -*-
"""
ADIM 1 (v2): HAM VERİ ÖN İŞLEME, TPM-TPM HİZALAMA, TEMİZ KLİNİK ETİKETLEME VE PARMAK İZİ
- GDSC: rnaseq_merged_20260323.csv -> log2(rsem_tpm + 1)
- TCGA-LUAD: TCGA-LUAD.star_tpm.tsv.gz (zaten log2(TPM + 1)) + gencode.v36 probemap -> gen sembolü
- TCGA Klinik: GDC API tablosundan yalnızca Chemotherapy / Pharmaceutical Therapy, NOS kayıtları
  ve (patient_barcode, clean_drug_name) bazında tekilleştirme
- İlaç Parmak İzi: PubChem/ChEMBL'den çözümlenen SMILES -> RDKit Morgan 1024-bit (radius=2)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
from utils import clean_drug_name


def main() -> None:
    print("=" * 70)
    print("1. GDSC RNA-SEQ VERİSİ İŞLENİYOR (ZATEN log2(TPM + 1) ÖLÇEĞİNDE)")
    print("=" * 70)

    gi_df = pd.read_csv(cfg.GDSC_GENE_ID_RAW)
    pc_mask = gi_df["uniprot_id"].notna() | gi_df["refseq_id"].astype(str).str.startswith("NM_")
    protein_coding_genes = set(gi_df.loc[pc_mask, "hgnc_symbol"].dropna().astype(str))
    print(f"  > Protein Kodlayan Referans Gen (HGNC): {len(protein_coding_genes)}")

    chunks = []
    for chunk in pd.read_csv(
        cfg.GDSC_RNASEQ_CSV,
        usecols=["model_name", "gene_symbol", "rsem_tpm"],
        chunksize=500_000,
    ):
        chunk = chunk.dropna(subset=["gene_symbol", "model_name", "rsem_tpm"])
        chunk = chunk[chunk["gene_symbol"].isin(protein_coding_genes)]
        chunks.append(chunk)

    gdsc_long = pd.concat(chunks, ignore_index=True)
    del chunks

    max_raw = float(gdsc_long["rsem_tpm"].max())
    assert max_raw < 25.0, f"Beklenmeyen doğrusal TPM ölçeği (max={max_raw}); log2 kontrolü gerekli!"
    gdsc_pivot = gdsc_long.pivot_table(
        index="gene_symbol", columns="model_name", values="rsem_tpm", aggfunc="mean"
    )
    del gdsc_long

    gdsc_log2 = gdsc_pivot.astype(np.float32)
    del gdsc_pivot
    print(f"  > GDSC Matrisi (Protein Kodlayan): {gdsc_log2.shape[0]} gen x {gdsc_log2.shape[1]} hücre hattı")

    print("\n" + "=" * 70)
    print("2. TCGA-LUAD STAR TPM VERİSİ İŞLENİYOR (log2(TPM + 1), PRİMER TÜMÖR -01)")
    print("=" * 70)

    probemap = pd.read_csv(cfg.TCGA_PROBEMAP_RAW, sep="\t", usecols=["id", "gene"])
    id_to_gene = dict(zip(probemap["id"].astype(str), probemap["gene"].astype(str)))

    tcga_raw = pd.read_csv(cfg.TCGA_TPM_RAW, sep="\t", index_col=0)
    print(f"  > Ham TCGA Ensembl Satır Sayısı: {tcga_raw.shape[0]} | Örnek Sütun Sayısı: {tcga_raw.shape[1]}")

    tumor_cols = [c for c in tcga_raw.columns if len(c) >= 15 and c[13:15] == "01"]
    non_tumor_cols = [c for c in tcga_raw.columns if c not in set(tumor_cols)]
    print(f"  > Primer Tümör (-01) Sütun     : {len(tumor_cols)} (Hariç tutulan normal/diğer: {len(non_tumor_cols)})")

    tcga_tumor = tcga_raw[tumor_cols].astype(np.float32).copy()
    del tcga_raw

    mapped_genes = pd.Series([id_to_gene.get(str(eid), None) for eid in tcga_tumor.index], index=tcga_tumor.index)
    valid_mask = mapped_genes.notna() & (mapped_genes != "") & (mapped_genes != "nan")
    tcga_tumor = tcga_tumor.loc[valid_mask].copy()
    tcga_tumor.index = mapped_genes.loc[valid_mask].values
    tcga_tumor.index.name = "gene_symbol"

    n_before_gene_dedup = tcga_tumor.shape[0]
    if tcga_tumor.index.duplicated().any():
        tcga_tumor = tcga_tumor.groupby(level=0).mean()
    print(f"  > Gen Sembolü Tekilleştirme    : {n_before_gene_dedup} -> {tcga_tumor.shape[0]} benzersiz gen")

    tcga_tumor.columns = [c[:12] for c in tcga_tumor.columns]
    n_dup_pts = int(tcga_tumor.columns.duplicated().sum())
    if n_dup_pts > 0:
        tcga_tumor = tcga_tumor.T.groupby(level=0).mean().T
    print(f"  > Tekilleştirilmiş Hasta (-01): {tcga_tumor.shape[1]} (Birleştirilen tekrar tümör örneği: {n_dup_pts})")

    print("\n" + "=" * 70)
    print("3. ORTAK GEN KÜMESİ, ÖLÇEK DOĞRULAMA VE KAYIT")
    print("=" * 70)

    common_genes = sorted(list(set(gdsc_log2.index).intersection(set(tcga_tumor.index))))
    print(f"  > Ortak Gen Sayısı: {len(common_genes)}")
    with open(cfg.OUT_COMMON_GENES, "w", encoding="utf-8") as f:
        for g in common_genes:
            f.write(f"{g}\n")

    gdsc_log2 = gdsc_log2.loc[common_genes]
    tcga_tumor = tcga_tumor.loc[common_genes]

    g_vals = gdsc_log2.values
    t_vals = tcga_tumor.values
    print(f"  > GDSC log2(TPM+1) Dağılım -> min={np.nanmin(g_vals):.3f}, median={np.nanmedian(g_vals):.3f}, mean={np.nanmean(g_vals):.3f}, max={np.nanmax(g_vals):.3f}")
    print(f"  > TCGA log2(TPM+1) Dağılım -> min={np.nanmin(t_vals):.3f}, median={np.nanmedian(t_vals):.3f}, mean={np.nanmean(t_vals):.3f}, max={np.nanmax(t_vals):.3f}")

    gdsc_log2.to_csv(cfg.OUT_GDSC_LOG2, compression="gzip")
    tcga_tumor.to_csv(cfg.OUT_TCGA_LOG2, compression="gzip")

    print("\n" + "=" * 70)
    print("4. TCGA KLİNİK VERİLERİ (TEDAVİ TİPİ FİLTRESİ VE TEKİLLEŞTİRME)")
    print("=" * 70)

    clinical = pd.read_csv(cfg.TCGA_GDC_TREATMENTS_TSV, sep="\t")
    pd.set_option("display.max_columns", 15)
    pd.set_option("display.width", 1000)
    print("\n--- Ham treatment_type vs treatment_outcome Çapraz Tablosu ---")
    print(pd.crosstab(clinical["treatment_type"].fillna("Eksik/Yok"), clinical["treatment_outcome"].fillna("Eksik/Yok"), margins=True))

    recist_std = {"Complete Response": 0, "Partial Response": 0, "Stable Disease": 1, "Progressive Disease": 1}
    recist_strict = {"Complete Response": 0, "Partial Response": 0, "Progressive Disease": 1}

    clinical["label_standard"] = clinical["treatment_outcome"].map(recist_std)
    clinical["label_strict"] = clinical["treatment_outcome"].map(recist_strict)

    labeled = clinical.dropna(subset=["label_standard"]).copy()
    print(f"\n  > Geçerli RECIST Yanıtı Olan Satır : {len(labeled)}")

    allowed_types = {"Chemotherapy", "Pharmaceutical Therapy, NOS"}
    excluded_type_df = labeled[~labeled["treatment_type"].isin(allowed_types)]
    if len(excluded_type_df) > 0:
        print("  > Tedavi Tipi Nedeniyle Çıkarılan Satırlar:")
        print(excluded_type_df["treatment_type"].value_counts(dropna=False).to_string())
    labeled = labeled[labeled["treatment_type"].isin(allowed_types)].copy()

    n_before_agent = len(labeled)
    labeled = labeled[~labeled["therapeutic_agents"].isin(["'--", "Unknown"]) & labeled["therapeutic_agents"].notna()].copy()
    print(f"  > İlaç Adı Olmayan Satır Çıkarıldı  : {n_before_agent - len(labeled)} -> Kalan: {len(labeled)}")

    labeled["clean_drug_name"] = labeled["therapeutic_agents"].apply(clean_drug_name)
    labeled = labeled.rename(columns={
        "therapeutic_agents": "drug_name",
        "treatment_outcome": "recist_outcome",
    })

    # Tekrarlanan (patient_barcode, clean_drug_name) satırlarının temizlenmesi
    n_before_exact = len(labeled)
    labeled = labeled.drop_duplicates(subset=["patient_barcode", "clean_drug_name", "recist_outcome"]).copy()
    print(f"  > Birebir Tekrar Satır Temizlendi   : {n_before_exact - len(labeled)} -> Kalan: {len(labeled)}")

    n_before_pat_drug = len(labeled)
    if labeled.duplicated(subset=["patient_barcode", "clean_drug_name"]).any():
        # Aynı hasta-ilaç çiftinde farklı zamanlarda birden fazla yanıt varsa en kötü yanıt (PD > SD > PR/CR) esas alınır
        agg_rows = []
        for (pid, cname), grp in labeled.groupby(["patient_barcode", "clean_drug_name"], sort=False):
            if len(grp) == 1:
                agg_rows.append(grp.iloc[0])
            else:
                worst = grp.sort_values(
                    by=["label_standard", "label_strict"],
                    ascending=[False, False],
                    na_position="last",
                ).iloc[0].copy()
                agg_rows.append(worst)
        labeled = pd.DataFrame(agg_rows).reset_index(drop=True)
    print(f"  > Aynı Hasta-İlaç Çifti Birleştirildi: {n_before_pat_drug - len(labeled)} -> Net Kayıt: {len(labeled)}")

    export_cols = [
        "patient_barcode", "drug_name", "clean_drug_name", "treatment_type",
        "recist_outcome", "label_standard", "label_strict",
    ]
    export_clin = labeled[export_cols].copy()
    export_clin.to_csv(cfg.OUT_TCGA_LABELS, index=False)

    exp_pts = set(tcga_tumor.columns)
    clin_pts = set(export_clin["patient_barcode"])
    print(f"  > Benzersiz Hasta Sayısı             : {export_clin['patient_barcode'].nunique()}")
    print(f"  > Ekspresyonu Olan Klinik Hasta      : {len(exp_pts & clin_pts)} / {len(clin_pts)}")
    print(f"  > Standart Etiket (0/1)              : Sensitif={int((export_clin['label_standard']==0).sum())}, Dirençli={int((export_clin['label_standard']==1).sum())}")
    print(f"  > Katı Etiket (SD Hariç)             : Sensitif={int((export_clin['label_strict']==0).sum())}, Dirençli={int((export_clin['label_strict']==1).sum())}")

    p_distinct_drugs = export_clin.groupby("patient_barcode")["clean_drug_name"].nunique()
    multi_pts = p_distinct_drugs[p_distinct_drugs > 1].index
    if len(multi_pts) > 0:
        multi_df = export_clin[export_clin["patient_barcode"].isin(multi_pts)]
        same_ratio = (multi_df.groupby("patient_barcode")["label_standard"].nunique() == 1).mean()
        print(f"  > Birden Fazla İlaç Alan Hasta       : {len(multi_pts)} (Etiket özdeşliği: %{same_ratio*100:.1f})")

    print("\n" + "=" * 70)
    print("5. GDSC2 İLAÇ METAVERİSİ VE MORGAN FINGERPRINT (1024-BIT) ÜRETİMİ")
    print("=" * 70)

    resolved_path = cfg.RAW_GDSC_DIR / "gdsc2_compounds_resolved.csv"
    comp_df = pd.read_csv(resolved_path)
    comp_df.to_csv(cfg.OUT_DRUG_META, index=False)

    morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    fp_records, valid_ids, failed_smiles = [], [], []
    for _, row in comp_df.iterrows():
        smi = row.get("canonical_smiles")
        d_id = int(row["DRUG_ID"])
        if pd.isna(smi) or not str(smi).strip():
            continue
        mol = Chem.MolFromSmiles(str(smi).strip())
        if mol is not None:
            fp = morgan_gen.GetFingerprintAsNumPy(mol).astype(np.int8)
            fp_records.append(fp)
            valid_ids.append(d_id)
        else:
            failed_smiles.append((d_id, row.get("DRUG_NAME"), smi))

    fp_df = pd.DataFrame(fp_records, index=valid_ids)
    fp_df.index.name = "DRUG_ID"
    fp_df.to_csv(cfg.OUT_DRUG_FP, compression="gzip")

    unresolved_df = comp_df[~comp_df["DRUG_ID"].isin(valid_ids)][
        ["DRUG_ID", "DRUG_NAME", "TARGET", "TARGET_PATHWAY", "smiles_source"]
    ].copy()
    unresolved_df.to_csv(cfg.RESULTS_DIR / "unresolved_smiles_gdsc2.csv", index=False, encoding="utf-8-sig")

    print(f"  > GDSC2 Benzersiz İlaç Sayısı        : {len(comp_df)}")
    print(f"  > Geçerli Parmak İzi Kapsamı         : {len(fp_df)} / {len(comp_df)} (%{len(fp_df)/len(comp_df)*100:.1f})")
    print(f"  > RDKit Parse Hatası                 : {len(failed_smiles)}")
    print(f"  > SMILES Çözülemeyen Yolak Dağılımı  :")
    print(unresolved_df["TARGET_PATHWAY"].fillna("Unclassified").value_counts().to_string())

    print("\n" + "=" * 70)
    print("[TAMAMLANDI] Adım 1 (v2) başarıyla tamamlandı.")
    print("=" * 70)


if __name__ == "__main__":
    main()
