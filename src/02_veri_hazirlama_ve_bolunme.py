# -*- coding: utf-8 -*-
"""
ADIM 2 (v2): HÜCRE HATTI KÖR TRAIN/VAL/TEST BÖLÜNME VE SIZINTISIZ NORMALİZASYON
- Hücre hattı bazlı (%70 Train / %10 Validation / %20 Test) sızıntısız bölünme
- NaN doldurma (medyan) ve StandardScaler YALNIZCA eğitim hücre hatlarına fit edilir
- İndeks tabanlı kompakt .npy matrisleri ve TCGA ölçekleme koşulları kaydedilir
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg


def main() -> None:
    np.random.seed(cfg.RANDOM_SEED)

    print("=" * 70)
    print("1. İŞLENMİŞ MATRİSLER VE DOZ-YANIT VERİSİ OKUNUYOR")
    print("=" * 70)

    gdsc_exp = pd.read_csv(cfg.OUT_GDSC_LOG2, index_col=0, compression="gzip").T
    tcga_exp = pd.read_csv(cfg.OUT_TCGA_LOG2, index_col=0, compression="gzip").T
    drug_fp = pd.read_csv(cfg.OUT_DRUG_FP, index_col=0, compression="gzip")

    # Gen sırasının birebir aynı olduğunu doğrula
    assert list(gdsc_exp.columns) == list(tcga_exp.columns), "HATA: GDSC ve TCGA gen sıralaması uyuşmuyor!"
    print(f"  > GDSC: {gdsc_exp.shape} | TCGA: {tcga_exp.shape} | İlaç FP: {drug_fp.shape}")
    print(f"  > Ham NaN sayısı -> GDSC: {int(gdsc_exp.isna().sum().sum())} | TCGA: {int(tcga_exp.isna().sum().sum())}")

    ic50_raw = pd.read_excel(cfg.GDSC_IC50_RAW)
    ic50_df = ic50_raw[["CELL_LINE_NAME", "DRUG_ID", "LN_IC50", "Z_SCORE"]].dropna().copy()
    ic50_df["DRUG_ID"] = ic50_df["DRUG_ID"].astype(int)
    ic50_df["binary_label"] = (ic50_df["Z_SCORE"] > 0).astype(int)

    ic50_df = ic50_df[ic50_df["CELL_LINE_NAME"].isin(gdsc_exp.index)]
    ic50_df = ic50_df[ic50_df["DRUG_ID"].isin(drug_fp.index)].reset_index(drop=True)
    print(
        f"  > Toplam Geçerli Doz-Yanıt Satırı: {len(ic50_df):,} | "
        f"Hücre Hattı: {ic50_df['CELL_LINE_NAME'].nunique()} | İlaç: {ic50_df['DRUG_ID'].nunique()}"
    )

    print("\n" + "=" * 70)
    print("2. HÜCRE HATTI KÖR (%70 TRAIN / %10 VAL / %20 TEST) BÖLÜNME")
    print("=" * 70)

    gss_test = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=cfg.RANDOM_SEED)
    trainval_idx, test_idx = next(gss_test.split(ic50_df, groups=ic50_df["CELL_LINE_NAME"].values))
    df_trainval = ic50_df.iloc[trainval_idx].copy().reset_index(drop=True)
    df_test = ic50_df.iloc[test_idx].copy().reset_index(drop=True)

    gss_val = GroupShuffleSplit(n_splits=1, test_size=0.125, random_state=cfg.RANDOM_SEED)
    tr_idx, val_idx = next(gss_val.split(df_trainval, groups=df_trainval["CELL_LINE_NAME"].values))
    df_train_full = df_trainval.iloc[tr_idx].copy().reset_index(drop=True)
    df_val = df_trainval.iloc[val_idx].copy().reset_index(drop=True)

    tr_set = set(df_train_full["CELL_LINE_NAME"])
    val_set = set(df_val["CELL_LINE_NAME"])
    te_set = set(df_test["CELL_LINE_NAME"])
    assert len(tr_set & val_set) == 0, "Sızıntı: Train-Val ortak hücre hattı!"
    assert len(tr_set & te_set) == 0, "Sızıntı: Train-Test ortak hücre hattı!"
    assert len(val_set & te_set) == 0, "Sızıntı: Val-Test ortak hücre hattı!"

    # Eğitim setinde Z_SCORE > 0 tabanlı sınıf dengeleme
    n_sens_tr = int((df_train_full["binary_label"] == 0).sum())
    n_res_tr = int((df_train_full["binary_label"] == 1).sum())
    n_tr = min(n_sens_tr, n_res_tr)
    df_tr_s = df_train_full[df_train_full["binary_label"] == 0].sample(n=n_tr, random_state=cfg.RANDOM_SEED)
    df_tr_r = df_train_full[df_train_full["binary_label"] == 1].sample(n=n_tr, random_state=cfg.RANDOM_SEED)
    df_train = pd.concat([df_tr_s, df_tr_r]).sample(frac=1.0, random_state=cfg.RANDOM_SEED).reset_index(drop=True)

    train_cells = sorted(df_train["CELL_LINE_NAME"].unique())
    val_cells = sorted(df_val["CELL_LINE_NAME"].unique())
    test_cells = sorted(df_test["CELL_LINE_NAME"].unique())

    print(f"  > Train (Dengeli)          : {len(df_train):,} satır ({len(train_cells)} hücre hattı)")
    print(f"  > Validation (Doğal)       : {len(df_val):,} satır ({len(val_cells)} hücre hattı)")
    print(f"  > Test (Doğal Prevalans)   : {len(df_test):,} satır ({len(test_cells)} hücre hattı)")

    print("\n" + "=" * 70)
    print("3. SIZINTISIZ İFADE FİLTRESİ, MEDYAN DOLDURMA VE STANDARDSCALER (YALNIZCA TRAIN)")
    print("=" * 70)

    train_medians = gdsc_exp.loc[train_cells].median()
    gdsc_exp_filled = gdsc_exp.fillna(train_medians).fillna(0.0)
    tcga_exp_filled = tcga_exp.fillna(train_medians).fillna(0.0)

    # Sızıntısız ifade/varyans filtresi (StandardScaler'ın düşük ifadeli gürültüyü büyütmesini önler)
    tr_raw_vals = gdsc_exp_filled.loc[train_cells].values
    tr_gene_mean = np.mean(tr_raw_vals, axis=0)
    tr_gene_sd = np.std(tr_raw_vals, axis=0)
    sd_25 = float(np.percentile(tr_gene_sd, 25))
    expr_mask = (tr_gene_mean > 0.5) & (tr_gene_sd > sd_25)
    kept_genes = gdsc_exp_filled.columns[expr_mask].tolist()
    print(f"  > Train İfade Filtresi (mean > 0.5 & SD > %25 kantil [{sd_25:.3f}]): {len(kept_genes)} / {gdsc_exp_filled.shape[1]} gen")

    gdsc_exp_filled = gdsc_exp_filled[kept_genes]
    tcga_exp_filled = tcga_exp_filled[kept_genes]

    scaler = StandardScaler()
    train_mat = gdsc_exp_filled.loc[train_cells].values.astype(np.float32)
    scaler.fit(train_mat)

    gdsc_scaled = scaler.transform(gdsc_exp_filled.values.astype(np.float32))
    gdsc_scaled = np.nan_to_num(gdsc_scaled, nan=0.0).astype(np.float32)

    tcga_vals = tcga_exp_filled.values.astype(np.float32)
    tcga_scaled_gdsc = np.nan_to_num(scaler.transform(tcga_vals), nan=0.0).astype(np.float32)
    tcga_scaled_internal = np.nan_to_num(StandardScaler().fit_transform(tcga_vals), nan=0.0).astype(np.float32)
    tcga_scaled_mean_shift = (tcga_scaled_gdsc - np.mean(tcga_scaled_gdsc, axis=0, keepdims=True)).astype(np.float32)

    cell_names = list(gdsc_exp_filled.index)
    cell_to_i = {c: i for i, c in enumerate(cell_names)}

    np.save(cfg.PROCESSED_DIR / "cell_matrix.npy", gdsc_scaled)
    np.save(cfg.PROCESSED_DIR / "cell_idx_tr.npy", df_train["CELL_LINE_NAME"].map(cell_to_i).values.astype(np.int64))
    np.save(cfg.PROCESSED_DIR / "cell_idx_val.npy", df_val["CELL_LINE_NAME"].map(cell_to_i).values.astype(np.int64))
    np.save(cfg.PROCESSED_DIR / "cell_idx_te.npy", df_test["CELL_LINE_NAME"].map(cell_to_i).values.astype(np.int64))

    np.save(cfg.PROCESSED_DIR / "drug_ids_tr.npy", df_train["DRUG_ID"].values.astype(int))
    np.save(cfg.PROCESSED_DIR / "drug_ids_val.npy", df_val["DRUG_ID"].values.astype(int))
    np.save(cfg.PROCESSED_DIR / "drug_ids_te.npy", df_test["DRUG_ID"].values.astype(int))

    np.save(cfg.PROCESSED_DIR / "y_ic50_tr.npy", df_train["LN_IC50"].values.astype(np.float32))
    np.save(cfg.PROCESSED_DIR / "y_ic50_val.npy", df_val["LN_IC50"].values.astype(np.float32))
    np.save(cfg.PROCESSED_DIR / "y_ic50_te.npy", df_test["LN_IC50"].values.astype(np.float32))

    np.save(cfg.PROCESSED_DIR / "tcga_scaled.npy", tcga_scaled_gdsc)
    np.save(cfg.PROCESSED_DIR / "tcga_internal_scaled.npy", tcga_scaled_internal)
    np.save(cfg.PROCESSED_DIR / "tcga_mean_shifted.npy", tcga_scaled_mean_shift)

    meta = {
        "gene_names": list(gdsc_exp_filled.columns),
        "gdsc_cell_names": cell_names,
        "tcga_patient_barcodes": list(tcga_exp_filled.index),
        "train_cell_lines": train_cells,
        "val_cell_lines": val_cells,
        "test_cell_lines": test_cells,
        "train_drugs": sorted(list(set(df_train["DRUG_ID"]))),
        "val_drugs": sorted(list(set(df_val["DRUG_ID"]))),
        "test_drugs": sorted(list(set(df_test["DRUG_ID"]))),
        "n_total_ic50_rows": int(len(ic50_df)),
        "n_train_rows": int(len(df_train)),
        "n_val_rows": int(len(df_val)),
        "n_test_rows": int(len(df_test)),
    }
    with open(cfg.PROCESSED_DIR / "split_metadata.pkl", "wb") as f:
        pickle.dump(meta, f)
    with open(cfg.PROCESSED_DIR / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    print(f"  [+] Kaydedildi: cell_matrix.npy {gdsc_scaled.shape} | tcga_scaled.npy {tcga_scaled_gdsc.shape}")
    print("=" * 70)
    print("[TAMAMLANDI] Adım 2 (v2) başarıyla bitti.")
    print("=" * 70)


if __name__ == "__main__":
    main()
