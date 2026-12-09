# -*- coding: utf-8 -*-
"""
ADIM 4 (v2): TCGA-LUAD KLİNİK DIŞ DOĞRULAMA VE KARIŞTIRICI (CONFOUNDING) KONTROLÜ
- Tüm çoklu-ID ilaçlar için deterministik birincil ID seçimi (en yüksek eğitim satır sayısı)
- Birincil ve alternatif Docetaxel ID karşılaştırması
- Hasta düzeyi (GDSC train drug-mean merkezli), ilaç-içi (TCGA drug-centered) ve tekil ilaç bazlı AUC
- Eşleştirilmiş 1000 iterasyonlu hasta düzeyi bootstrap güven aralıkları
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
from models import DynamicDANN
from utils import build_drug_lookup, clean_drug_name, match_drug_dynamic


def evaluate_cohort(
    chosen_doce_id,
    tcga_labels,
    primary_map,
    drug_fp,
    train_drugs_set,
    tcga_df_scaled,
    models_dann,
    models_source,
    drug_means_train,
    global_train_mean,
    device,
):
    if chosen_doce_id is None:
        return None

    df_eval = tcga_labels.copy()
    override = {"docetaxel": int(chosen_doce_id)}
    df_eval["drug_id"] = df_eval["drug_name"].apply(
        lambda x: match_drug_dynamic(x, primary_map, override_map=override)
    )

    unmatched_name = df_eval[df_eval["drug_id"].isna()].copy()
    matched = df_eval.dropna(subset=["drug_id"]).copy()
    matched["drug_id"] = matched["drug_id"].astype(int)
    matched = matched[matched["drug_id"].isin(drug_fp.index) & matched["drug_id"].isin(train_drugs_set)]

    no_exp = matched[~matched["patient_barcode"].isin(tcga_df_scaled.index)].copy()
    matched = matched[matched["patient_barcode"].isin(tcga_df_scaled.index)].reset_index(drop=True)

    g_arr = np.array([tcga_df_scaled.loc[bc].values for bc in matched["patient_barcode"]], dtype=np.float32)
    d_arr = np.array([drug_fp.loc[did].values for did in matched["drug_id"]], dtype=np.float32)
    g_tensor = torch.FloatTensor(g_arr).to(device)
    d_tensor = torch.FloatTensor(d_arr).to(device)

    dann_seed_preds, source_seed_preds = [], []
    with torch.no_grad():
        for m_d, m_s in zip(models_dann, models_source):
            dann_seed_preds.append(m_d.predict_task(g_tensor, d_tensor).squeeze(-1).cpu().numpy())
            source_seed_preds.append(m_s.predict_task(g_tensor, d_tensor).squeeze(-1).cpu().numpy())

    drug_means_vec = np.array([drug_means_train.get(d, global_train_mean) for d in matched["drug_id"]])
    dann_centered_seeds = [p - drug_means_vec for p in dann_seed_preds]
    source_centered_seeds = [p - drug_means_vec for p in source_seed_preds]

    matched["score_dann_centered"] = np.mean(dann_centered_seeds, axis=0)
    matched["score_source_centered"] = np.mean(source_centered_seeds, axis=0)

    # Ek Kontrol (v2): TCGA içi ilaç bazlı ortalama merkezleme (ilaç/rejim confounding ayrımı)
    matched["score_dann_tcga_drug_ctr"] = (
        matched["score_dann_centered"] - matched.groupby("drug_id")["score_dann_centered"].transform("mean")
    )
    matched["score_source_tcga_drug_ctr"] = (
        matched["score_source_centered"] - matched.groupby("drug_id")["score_source_centered"].transform("mean")
    )

    patient_level = (
        matched.groupby("patient_barcode")
        .agg({
            "score_dann_centered": "mean",
            "score_source_centered": "mean",
            "score_dann_tcga_drug_ctr": "mean",
            "score_source_tcga_drug_ctr": "mean",
            "label_standard": "max",
            "label_strict": "max",
        })
        .reset_index()
        .sort_values("patient_barcode")
        .reset_index(drop=True)
    )

    y_pat = patient_level["label_standard"].values.astype(int)
    auc_p_dann = float(roc_auc_score(y_pat, patient_level["score_dann_centered"]))
    auc_p_source = float(roc_auc_score(y_pat, patient_level["score_source_centered"]))
    auc_p_dann_tcga_ctr = float(roc_auc_score(y_pat, patient_level["score_dann_tcga_drug_ctr"]))
    auc_p_source_tcga_ctr = float(roc_auc_score(y_pat, patient_level["score_source_tcga_drug_ctr"]))

    # Hasta düzeyi eşleştirilmiş bootstrap
    rng = np.random.RandomState(cfg.RANDOM_SEED)
    n_pts = len(patient_level)
    boot_d, boot_s, boot_diff, boot_d_ctr, boot_s_ctr = [], [], [], [], []
    n_boot_valid = 0
    for _ in range(cfg.BOOTSTRAP_N):
        b_idx = rng.choice(n_pts, size=n_pts, replace=True)
        b_df = patient_level.iloc[b_idx]
        if b_df["label_standard"].nunique() > 1:
            ad = roc_auc_score(b_df["label_standard"], b_df["score_dann_centered"])
            as_ = roc_auc_score(b_df["label_standard"], b_df["score_source_centered"])
            boot_d.append(ad)
            boot_s.append(as_)
            boot_diff.append(ad - as_)
            boot_d_ctr.append(roc_auc_score(b_df["label_standard"], b_df["score_dann_tcga_drug_ctr"]))
            boot_s_ctr.append(roc_auc_score(b_df["label_standard"], b_df["score_source_tcga_drug_ctr"]))
            n_boot_valid += 1

    ci_pd = np.percentile(boot_d, [2.5, 97.5])
    ci_ps = np.percentile(boot_s, [2.5, 97.5])
    ci_diff = np.percentile(boot_diff, [2.5, 97.5])
    ci_pd_ctr = np.percentile(boot_d_ctr, [2.5, 97.5])
    ci_ps_ctr = np.percentile(boot_s_ctr, [2.5, 97.5])

    # Tek-seed hasta AUC'leri
    seed_p_dann, seed_p_source = [], []
    for pd_s, ps_s in zip(dann_centered_seeds, source_centered_seeds):
        m_tmp = matched.copy()
        m_tmp["sc_d"] = pd_s
        m_tmp["sc_s"] = ps_s
        p_agg = m_tmp.groupby("patient_barcode").agg({"sc_d": "mean", "sc_s": "mean", "label_standard": "max"})
        seed_p_dann.append(roc_auc_score(p_agg["label_standard"], p_agg["sc_d"]))
        seed_p_source.append(roc_auc_score(p_agg["label_standard"], p_agg["sc_s"]))
    seed_delta = np.array(seed_p_dann) - np.array(seed_p_source)

    # Strict RECIST AUC
    strict_pts = patient_level.dropna(subset=["label_strict"])
    if strict_pts["label_strict"].nunique() > 1:
        strict_dann = float(roc_auc_score(strict_pts["label_strict"], strict_pts["score_dann_centered"]))
        strict_src = float(roc_auc_score(strict_pts["label_strict"], strict_pts["score_source_centered"]))
    else:
        strict_dann, strict_src = np.nan, np.nan

    # Satır düzeyi AUC
    y_row = matched["label_standard"].values.astype(int)
    auc_r_dann = float(roc_auc_score(y_row, matched["score_dann_centered"]))
    auc_r_source = float(roc_auc_score(y_row, matched["score_source_centered"]))

    # İlaç bazlı ayrıntılı AUC ve ortalama skor dökümü
    per_drug_rows = []
    drug_aucs_d, drug_aucs_s = [], []
    for d_id, grp in matched.groupby("drug_id"):
        n_g = len(grp)
        res_rate = float(grp["label_standard"].mean())
        d_mean_sc = float(grp["score_dann_centered"].mean())
        s_mean_sc = float(grp["score_source_centered"].mean())
        if grp["label_standard"].nunique() > 1 and n_g >= 5:
            a_d = float(roc_auc_score(grp["label_standard"], grp["score_dann_centered"]))
            a_s = float(roc_auc_score(grp["label_standard"], grp["score_source_centered"]))
            drug_aucs_d.append(a_d)
            drug_aucs_s.append(a_s)
        else:
            a_d, a_s = np.nan, np.nan
        per_drug_rows.append({
            "docetaxel_eval_id": int(chosen_doce_id),
            "drug_id": int(d_id),
            "drug_name_clean": grp["clean_drug_name"].iloc[0] if "clean_drug_name" in grp.columns else clean_drug_name(grp["drug_name"].iloc[0]),
            "n_rows": n_g,
            "resistant_rate": res_rate,
            "dann_centered_mean": d_mean_sc,
            "source_centered_mean": s_mean_sc,
            "dann_auc": a_d,
            "source_auc": a_s,
        })

    return {
        "doce_id": int(chosen_doce_id),
        "n_matched_rows": int(len(matched)),
        "n_patients": int(n_pts),
        "n_boot_valid": int(n_boot_valid),
        "unmatched_name_count": int(len(unmatched_name)),
        "no_exp_count": int(len(no_exp)),
        "unmatched_drug_counts": unmatched_name["drug_name"].value_counts().to_dict(),
        "patient_consensus_dann_auc": auc_p_dann,
        "patient_consensus_source_auc": auc_p_source,
        "patient_consensus_delta_auc": auc_p_dann - auc_p_source,
        "patient_ci_low": float(ci_pd[0]),
        "patient_ci_high": float(ci_pd[1]),
        "patient_source_ci_low": float(ci_ps[0]),
        "patient_source_ci_high": float(ci_ps[1]),
        "patient_diff_ci_low": float(ci_diff[0]),
        "patient_diff_ci_high": float(ci_diff[1]),
        "patient_tcga_ctr_dann_auc": auc_p_dann_tcga_ctr,
        "patient_tcga_ctr_dann_ci_low": float(ci_pd_ctr[0]),
        "patient_tcga_ctr_dann_ci_high": float(ci_pd_ctr[1]),
        "patient_tcga_ctr_source_auc": auc_p_source_tcga_ctr,
        "patient_tcga_ctr_source_ci_low": float(ci_ps_ctr[0]),
        "patient_tcga_ctr_source_ci_high": float(ci_ps_ctr[1]),
        "patient_seed_dann_mean": float(np.mean(seed_p_dann)),
        "patient_seed_dann_std": float(np.std(seed_p_dann)),
        "patient_seed_source_mean": float(np.mean(seed_p_source)),
        "patient_seed_source_std": float(np.std(seed_p_source)),
        "delta_auc_5seed_mean": float(np.mean(seed_delta)),
        "delta_auc_5seed_std": float(np.std(seed_delta)),
        "strict_pat_auc": strict_dann,
        "strict_pat_auc_source": strict_src,
        "strict_n_patients": int(len(strict_pts)),
        "row_consensus_dann_auc": auc_r_dann,
        "row_consensus_source_auc": auc_r_source,
        "real_mean_drug_auc": float(np.mean(drug_aucs_d)) if drug_aucs_d else np.nan,
        "real_mean_drug_auc_source": float(np.mean(drug_aucs_s)) if drug_aucs_s else np.nan,
        "matched_df": matched,
        "per_drug_df": pd.DataFrame(per_drug_rows),
    }


def main() -> None:
    device = torch.device("cpu")

    with open(cfg.PROCESSED_DIR / "split_metadata.pkl", "rb") as f:
        meta = pickle.load(f)
    with open(cfg.RESULTS_DIR / "drug_means_train.pkl", "rb") as f:
        drug_means_data = pickle.load(f)

    drug_means_train = drug_means_data["drug_means"]
    global_train_mean = drug_means_data["global_mean"]
    train_drugs_set = set(meta["train_drugs"])
    gene_dim = len(meta["gene_names"])

    verified_drugs = pd.read_csv(cfg.OUT_DRUG_META)
    drug_fp = pd.read_csv(cfg.OUT_DRUG_FP, index_col=0, compression="gzip")
    tcga_labels = pd.read_csv(cfg.OUT_TCGA_LABELS)

    drug_tr_raw = np.load(cfg.PROCESSED_DIR / "drug_ids_tr.npy")
    train_counts = pd.Series(drug_tr_raw).value_counts().to_dict()

    primary_map, all_candidates = build_drug_lookup(
        verified_drugs, set(drug_fp.index.astype(int)), train_drugs_set, train_counts
    )

    print("=" * 70)
    print("1. İLAÇ EŞLEŞTİRME VE ÇİFT-ID KONTROLÜ")
    print("=" * 70)
    multi_id_drugs = {k: v for k, v in all_candidates.items() if len(v) > 1}
    print(f"  > Eğitimde birden fazla ID'si bulunan ilaçlar: {multi_id_drugs}")

    doce_cands = all_candidates.get("docetaxel", [])
    primary_doce_id = doce_cands[0][0] if len(doce_cands) > 0 else None
    alt_doce_id = doce_cands[1][0] if len(doce_cands) > 1 else None
    print(f"  > Birincil Docetaxel ID: {primary_doce_id} | Alternatif ID: {alt_doce_id}")

    tcga_scaled_vals = np.load(cfg.PROCESSED_DIR / "tcga_scaled.npy")
    tcga_df_scaled = pd.DataFrame(tcga_scaled_vals, index=meta["tcga_patient_barcodes"])

    models_dann, models_source = [], []
    for s in cfg.SEEDS:
        m_d = DynamicDANN(gene_dim).to(device)
        m_d.load_state_dict(torch.load(cfg.MODELS_DIR / f"model_dann_seed_{s}.pth", map_location=device), strict=True)
        m_d.eval()
        models_dann.append(m_d)

        m_s = DynamicDANN(gene_dim).to(device)
        m_s.load_state_dict(torch.load(cfg.MODELS_DIR / f"model_source_seed_{s}.pth", map_location=device), strict=True)
        m_s.eval()
        models_source.append(m_s)

    res_primary = evaluate_cohort(
        primary_doce_id, tcga_labels, primary_map, drug_fp, train_drugs_set,
        tcga_df_scaled, models_dann, models_source, drug_means_train, global_train_mean, device
    )
    res_alt = evaluate_cohort(
        alt_doce_id, tcga_labels, primary_map, drug_fp, train_drugs_set,
        tcga_df_scaled, models_dann, models_source, drug_means_train, global_train_mean, device
    )

    print("\n" + "=" * 70)
    print("2. KAPSAM VE KLİNİK DOĞRULAMA SONUÇLARI")
    print("=" * 70)
    print(f"  > Toplam Temiz Tedavi Kaydı : {len(tcga_labels)}")
    print(f"  > İsim Karşılığı Olmayan     : {res_primary['unmatched_name_count']}")
    print(f"  > Ekspresyonu Olmayan        : {res_primary['no_exp_count']}")
    print(f"  > Analiz Satırı / Hasta (N)  : {res_primary['n_matched_rows']} / {res_primary['n_patients']}")

    for tag, res in [("BİRİNCİL", res_primary), ("ALTERNATİF", res_alt)]:
        if res is None:
            continue
        print(f"\n[{tag} DOCETAXEL ID {res['doce_id']}]")
        print(f"  - DANN Konsensüs Hasta AUC       : {res['patient_consensus_dann_auc']:.4f} [{res['patient_ci_low']:.4f} - {res['patient_ci_high']:.4f}]")
        print(f"  - Source-Only Konsensüs Hasta AUC: {res['patient_consensus_source_auc']:.4f} [{res['patient_source_ci_low']:.4f} - {res['patient_source_ci_high']:.4f}]")
        print(f"  - Delta AUC                      : {res['patient_consensus_delta_auc']:+.4f} [{res['patient_diff_ci_low']:.4f} - {res['patient_diff_ci_high']:.4f}]")
        print(f"  - TCGA İlaç-İçi Merkezli AUC (D) : {res['patient_tcga_ctr_dann_auc']:.4f} [{res['patient_tcga_ctr_dann_ci_low']:.4f} - {res['patient_tcga_ctr_dann_ci_high']:.4f}]")
        print(f"  - TCGA İlaç-İçi Merkezli AUC (S) : {res['patient_tcga_ctr_source_auc']:.4f} [{res['patient_tcga_ctr_source_ci_low']:.4f} - {res['patient_tcga_ctr_source_ci_high']:.4f}]")
        print(f"  - İlaç-İçi Ortalama AUC (D / S)  : {res['real_mean_drug_auc']:.4f} / {res['real_mean_drug_auc_source']:.4f}")
        print(f"  - Strict AUC (D / S)             : {res['strict_pat_auc']:.4f} / {res['strict_pat_auc_source']:.4f}")

    print("\n--- İlaç Bazlı Klinik AUC ve Ortalama Skor Dökümü (Birincil) ---")
    print(res_primary["per_drug_df"].to_string(index=False))

    pd.DataFrame(
        list(res_primary["unmatched_drug_counts"].items()), columns=["drug_name", "count"]
    ).to_csv(cfg.RESULTS_DIR / "unmatched_drugs.csv", index=False, encoding="utf-8-sig")

    res_primary["matched_df"].to_csv(cfg.RESULTS_DIR / "matched_tcga_predictions_primary.csv", index=False)
    per_drug_all = [res_primary["per_drug_df"]]
    if res_alt is not None:
        res_alt["matched_df"].to_csv(cfg.RESULTS_DIR / "matched_tcga_predictions_alt_doce.csv", index=False)
        per_drug_all.append(res_alt["per_drug_df"])
    pd.concat(per_drug_all, ignore_index=True).to_csv(
        cfg.RESULTS_DIR / "step4_per_drug_auc.csv", index=False, encoding="utf-8-sig"
    )

    step4_metrics = {k: v for k, v in res_primary.items() if k not in {"matched_df", "per_drug_df", "unmatched_drug_counts"}}
    step4_metrics["doce_primary_id"] = int(primary_doce_id)
    step4_metrics["doce_alt_id"] = int(alt_doce_id) if alt_doce_id is not None else None
    if res_alt is not None:
        step4_metrics.update({
            "doce_alt_dann_auc": res_alt["patient_consensus_dann_auc"],
            "doce_alt_dann_ci_low": res_alt["patient_ci_low"],
            "doce_alt_dann_ci_high": res_alt["patient_ci_high"],
            "doce_alt_source_auc": res_alt["patient_consensus_source_auc"],
            "doce_alt_source_ci_low": res_alt["patient_source_ci_low"],
            "doce_alt_source_ci_high": res_alt["patient_source_ci_high"],
            "doce_alt_delta_auc": res_alt["patient_consensus_delta_auc"],
            "doce_alt_delta_ci_low": res_alt["patient_diff_ci_low"],
            "doce_alt_delta_ci_high": res_alt["patient_diff_ci_high"],
            "doce_alt_tcga_ctr_dann_auc": res_alt["patient_tcga_ctr_dann_auc"],
            "doce_alt_tcga_ctr_source_auc": res_alt["patient_tcga_ctr_source_auc"],
            "doce_alt_n_patients": res_alt["n_patients"],
            "doce_alt_n_cases": res_alt["n_matched_rows"],
            "strict_auc_dann_alt": res_alt["strict_pat_auc"],
            "strict_auc_source_alt": res_alt["strict_pat_auc_source"],
        })

    with open(cfg.RESULTS_DIR / "step4_clinical_metrics.pkl", "wb") as f:
        pickle.dump(step4_metrics, f)

    print("\n[TAMAMLANDI] Adım 4 (v2) başarıyla tamamlandı.")


if __name__ == "__main__":
    main()
