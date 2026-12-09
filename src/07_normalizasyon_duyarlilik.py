# -*- coding: utf-8 -*-
"""
ADIM 7 (v2): NORMALİZASYON DUYARLILIK ANALİZİ VE TAHMİN KAYMASI TANILAMASI
- Koşullar: A) Reference_GDSC_Scaler, B) Internal_ZScore, C) Mean_Shift_Only
- Eşleştirilmiş 1000 iterasyonlu bootstrap ile koşullar arası fark testleri
- v1'deki std-of-stds hatası düzeltildi (hasta içi dağılım std ortalaması ve seed'ler arası std ayrı raporlanır)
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
from utils import build_drug_lookup, match_drug_dynamic


def main() -> None:
    device = torch.device("cpu")

    with open(cfg.PROCESSED_DIR / "split_metadata.pkl", "rb") as f:
        meta = pickle.load(f)
    with open(cfg.RESULTS_DIR / "drug_means_train.pkl", "rb") as f:
        drug_means_data = pickle.load(f)
    with open(cfg.RESULTS_DIR / "step4_clinical_metrics.pkl", "rb") as f:
        step4_ref = pickle.load(f)

    drug_means_train = drug_means_data["drug_means"]
    global_train_mean = drug_means_data["global_mean"]
    train_drugs_set = set(meta["train_drugs"])
    gene_dim = len(meta["gene_names"])
    tcga_barcodes = np.array(meta["tcga_patient_barcodes"])

    verified_drugs = pd.read_csv(cfg.OUT_DRUG_META)
    drug_fp = pd.read_csv(cfg.OUT_DRUG_FP, index_col=0, compression="gzip")
    tcga_labels = pd.read_csv(cfg.OUT_TCGA_LABELS)

    tcga_scaled_ref = np.load(cfg.PROCESSED_DIR / "tcga_scaled.npy")
    tcga_internal = np.load(cfg.PROCESSED_DIR / "tcga_internal_scaled.npy")
    tcga_mean_shifted = np.load(cfg.PROCESSED_DIR / "tcga_mean_shifted.npy")

    cell_mat = np.load(cfg.PROCESSED_DIR / "cell_matrix.npy")
    cidx_te = np.load(cfg.PROCESSED_DIR / "cell_idx_te.npy")
    test_scaled = cell_mat[np.unique(cidx_te)]

    drug_tr_raw = np.load(cfg.PROCESSED_DIR / "drug_ids_tr.npy")
    train_counts = pd.Series(drug_tr_raw).value_counts().to_dict()
    primary_map, all_candidates = build_drug_lookup(
        verified_drugs, set(drug_fp.index.astype(int)), train_drugs_set, train_counts
    )

    doce_cands = all_candidates.get("docetaxel", [])
    primary_doce_id = doce_cands[0][0] if len(doce_cands) > 0 else None
    alt_doce_id = doce_cands[1][0] if len(doce_cands) > 1 else None

    models_dann, models_source = [], []
    for s in cfg.SEEDS:
        md = DynamicDANN(gene_dim).to(device)
        md.load_state_dict(torch.load(cfg.MODELS_DIR / f"model_dann_seed_{s}.pth", map_location=device), strict=True)
        md.eval()
        models_dann.append(md)

        ms = DynamicDANN(gene_dim).to(device)
        ms.load_state_dict(torch.load(cfg.MODELS_DIR / f"model_source_seed_{s}.pth", map_location=device), strict=True)
        ms.eval()
        models_source.append(ms)

    conditions = {
        "Reference_GDSC_Scaler": tcga_scaled_ref,
        "Internal_ZScore": tcga_internal,
        "Mean_Shift_Only": tcga_mean_shifted,
    }

    evaluation_results = []
    condition_diff_records = []

    for label, doce_id_val in [("Primary", primary_doce_id), ("Alternative", alt_doce_id)]:
        if doce_id_val is None:
            continue

        df_eval = tcga_labels.copy()
        df_eval["drug_id"] = df_eval["drug_name"].apply(
            lambda x: match_drug_dynamic(x, primary_map, override_map={"docetaxel": int(doce_id_val)})
        )
        matched = df_eval.dropna(subset=["drug_id"]).copy()
        matched["drug_id"] = matched["drug_id"].astype(int)
        matched = matched[matched["drug_id"].isin(drug_fp.index) & matched["drug_id"].isin(train_drugs_set)]
        matched = matched[matched["patient_barcode"].isin(tcga_barcodes)].sort_values("patient_barcode").reset_index(drop=True)

        cond_patient_levels = {}
        cond_seed_aucs = {}

        for cond_name, mat in conditions.items():
            tcga_df_scaled = pd.DataFrame(mat, index=tcga_barcodes)
            g_arr = np.array([tcga_df_scaled.loc[bc].values for bc in matched["patient_barcode"]], dtype=np.float32)
            d_arr = np.array([drug_fp.loc[did].values for did in matched["drug_id"]], dtype=np.float32)
            g_t = torch.FloatTensor(g_arr).to(device)
            d_t = torch.FloatTensor(d_arr).to(device)

            d_preds, s_preds = [], []
            with torch.no_grad():
                for md, ms in zip(models_dann, models_source):
                    d_preds.append(md.predict_task(g_t, d_t).squeeze(-1).cpu().numpy())
                    s_preds.append(ms.predict_task(g_t, d_t).squeeze(-1).cpu().numpy())

            dm_vec = np.array([drug_means_train.get(d, global_train_mean) for d in matched["drug_id"]])
            d_ctr = [p - dm_vec for p in d_preds]
            s_ctr = [p - dm_vec for p in s_preds]

            m_cond = matched.copy()
            m_cond["score_dann"] = np.mean(d_ctr, axis=0)
            m_cond["score_source"] = np.mean(s_ctr, axis=0)

            p_level = (
                m_cond.groupby("patient_barcode")
                .agg({"score_dann": "mean", "score_source": "mean", "label_standard": "max", "label_strict": "max"})
                .reset_index()
                .sort_values("patient_barcode")
                .reset_index(drop=True)
            )
            cond_patient_levels[cond_name] = p_level

            sd_aucs, ss_aucs = [], []
            for pd_s, ps_s in zip(d_ctr, s_ctr):
                mt = matched.copy()
                mt["sc_d"] = pd_s
                mt["sc_s"] = ps_s
                pa = mt.groupby("patient_barcode").agg({"sc_d": "mean", "sc_s": "mean", "label_standard": "max"})
                sd_aucs.append(roc_auc_score(pa["label_standard"], pa["sc_d"]))
                ss_aucs.append(roc_auc_score(pa["label_standard"], pa["sc_s"]))
            cond_seed_aucs[cond_name] = {
                "dann": sd_aucs,
                "source": ss_aucs,
                "delta": np.array(sd_aucs) - np.array(ss_aucs),
            }

        ref_pts = cond_patient_levels["Reference_GDSC_Scaler"]["patient_barcode"].values
        n_pts = len(ref_pts)
        rng_boot = np.random.RandomState(cfg.RANDOM_SEED)
        boot_indices = [rng_boot.choice(n_pts, size=n_pts, replace=True) for _ in range(cfg.BOOTSTRAP_N)]

        boot_metrics = {c: {"dann": [], "source": [], "delta": []} for c in conditions}
        n_boot_valid = 0
        for b_idx in boot_indices:
            valid = True
            ev = {}
            for cname, pdf in cond_patient_levels.items():
                bdf = pdf.iloc[b_idx]
                if bdf["label_standard"].nunique() <= 1:
                    valid = False
                    break
                ad = roc_auc_score(bdf["label_standard"], bdf["score_dann"])
                as_ = roc_auc_score(bdf["label_standard"], bdf["score_source"])
                ev[cname] = {"dann": ad, "source": as_, "delta": ad - as_}
            if valid:
                n_boot_valid += 1
                for cname in conditions:
                    boot_metrics[cname]["dann"].append(ev[cname]["dann"])
                    boot_metrics[cname]["source"].append(ev[cname]["source"])
                    boot_metrics[cname]["delta"].append(ev[cname]["delta"])

        for cname, pdf in cond_patient_levels.items():
            yp = pdf["label_standard"].values.astype(int)
            ad = float(roc_auc_score(yp, pdf["score_dann"]))
            as_ = float(roc_auc_score(yp, pdf["score_source"]))
            adiff = ad - as_
            cid = np.percentile(boot_metrics[cname]["dann"], [2.5, 97.5])
            cis = np.percentile(boot_metrics[cname]["source"], [2.5, 97.5])
            cidf = np.percentile(boot_metrics[cname]["delta"], [2.5, 97.5])

            s_pts = pdf.dropna(subset=["label_strict"])
            sd_str = float(roc_auc_score(s_pts["label_strict"], s_pts["score_dann"])) if s_pts["label_strict"].nunique() > 1 else np.nan
            ss_str = float(roc_auc_score(s_pts["label_strict"], s_pts["score_source"])) if s_pts["label_strict"].nunique() > 1 else np.nan

            for mname, auc_v, ci_v, seed_key, st_v in [
                ("DANN", ad, cid, "dann", sd_str),
                ("Source-Only", as_, cis, "source", ss_str),
                ("Delta (DANN - Source)", adiff, cidf, "delta", np.nan),
            ]:
                evaluation_results.append({
                    "condition": cname,
                    "docetaxel_id": int(doce_id_val),
                    "model": mname,
                    "auc": auc_v,
                    "ci_low": float(ci_v[0]),
                    "ci_high": float(ci_v[1]),
                    "tek_seed_mean": float(np.mean(cond_seed_aucs[cname][seed_key])),
                    "tek_seed_std": float(np.std(cond_seed_aucs[cname][seed_key])),
                    "strict_auc": st_v,
                    "n_patients": int(n_pts),
                    "n_cases": int(len(matched)),
                    "n_boot_valid": int(n_boot_valid),
                })

        ref_b = boot_metrics["Reference_GDSC_Scaler"]
        for comp in ["Internal_ZScore", "Mean_Shift_Only"]:
            comp_b = boot_metrics[comp]
            for mtype, key in [("DANN", "dann"), ("Source-Only", "source"), ("Delta", "delta")]:
                diffs = np.array(comp_b[key]) - np.array(ref_b[key])
                ci_v = np.percentile(diffs, [2.5, 97.5])
                condition_diff_records.append({
                    "docetaxel_id": int(doce_id_val),
                    "olcut": mtype,
                    "karsilastirma": f"{comp} minus Reference_GDSC_Scaler",
                    "fark": float(np.mean(diffs)),
                    "ci_low": float(ci_v[0]),
                    "ci_high": float(ci_v[1]),
                    "ci_sifiri_kapsiyor": "kapsıyor" if ci_v[0] <= 0 <= ci_v[1] else "kapsamıyor",
                })

    # Tahmin dağılım kayması (Cisplatin, düzeltilmiş std hesaplaması)
    cis_id = primary_map.get("cisplatin")
    cis_vec = drug_fp.loc[cis_id].values.astype(np.float32)
    shift_rows = []
    for cname, mat in conditions.items():
        tg_t = torch.FloatTensor(mat).to(device)
        td_t = torch.FloatTensor(cis_vec).unsqueeze(0).repeat(len(mat), 1).to(device)
        gs_t = torch.FloatTensor(test_scaled).to(device)
        gd_t = torch.FloatTensor(cis_vec).unsqueeze(0).repeat(len(test_scaled), 1).to(device)

        for mname, mlist in [("DANN", models_dann), ("Source-Only", models_source)]:
            t_means, t_stds, g_means, g_stds = [], [], [], []
            with torch.no_grad():
                for mobj in mlist:
                    tp = mobj.predict_task(tg_t, td_t).squeeze(-1).cpu().numpy()
                    gp = mobj.predict_task(gs_t, gd_t).squeeze(-1).cpu().numpy()
                    t_means.append(np.mean(tp))
                    t_stds.append(np.std(tp))
                    g_means.append(np.mean(gp))
                    g_stds.append(np.std(gp))
            shift_rows.append({
                "condition": cname,
                "model": mname,
                "tcga_mean_pred": float(np.mean(t_means)),
                "tcga_within_sample_std": float(np.mean(t_stds)),
                "tcga_between_seed_std": float(np.std(t_means)),
                "gdsc_test_mean_pred": float(np.mean(g_means)),
                "gdsc_within_sample_std": float(np.mean(g_stds)),
            })

    df_eval_res = pd.DataFrame(evaluation_results)
    df_diff_res = pd.DataFrame(condition_diff_records)
    df_shift_res = pd.DataFrame(shift_rows)

    df_eval_res.to_csv(cfg.RESULTS_DIR / "step7_normalization_sensitivity.csv", index=False, encoding="utf-8-sig")
    df_diff_res.to_csv(cfg.RESULTS_DIR / "step7_condition_differences.csv", index=False, encoding="utf-8-sig")
    df_shift_res.to_csv(cfg.RESULTS_DIR / "step7_prediction_shift.csv", index=False, encoding="utf-8-sig")

    with open(cfg.RESULTS_DIR / "step7_metrics.pkl", "wb") as f:
        pickle.dump({
            "evaluation_table": df_eval_res,
            "condition_differences": df_diff_res,
            "prediction_shift_table": df_shift_res,
            "primary_doce_id": int(primary_doce_id),
            "alt_doce_id": int(alt_doce_id) if alt_doce_id is not None else None,
        }, f)

    print("=== NORMALİZASYON DUYARLILIK ÖZETİ ===")
    print(df_eval_res.to_string(index=False))
    print("\n=== TAHMİN DAĞILIM KAYMASI (DÜZELTİLMİŞ) ===")
    print(df_shift_res.to_string(index=False))
    print("\n[TAMAMLANDI] Adım 7 (v2) başarıyla tamamlandı.")


if __name__ == "__main__":
    main()
