# -*- coding: utf-8 -*-
"""
ADIM 5 (v2): 5-SEED BİYOLOJİK DOĞRULAMA, POZİTİF/NEGATİF YOLAK KONTROLÜ VE SALİENCY ANALİZİ
- İşaretli/mutlak input gradyanı + Input*Gradient (duyarlılık kontrolü)
- Yolak-bazlı SLFN11 kontrolü:
  * Pozitif yolak (DNA replication / TOP1): Cisplatin, Topotecan, Irinotecan
  * Negatif yolak (Mitosis / EGFR signaling): Paclitaxel, Docetaxel, Erlotinib
- Cisplatin hariç 50 rastgele eğitim ilacı ile sentetik bazal ve rank-shift
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
from models import DynamicDANN
from utils import build_drug_lookup


def get_gradients_for_model(model_path: Path, drug_vec: np.ndarray, test_scaled: np.ndarray, gene_dim: int, device):
    m = DynamicDANN(gene_dim).to(device)
    m.load_state_dict(torch.load(model_path, map_location=device), strict=True)
    m.eval()

    gene_t = torch.FloatTensor(test_scaled).to(device)
    gene_t.requires_grad_(True)
    d_t = torch.FloatTensor(drug_vec).unsqueeze(0).repeat(len(test_scaled), 1).to(device)

    out = m.predict_task(gene_t, d_t)
    out.sum().backward()

    grad = gene_t.grad.detach()
    signed_mean = grad.mean(dim=0).cpu().numpy()
    abs_mean = grad.abs().mean(dim=0).cpu().numpy()
    ixg_signed = (grad * gene_t.detach()).mean(dim=0).cpu().numpy()
    ixg_abs = (grad * gene_t.detach()).abs().mean(dim=0).cpu().numpy()
    return signed_mean, abs_mean, ixg_signed, ixg_abs


def main() -> None:
    device = torch.device("cpu")

    with open(cfg.PROCESSED_DIR / "split_metadata.pkl", "rb") as f:
        meta = pickle.load(f)

    gene_names = np.array(meta["gene_names"])
    gene_dim = len(gene_names)
    train_cells = meta["train_cell_lines"]
    train_drugs = set(meta["train_drugs"])

    cell_mat = np.load(cfg.PROCESSED_DIR / "cell_matrix.npy")
    cidx_te = np.load(cfg.PROCESSED_DIR / "cell_idx_te.npy")
    unique_test_idx = np.unique(cidx_te)
    test_scaled = cell_mat[unique_test_idx]

    drug_fp = pd.read_csv(cfg.OUT_DRUG_FP, index_col=0, compression="gzip")
    verified_drugs = pd.read_csv(cfg.OUT_DRUG_META)

    drug_tr_raw = np.load(cfg.PROCESSED_DIR / "drug_ids_tr.npy")
    train_counts = pd.Series(drug_tr_raw).value_counts().to_dict()
    primary_map, _ = build_drug_lookup(
        verified_drugs, set(drug_fp.index.astype(int)), train_drugs, train_counts
    )

    gdsc_log2_raw = pd.read_csv(cfg.OUT_GDSC_LOG2, index_col=0, compression="gzip").T
    gdsc_log2_aligned = gdsc_log2_raw[gene_names]
    train_expr_mat = gdsc_log2_aligned.loc[[c for c in train_cells if c in gdsc_log2_aligned.index]].values
    train_mean = np.nanmean(train_expr_mat, axis=0)
    train_sd = np.nanstd(train_expr_mat, axis=0)
    sd_25 = float(np.percentile(train_sd, 25))

    # Adım 2 zaten mean > 0.5 & SD > %25 filtrelediği için burada ana filtre mean > 1.0 & SD > sd_25 (ek sıkı filtre)
    main_filter_mask = (train_mean > 1.0) & (train_sd > sd_25)
    filtered_indices = np.where(main_filter_mask)[0]
    filtered_genes = gene_names[filtered_indices]
    slfn_idx = int(np.where(gene_names == "SLFN11")[0][0]) if "SLFN11" in gene_names else -1

    print("=" * 70)
    print("1. İFADE FİLTRESİ VE İLAÇ ID SEÇİMİ")
    print("=" * 70)
    print(f"  > Toplam Model Geni (Adım 2 sonrası): {gene_dim}")
    print(f"  > Sıkı Saliency Filtresi (mean>1.0) : {int(main_filter_mask.sum())}")

    cis_id = primary_map.get("cisplatin")
    cis_fp_vec = drug_fp.loc[cis_id].values.astype(np.float32)

    # Cisplatin gradyanları (5 seed DANN ve Source-Only)
    dann_seed_signed, dann_seed_abs, dann_seed_ixg = [], [], []
    src_seed_signed, src_seed_abs, src_seed_ixg = [], [], []
    for s in cfg.SEEDS:
        sg_d, ab_d, ixg_d, _ = get_gradients_for_model(
            cfg.MODELS_DIR / f"model_dann_seed_{s}.pth", cis_fp_vec, test_scaled, gene_dim, device
        )
        sg_s, ab_s, ixg_s, _ = get_gradients_for_model(
            cfg.MODELS_DIR / f"model_source_seed_{s}.pth", cis_fp_vec, test_scaled, gene_dim, device
        )
        dann_seed_signed.append(sg_d)
        dann_seed_abs.append(ab_d)
        dann_seed_ixg.append(ixg_d)
        src_seed_signed.append(sg_s)
        src_seed_abs.append(ab_s)
        src_seed_ixg.append(ixg_s)

    dann_signed_mean = np.mean(dann_seed_signed, axis=0)
    dann_abs_mean = np.mean(dann_seed_abs, axis=0)
    dann_ixg_mean = np.mean(dann_seed_ixg, axis=0)
    src_signed_mean = np.mean(src_seed_signed, axis=0)
    src_abs_mean = np.mean(src_seed_abs, axis=0)
    src_ixg_mean = np.mean(src_seed_ixg, axis=0)

    # Eşik duyarlılık tablosu
    sens_records = []
    for th in [0.5, 1.0, 2.0]:
        mask = (train_mean > th) & (train_sd > sd_25)
        f_idx = np.where(mask)[0]
        slfn_r = -1
        if slfn_idx != -1 and mask[slfn_idx]:
            sub_ranks = pd.Series(dann_abs_mean[f_idx]).rank(ascending=False).values
            pos_m = np.where(gene_names[mask] == "SLFN11")[0]
            if len(pos_m) > 0:
                slfn_r = int(sub_ranks[pos_m[0]])
        t100_sets = [set(np.argsort(-a[f_idx])[:100]) for a in dann_seed_abs]
        t100_ov = float(np.mean([len(t100_sets[i] & t100_sets[j]) / 100.0 for i in range(5) for j in range(i + 1, 5)]))
        sens_records.append({"threshold": th, "remaining_genes": int(mask.sum()), "slfn11_filtered_rank": slfn_r, "top100_overlap": t100_ov})
    df_sensitivity = pd.DataFrame(sens_records)
    df_sensitivity.to_csv(cfg.RESULTS_DIR / "sensitivity_table.csv", index=False, encoding="utf-8-sig")

    # Bazal: Cisplatin hariç 50 rastgele eğitim ilacı
    basal_pool = sorted([d for d in (train_drugs & set(drug_fp.index.astype(int))) if d != cis_id])
    rng_b = np.random.RandomState(0)
    sampled_basal = rng_b.choice(basal_pool, size=min(50, len(basal_pool)), replace=False)

    basal_signed_all, basal_abs_all = [], []
    for bd in sampled_basal:
        b_vec = drug_fp.loc[bd].values.astype(np.float32)
        bs_list, ba_list = [], []
        for s in cfg.SEEDS:
            sg_b, ab_b, _, _ = get_gradients_for_model(
                cfg.MODELS_DIR / f"model_dann_seed_{s}.pth", b_vec, test_scaled, gene_dim, device
            )
            bs_list.append(sg_b)
            ba_list.append(ab_b)
        basal_signed_all.append(np.mean(bs_list, axis=0))
        basal_abs_all.append(np.mean(ba_list, axis=0))

    dann_signed_basal = np.mean(basal_signed_all, axis=0)
    dann_abs_basal = np.mean(basal_abs_all, axis=0)

    # Kararlılık ve Rank Shift
    def rank_stability(seed_abs_list):
        ranks = [pd.Series(a[filtered_indices]).rank(ascending=False).values for a in seed_abs_list]
        corrs = [spearmanr(ranks[i], ranks[j])[0] for i in range(5) for j in range(i + 1, 5)]
        t100 = [set(np.argsort(-a[filtered_indices])[:100]) for a in seed_abs_list]
        ov = [len(t100[i] & t100[j]) / 100.0 for i in range(5) for j in range(i + 1, 5)]
        return float(np.mean(corrs)), float(np.mean(ov))

    dann_stab, dann_t100 = rank_stability(dann_seed_abs)
    src_stab, src_t100 = rank_stability(src_seed_abs)

    dann_filt_rank = pd.Series(dann_abs_mean[filtered_indices]).rank(ascending=False).values
    src_filt_rank = pd.Series(src_abs_mean[filtered_indices]).rank(ascending=False).values
    basal_filt_rank = pd.Series(dann_abs_basal[filtered_indices]).rank(ascending=False).values
    rank_shifts = basal_filt_rank - dann_filt_rank

    dann_src_corr, _ = spearmanr(dann_filt_rank, src_filt_rank)
    dann_src_t100 = len(set(np.argsort(-dann_abs_mean[filtered_indices])[:100]) & set(np.argsort(-src_abs_mean[filtered_indices])[:100])) / 100.0

    # SLFN11 özet
    sub_pos = int(np.where(filtered_indices == slfn_idx)[0][0])
    slfn_r_dann = int(dann_filt_rank[sub_pos])
    slfn_r_src = int(src_filt_rank[sub_pos])
    slfn_r_basal = int(basal_filt_rank[sub_pos])
    slfn_shift = int(rank_shifts[sub_pos])
    slfn_grad_dann = float(dann_signed_mean[slfn_idx])
    slfn_grad_src = float(src_signed_mean[slfn_idx])

    print(f"  > DANN Kararlılık Spearman={dann_stab:.4f} | Top-100=%{dann_t100*100:.1f}")
    print(f"  > Source-Only Spearman={src_stab:.4f} | Top-100=%{src_t100*100:.1f}")
    print(f"  > SLFN11 Rank (DANN / Source / Bazal): {slfn_r_dann} / {slfn_r_src} / {slfn_r_basal} (Shift: {slfn_shift:+d})")

    # Yolak-bazlı Pozitif & Negatif Kontrol Analizi (GDSC2 korelasyonu vs Model gradyanı)
    print("\n" + "=" * 70)
    print("2. POZİTİF VE NEGATİF YOLAK KONTROLLERİ (SLFN11)")
    print("=" * 70)
    ic50_raw = pd.read_excel(cfg.GDSC_IC50_RAW)
    control_specs = [
        ("cisplatin", "Pozitif_DNA_Hasar"),
        ("topotecan", "Pozitif_TOP1"),
        ("irinotecan", "Pozitif_TOP1"),
        ("paclitaxel", "Negatif_Mitosis"),
        ("docetaxel", "Negatif_Mitosis"),
        ("erlotinib", "Negatif_EGFR"),
    ]
    pathway_ctrl_rows = []
    for d_name, role in control_specs:
        d_id = primary_map.get(d_name)
        if d_id is None:
            continue
        sub_ic = ic50_raw[ic50_raw["DRUG_ID"] == d_id].dropna(subset=["CELL_LINE_NAME", "LN_IC50"])
        common_c = sorted(list(set(sub_ic["CELL_LINE_NAME"]) & set(gdsc_log2_aligned.index)))
        s_vals = gdsc_log2_aligned.loc[common_c, "SLFN11"]
        i_vals = sub_ic.groupby("CELL_LINE_NAME")["LN_IC50"].mean().loc[common_c]
        rho, pval = spearmanr(s_vals, i_vals)

        d_vec = drug_fp.loc[d_id].values.astype(np.float32)
        d_sg_list, s_sg_list = [], []
        d_abs_list = []
        for s in cfg.SEEDS:
            sg_d, ab_d, _, _ = get_gradients_for_model(cfg.MODELS_DIR / f"model_dann_seed_{s}.pth", d_vec, test_scaled, gene_dim, device)
            sg_s, _, _, _ = get_gradients_for_model(cfg.MODELS_DIR / f"model_source_seed_{s}.pth", d_vec, test_scaled, gene_dim, device)
            d_sg_list.append(sg_d)
            d_abs_list.append(ab_d)
            s_sg_list.append(sg_s)

        d_mean_sg = np.mean(d_sg_list, axis=0)
        d_mean_abs = np.mean(d_abs_list, axis=0)
        s_mean_sg = np.mean(s_sg_list, axis=0)

        d_rank_arr = pd.Series(d_mean_abs[filtered_indices]).rank(ascending=False).values
        d_slfn_rank = int(d_rank_arr[sub_pos])
        d_slfn_grad = float(d_mean_sg[slfn_idx])
        s_slfn_grad = float(s_mean_sg[slfn_idx])

        pathway_ctrl_rows.append({
            "drug_name": d_name,
            "drug_id": int(d_id),
            "control_role": role,
            "n_gdsc_cells": len(common_c),
            "gdsc_slfn11_spearman_rho": float(rho),
            "gdsc_slfn11_pval": float(pval),
            "dann_slfn11_signed_grad": d_slfn_grad,
            "dann_slfn11_filtered_rank": d_slfn_rank,
            "source_slfn11_signed_grad": s_slfn_grad,
            "dann_sign_consistent": bool((d_slfn_grad < 0) == (rho < 0)),
        })
        print(
            f"  > {d_name:10s} [{role:18s}] | GDSC rho={rho:+.4f} (p={pval:.2e}, N={len(common_c)}) "
            f"| DANN grad={d_slfn_grad:+.6f} (rank={d_slfn_rank}) | Source grad={s_slfn_grad:+.6f}"
        )

    df_ctrl = pd.DataFrame(pathway_ctrl_rows)
    df_ctrl.to_csv(cfg.RESULTS_DIR / "step5_slfn11_pathway_controls.csv", index=False, encoding="utf-8-sig")

    # Saliency tam tablo
    dann_filt_full = np.full(gene_dim, np.nan)
    src_filt_full = np.full(gene_dim, np.nan)
    shift_full = np.full(gene_dim, np.nan)
    dann_filt_full[filtered_indices] = dann_filt_rank
    src_filt_full[filtered_indices] = src_filt_rank
    shift_full[filtered_indices] = rank_shifts

    df_sal = pd.DataFrame({
        "gene": gene_names,
        "filtered": main_filter_mask,
        "train_mean_expr": train_mean,
        "train_sd": train_sd,
        "dann_signed_grad_cis": dann_signed_mean,
        "dann_abs_grad_cis": dann_abs_mean,
        "dann_ixg_signed_cis": dann_ixg_mean,
        "source_signed_grad_cis": src_signed_mean,
        "source_abs_grad_cis": src_abs_mean,
        "source_ixg_signed_cis": src_ixg_mean,
        "dann_filtered_rank_cis": dann_filt_full,
        "source_filtered_rank_cis": src_filt_full,
        "dann_signed_grad_basal": dann_signed_basal,
        "dann_abs_grad_basal": dann_abs_basal,
        "rank_shift_cis": shift_full,
    })
    df_sal.to_csv(cfg.RESULTS_DIR / "feature_saliency_and_rank_shift.csv", index=False)

    # Top-20 kesişimi
    d_top20 = df_sal[df_sal["filtered"]].sort_values("dann_filtered_rank_cis").head(20)
    s_top20 = df_sal[df_sal["filtered"]].sort_values("source_filtered_rank_cis").head(20)
    common_g = sorted(list(set(d_top20["gene"]) & set(s_top20["gene"])))
    comm_rows = []
    for g in common_g:
        dr = d_top20[d_top20["gene"] == g].iloc[0]
        sr = s_top20[s_top20["gene"] == g].iloc[0]
        comm_rows.append({
            "gene": g,
            "dann_grad": float(dr["dann_signed_grad_cis"]),
            "source_grad": float(sr["source_signed_grad_cis"]),
            "signs_match": bool(np.sign(dr["dann_signed_grad_cis"]) == np.sign(sr["source_signed_grad_cis"])),
        })
    pd.DataFrame(comm_rows).to_csv(cfg.RESULTS_DIR / "common_top20_genes.csv", index=False, encoding="utf-8-sig")

    step5_metrics = {
        "mean_rank_stability": dann_stab,
        "top100_overlap": dann_t100,
        "src_rank_stability": src_stab,
        "src_top100_overlap": src_t100,
        "dann_src_rank_corr": float(dann_src_corr),
        "dann_src_top100_overlap": float(dann_src_t100),
        "slfn11_rank": slfn_r_dann,
        "slfn11_rank_src": slfn_r_src,
        "slfn11_rank_basal": slfn_r_basal,
        "slfn11_shift": slfn_shift,
        "slfn11_grad": slfn_grad_dann,
        "slfn11_grad_src": slfn_grad_src,
        "n_genes_filtered": int(main_filter_mask.sum()),
        "pathway_controls": df_ctrl,
        "sensitivity_table": df_sensitivity,
    }
    with open(cfg.RESULTS_DIR / "step5_biology_metrics.pkl", "wb") as f:
        pickle.dump(step5_metrics, f)

    print("\n[TAMAMLANDI] Adım 5 (v2) başarıyla tamamlandı.")


if __name__ == "__main__":
    main()
