# -*- coding: utf-8 -*-
"""
ADIM 6 (v2): TEZ GRAFİKLERİ (FIG1-FIG6) VE KAPSAMLI ÖZET TABLOLARI
- Yayın kalitesinde (300 DPI) Türkçe grafikler
- Tüm metrikler yalnızca sonuç dosyalarından okunur (strict key access)
"""

import pickle
import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import auc, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
from models import DynamicDANN


def main() -> None:
    device = torch.device("cpu")
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#333333", "axes.linewidth": 0.8})

    with open(cfg.RESULTS_DIR / "step3_in_vitro_metrics.pkl", "rb") as f:
        step3 = pickle.load(f)
    with open(cfg.RESULTS_DIR / "step4_clinical_metrics.pkl", "rb") as f:
        step4 = pickle.load(f)
    with open(cfg.RESULTS_DIR / "step5_biology_metrics.pkl", "rb") as f:
        step5 = pickle.load(f)
    with open(cfg.RESULTS_DIR / "step7_metrics.pkl", "rb") as f:
        step7 = pickle.load(f)
    with open(cfg.PROCESSED_DIR / "split_metadata.pkl", "rb") as f:
        meta = pickle.load(f)

    df_sal = pd.read_csv(cfg.RESULTS_DIR / "feature_saliency_and_rank_shift.csv")
    df_pred = pd.read_csv(cfg.RESULTS_DIR / "matched_tcga_predictions_primary.csv")
    alt_path = cfg.RESULTS_DIR / "matched_tcga_predictions_alt_doce.csv"
    df_alt = pd.read_csv(alt_path) if alt_path.exists() else None
    df_pathway = pd.read_csv(cfg.RESULTS_DIR / "step3_pathway_performance.csv")
    df_ctrl = pd.read_csv(cfg.RESULTS_DIR / "step5_slfn11_pathway_controls.csv")
    df_hist = pd.read_csv(cfg.RESULTS_DIR / "step3_training_history.csv")
    alpha_csv = cfg.RESULTS_DIR / "step3a_alpha_tuning_val.csv"
    df_alpha = pd.read_csv(alpha_csv) if alpha_csv.exists() else None

    # ---------------------------------------------------------
    # ŞEKİL 1: In Vitro Performans + Yolak Bazlı Kırılım
    # ---------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1, 1.35]})
    labels = ["Global Pearson r", "İlaç-İçi (Drug-Wise) r"]
    x = np.arange(len(labels))
    w = 0.34

    d_vals = [step3["dann_global_r_mean"], step3["dann_drug_r_mean"]]
    d_stds = [step3["dann_global_r_std"], step3["dann_drug_r_std"]]
    s_vals = [step3["source_global_r_mean"], step3["source_drug_r_mean"]]
    s_stds = [step3["source_global_r_std"], step3["source_drug_r_std"]]

    axes[0].bar(x - w / 2, d_vals, w, yerr=d_stds, label="DANN (5 seed ± std)", color="darkcyan", capsize=5)
    axes[0].bar(x + w / 2, s_vals, w, yerr=s_stds, label="Source-Only (5 seed ± std)", color="darkmagenta", alpha=0.85, capsize=5)
    axes[0].axhline(step3["baseline_global_r"], color="firebrick", linestyle="--", label=f"İlaç-Ortalaması Baseline ({step3['baseline_global_r']:.3f})")
    axes[0].set_ylabel("Pearson r")
    axes[0].set_title("A) In Vitro Test Performansı (Hücre Hattı Kör)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylim(0, 1.0)
    axes[0].legend(loc="lower right", fontsize=8.5)

    df_pw = df_pathway[df_pathway["n_drugs"] >= 3].sort_values("source_r_mean", ascending=True)
    y_pw = np.arange(len(df_pw))
    h = 0.38
    axes[1].barh(y_pw - h / 2, df_pw["dann_r_mean"], h, label="DANN", color="darkcyan")
    axes[1].barh(y_pw + h / 2, df_pw["source_r_mean"], h, label="Source-Only", color="darkmagenta", alpha=0.85)
    axes[1].set_yticks(y_pw)
    axes[1].set_yticklabels([f"{r['target_pathway']} (n={int(r['n_drugs'])})" for _, r in df_pw.iterrows()], fontsize=8.5)
    axes[1].set_xlabel("Ortalama İlaç-İçi Pearson r")
    axes[1].set_title("B) Hedef Yolaklara (TARGET_PATHWAY) Göre Test Performansı")
    axes[1].legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(cfg.FIGURES_DIR / "fig1_in_vitro_performance.png", dpi=300)
    plt.close()

    # ---------------------------------------------------------
    # ŞEKİL 2: Latent Uzay PCA (Ham, Source-Only, DANN)
    # ---------------------------------------------------------
    cell_mat = np.load(cfg.PROCESSED_DIR / "cell_matrix.npy")
    cidx_te = np.load(cfg.PROCESSED_DIR / "cell_idx_te.npy")
    test_scaled = cell_mat[np.unique(cidx_te)]
    tcga_mat = np.load(cfg.PROCESSED_DIR / "tcga_scaled.npy")

    rng_pca = np.random.RandomState(0)
    n_pca = min(len(test_scaled), len(tcga_mat))
    test_sub = test_scaled[rng_pca.choice(len(test_scaled), size=n_pca, replace=False)]
    tcga_sub = tcga_mat[rng_pca.choice(len(tcga_mat), size=n_pca, replace=False)]

    gene_dim = cell_mat.shape[1]
    m_d42 = DynamicDANN(gene_dim).to(device)
    m_d42.load_state_dict(torch.load(cfg.MODELS_DIR / "model_dann_seed_42.pth", map_location=device), strict=True)
    m_d42.eval()
    m_s42 = DynamicDANN(gene_dim).to(device)
    m_s42.load_state_dict(torch.load(cfg.MODELS_DIR / "model_source_seed_42.pth", map_location=device), strict=True)
    m_s42.eval()

    with torch.no_grad():
        f_te_d = m_d42.feature_extractor(torch.FloatTensor(test_sub)).cpu().numpy()
        f_tg_d = m_d42.feature_extractor(torch.FloatTensor(tcga_sub)).cpu().numpy()
        f_te_s = m_s42.feature_extractor(torch.FloatTensor(test_sub)).cpu().numpy()
        f_tg_s = m_s42.feature_extractor(torch.FloatTensor(tcga_sub)).cpu().numpy()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.8))
    fig.suptitle("PCA eksenleri paneller arasında doğrudan kıyaslanamaz (Seed 42 görselleştirmesi)", fontsize=10, fontstyle="italic")

    panels = [
        (axes[0], test_sub, tcga_sub, f"Ham Uzay (TPM-TPM)\nBACC: {step3['cv_bacc_raw']:.3f} | MMD²: {step3['mmd2_raw']:.3f}"),
        (axes[1], f_te_s, f_tg_s, f"Source-Only Latent\n5-Seed BACC: {step3['cv_bacc_source_mean']:.3f} | MMD²: {step3['mmd2_source_mean']:.3f}"),
        (axes[2], f_te_d, f_tg_d, f"DANN Latent (α={step3['alpha_dann']:.1f})\n5-Seed BACC: {step3['cv_bacc_dann_mean']:.3f} | MMD²: {step3['mmd2_dann_mean']:.3f}"),
    ]
    pca_var_info = []
    for idx_p, (ax, xs, xt, title) in enumerate(panels):
        pca = PCA(n_components=2, random_state=42)
        proj = pca.fit_transform(np.vstack([xs, xt]))
        ev = pca.explained_variance_ratio_ * 100
        pca_var_info.append((float(ev[0]), float(ev[1])))
        ax.scatter(proj[:n_pca, 0], proj[:n_pca, 1], alpha=0.55, label="GDSC Test (In Vitro)", c="steelblue", s=18)
        ax.scatter(proj[n_pca:, 0], proj[n_pca:, 1], alpha=0.55, label="TCGA-LUAD (Klinik)", c="darkorange", s=18)
        ax.set_xlabel(f"PC1 (%{ev[0]:.1f})")
        ax.set_ylabel(f"PC2 (%{ev[1]:.1f})")
        ax.set_title(title, fontsize=10)
        if idx_p == 0:
            ax.legend(loc="best", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(cfg.FIGURES_DIR / "fig2_latent_pca.png", dpi=300)
    plt.close()

    # ---------------------------------------------------------
    # ŞEKİL 3: Filtreli Top-20 Gen (DANN vs Source-Only)
    # ---------------------------------------------------------
    df_filt = df_sal[df_sal["filtered"] == True].copy()
    d_top20 = df_filt.sort_values("dann_filtered_rank_cis").head(20)
    s_top20 = df_filt.sort_values("source_filtered_rank_cis").head(20)

    fig, axes = plt.subplots(1, 2, figsize=(15, 7.5))
    for ax, tdf, col, mtitle in [
        (axes[0], d_top20, "dann_signed_grad_cis", "DANN - Filtreli Top-20 Gen (Cisplatin)"),
        (axes[1], s_top20, "source_signed_grad_cis", "Source-Only - Filtreli Top-20 Gen (Cisplatin)"),
    ]:
        grads = tdf[col].values[::-1]
        genes = tdf["gene"].values[::-1]
        colors = ["crimson" if g == "SLFN11" else ("forestgreen" if v < 0 else "royalblue") for g, v in zip(genes, grads)]
        ax.barh(genes, grads, color=colors)
        ax.axvline(0, color="grey", linestyle="--", linewidth=0.8)
        ax.set_title(mtitle)
        ax.set_xlabel("Ortalama İşaretli Gradyan\n(Negatif: İfade artışı LN_IC50'yi düşürür)")

    patches = [
        mpatches.Patch(color="crimson", label="SLFN11 (Pozitif Kontrol)"),
        mpatches.Patch(color="forestgreen", label="Negatif Gradyan (Duyarlılık)"),
        mpatches.Patch(color="royalblue", label="Pozitif Gradyan (Direnç)"),
    ]
    fig.legend(handles=patches, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=3)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(cfg.FIGURES_DIR / "fig3_top20_genes.png", dpi=300)
    plt.close()

    # ---------------------------------------------------------
    # ŞEKİL 4: SLFN11 Pozitif ve Negatif Yolak Kontrolleri
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5.8))
    bar_colors = ["firebrick" if r.startswith("Pozitif") else "slategray" for r in df_ctrl["control_role"]]
    bars = ax.bar(df_ctrl["drug_name"].str.capitalize(), df_ctrl["gdsc_slfn11_spearman_rho"], color=bar_colors, alpha=0.85)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ymin = min(df_ctrl["gdsc_slfn11_spearman_rho"].min() - 0.14, -0.15)
    ymax = max(df_ctrl["gdsc_slfn11_spearman_rho"].max() + 0.14, 0.18)
    ax.set_ylim(ymin, ymax)
    ax.set_ylabel("Spearman rho (SLFN11 vs LN_IC50, GDSC2)")
    ax.set_title("SLFN11 Pozitif (DNA Hasar / TOP1) ve Negatif (Mitosis / EGFR) Yolak Kontrolü")

    for bar, (_, row) in zip(bars, df_ctrl.iterrows()):
        yv = bar.get_height()
        off = 0.02 if yv >= 0 else -0.02
        va = "bottom" if yv >= 0 else "top"
        txt = f"rho={yv:+.3f}\nDANN grad={row['dann_slfn11_signed_grad']:+.4f}\n(rank {int(row['dann_slfn11_filtered_rank'])})"
        ax.text(bar.get_x() + bar.get_width() / 2.0, yv + off, txt, ha="center", va=va, fontsize=8)

    p_pos = mpatches.Patch(color="firebrick", alpha=0.85, label="Pozitif Kontrol Yolağı (DNA Hasar / TOP1)")
    p_neg = mpatches.Patch(color="slategray", alpha=0.85, label="Negatif Kontrol Yolağı (Mitosis / EGFR)")
    ax.legend(handles=[p_pos, p_neg], loc="upper right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(cfg.FIGURES_DIR / "fig4_slfn11_correlations.png", dpi=300)
    plt.close()

    # ---------------------------------------------------------
    # ŞEKİL 5: Hasta Düzeyi ROC Eğrileri (Birincil & Alternatif ID)
    # ---------------------------------------------------------
    has_alt = (df_alt is not None) and (step4["doce_alt_id"] is not None)
    fig, axes = plt.subplots(1, 2 if has_alt else 1, figsize=(13.5 if has_alt else 7, 6))
    if not has_alt:
        axes = [axes]

    def plot_roc_panel(ax, df_in, doce_id, dann_ci, src_ci, tcga_ctr_d, n_pts):
        pl = df_in.groupby("patient_barcode").agg({
            "score_dann_centered": "mean",
            "score_source_centered": "mean",
            "label_standard": "max",
        }).reset_index()
        yt = pl["label_standard"].values.astype(int)
        fpr_d, tpr_d, _ = roc_curve(yt, pl["score_dann_centered"])
        auc_d = auc(fpr_d, tpr_d)
        fpr_s, tpr_s, _ = roc_curve(yt, pl["score_source_centered"])
        auc_s = auc(fpr_s, tpr_s)
        ax.plot(fpr_d, tpr_d, color="darkcyan", lw=2, label=f"DANN Konsensüs (AUC = {auc_d:.3f})")
        ax.plot(fpr_s, tpr_s, color="darkmagenta", lw=2, linestyle="--", label=f"Source-Only Konsensüs (AUC = {auc_s:.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(
            f"Docetaxel ID {doce_id} (N={n_pts} hasta)\n"
            f"DANN CI: [{dann_ci[0]:.3f}-{dann_ci[1]:.3f}] | Source CI: [{src_ci[0]:.3f}-{src_ci[1]:.3f}]\n"
            f"(TCGA İlaç-İçi Merkezli DANN AUC: {tcga_ctr_d:.3f})",
            fontsize=9.5,
        )
        ax.legend(loc="lower right", fontsize=8.5)

    plot_roc_panel(
        axes[0], df_pred, step4["doce_primary_id"],
        (step4["patient_ci_low"], step4["patient_ci_high"]),
        (step4["patient_source_ci_low"], step4["patient_source_ci_high"]),
        step4["patient_tcga_ctr_dann_auc"], step4["n_patients"],
    )
    if has_alt:
        plot_roc_panel(
            axes[1], df_alt, step4["doce_alt_id"],
            (step4["doce_alt_dann_ci_low"], step4["doce_alt_dann_ci_high"]),
            (step4["doce_alt_source_ci_low"], step4["doce_alt_source_ci_high"]),
            step4["doce_alt_tcga_ctr_dann_auc"], step4["doce_alt_n_patients"],
        )
    plt.tight_layout()
    plt.savefig(cfg.FIGURES_DIR / "fig5_patient_roc.png", dpi=300)
    plt.close()

    # ---------------------------------------------------------
    # ŞEKİL 6: Eğitim / Validasyon Öğrenme Eğrisi & Alpha Taraması
    # ---------------------------------------------------------
    fig, axes = plt.subplots(1, 2 if df_alpha is not None else 1, figsize=(13.5 if df_alpha is not None else 7, 5.5))
    if df_alpha is None:
        axes = [axes]

    for mname, col in [("DANN", "darkcyan"), ("Source-Only", "darkmagenta")]:
        sub = df_hist[df_hist["model"] == mname]
        grp = sub.groupby("epoch")["val_drug_r"].agg(["mean", "std"]).reset_index()
        axes[0].plot(grp["epoch"], grp["mean"], marker="o", color=col, label=f"{mname} Val Drug-Wise r")
        axes[0].fill_between(grp["epoch"], grp["mean"] - grp["std"], grp["mean"] + grp["std"], color=col, alpha=0.18)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation İlaç-İçi Pearson r")
    axes[0].set_title("A) 5-Seed Eğitim Boyunca Validasyon Performansı")
    axes[0].legend(loc="lower right")

    if df_alpha is not None:
        ax2 = axes[1]
        ax2.plot(df_alpha["alpha"], df_alpha["val_drug_r"], marker="s", color="darkcyan", lw=2, label="Val Drug-Wise r")
        ax2.set_xlabel("Alan Kaybı Ağırlığı (α)")
        ax2.set_ylabel("Validation Drug-Wise Pearson r", color="darkcyan")
        ax2_r = ax2.twinx()
        ax2_r.plot(df_alpha["alpha"], df_alpha["val_tcga_mmd2"], marker="^", color="darkorange", linestyle="--", lw=2, label="Val-TCGA MMD²")
        ax2_r.set_ylabel("Latent MMD²", color="darkorange")
        ax2.set_title("B) α Hiperparametre Duyarlılığı (Validasyon)")

    plt.tight_layout()
    plt.savefig(cfg.FIGURES_DIR / "fig6_training_and_alpha.png", dpi=300)
    plt.close()

    # ---------------------------------------------------------
    # ÖZET CSV VE ŞEKİL ALTYAZILARI
    # ---------------------------------------------------------
    n_common_genes = sum(1 for _ in open(cfg.OUT_COMMON_GENES, encoding="utf-8"))
    summary_rows = [
        ("Ortak protein kodlayan gen sayısı (Adım 1)", str(n_common_genes)),
        ("Modelde kullanılan ifade filtreli gen (Adım 2)", str(len(meta["gene_names"]))),
        ("In vitro global r: DANN (5 seed)", f"{step3['dann_global_r_mean']:.4f} ± {step3['dann_global_r_std']:.4f}"),
        ("In vitro global r: Source-Only (5 seed)", f"{step3['source_global_r_mean']:.4f} ± {step3['source_global_r_std']:.4f}"),
        ("In vitro global r: Drug-mean baseline", f"{step3['baseline_global_r']:.4f}"),
        ("In vitro drug-wise r: DANN (5 seed)", f"{step3['dann_drug_r_mean']:.4f} ± {step3['dann_drug_r_std']:.4f}"),
        ("In vitro drug-wise r: Source-Only (5 seed)", f"{step3['source_drug_r_mean']:.4f} ± {step3['source_drug_r_std']:.4f}"),
        ("In vitro RMSE: DANN / Source-Only / Baseline", f"{step3['dann_rmse_mean']:.4f} / {step3['source_rmse_mean']:.4f} / {step3['baseline_rmse']:.4f}"),
        ("Domain CV balanced accuracy: Ham", f"{step3['cv_bacc_raw']:.4f}"),
        ("Domain CV balanced accuracy: Source-Only (5 seed)", f"{step3['cv_bacc_source_mean']:.4f} ± {step3['cv_bacc_source_std']:.4f}"),
        ("Domain CV balanced accuracy: DANN (5 seed)", f"{step3['cv_bacc_dann_mean']:.4f} ± {step3['cv_bacc_dann_std']:.4f}"),
        ("Domain MMD^2: Ham / Source-Only / DANN", f"{step3['mmd2_raw']:.4f} / {step3['mmd2_source_mean']:.4f} / {step3['mmd2_dann_mean']:.4f}"),
        ("PCA açıklanan varyans (Ham / Source / DANN)", f"({pca_var_info[0][0]:.1f}%, {pca_var_info[0][1]:.1f}%) / ({pca_var_info[1][0]:.1f}%, {pca_var_info[1][1]:.1f}%) / ({pca_var_info[2][0]:.1f}%, {pca_var_info[2][1]:.1f}%)"),
        ("Klinik: n_patients / n_cases (Birincil)", f"{step4['n_patients']} / {step4['n_cases']}" if "n_cases" in step4 else f"{step4['n_patients']} / {step4['n_matched_rows']}"),
        ("Hasta AUC (Birincil ID): DANN konsensüs [CI]", f"{step4['patient_consensus_dann_auc']:.4f} [{step4['patient_ci_low']:.4f} - {step4['patient_ci_high']:.4f}]"),
        ("Hasta AUC (Birincil ID): Source-Only konsensüs [CI]", f"{step4['patient_consensus_source_auc']:.4f} [{step4['patient_source_ci_low']:.4f} - {step4['patient_source_ci_high']:.4f}]"),
        ("Delta AUC (Birincil ID) [CI]", f"{step4['patient_consensus_delta_auc']:+.4f} [{step4['patient_diff_ci_low']:.4f} - {step4['patient_diff_ci_high']:.4f}]"),
        ("TCGA İlaç-İçi Merkezli Hasta AUC (DANN / Source)", f"{step4['patient_tcga_ctr_dann_auc']:.4f} / {step4['patient_tcga_ctr_source_auc']:.4f}"),
        ("İlaç-içi ortalama klinik AUC (DANN / Source)", f"{step4['real_mean_drug_auc']:.4f} / {step4['real_mean_drug_auc_source']:.4f}"),
        ("Alternatif Docetaxel ID DANN / Source AUC", f"{step4.get('doce_alt_dann_auc', np.nan):.4f} / {step4.get('doce_alt_source_auc', np.nan):.4f}"),
        ("Strict AUC (Birincil DANN / Source)", f"{step4['strict_pat_auc']:.4f} / {step4['strict_pat_auc_source']:.4f}"),
        ("SLFN11 filtreli rank (DANN / Source / Bazal)", f"{step5['slfn11_rank']} / {step5['slfn11_rank_src']} / {step5['slfn11_rank_basal']}"),
        ("Gradyan kararlılığı Spearman (DANN / Source)", f"{step5['mean_rank_stability']:.4f} / {step5['src_rank_stability']:.4f}"),
        ("Top-100 örtüşme (DANN / Source)", f"%{step5['top100_overlap']*100:.1f} / %{step5['src_top100_overlap']*100:.1f}"),
    ]

    pd.DataFrame(summary_rows, columns=["Metrik", "Değer"]).to_csv(
        cfg.RESULTS_DIR / "final_thesis_summary.csv", index=False, encoding="utf-8-sig"
    )

    legends = (
        f"Şekil 1: In vitro test performansı ve hedef yolaklara göre ilaç-içi korelasyon dağılımı (5 seed).\n"
        f"Şekil 2: Ham TPM, Source-Only ve DANN latent uzaylarının PCA projeksiyonu (5-seed CV BACC ve MMD² ile).\n"
        f"Şekil 3: Cisplatin altında DANN ve Source-Only modelleri için filtreli Top-20 gen gradyanları (SLFN11 vurgulu).\n"
        f"Şekil 4: SLFN11 ifadesi ile LN_IC50 korelasyonları ve model gradyanlarının pozitif/negatif yolak kontrolü.\n"
        f"Şekil 5: TCGA-LUAD hasta düzeyi klinik dış doğrulama ROC eğrileri (N={step4['n_patients']} hasta; birincil ve alternatif Docetaxel ID).\n"
        f"Şekil 6: 5-seed validasyon öğrenme eğrileri ve alan kaybı ağırlığı (α) duyarlılığı.\n"
    )
    (cfg.RESULTS_DIR / "figure_legends.txt").write_text(legends, encoding="utf-8")
    print("[TAMAMLANDI] Adım 6 (v2): Figürler (fig1-fig6) ve final_thesis_summary.csv kaydedildi.")


if __name__ == "__main__":
    main()
