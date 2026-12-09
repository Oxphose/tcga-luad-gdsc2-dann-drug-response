# -*- coding: utf-8 -*-
"""
ADIM 3 (v2): 5-SEED DANN (alpha=1.0) VE SOURCE-ONLY EĞİTİMİ, YOLAK ANALİZİ VE MULTI-SEED DOMAIN UYUMU
- Eğitim boyunca her epoch'ta train_task_loss, train_dom_loss ve Validation metrikleri loglanır.
- Test kümesinde Global r, Drug-Wise r, RMSE ve TARGET_PATHWAY bazlı kırılım hesaplanır.
- Ham uzay, Source-Only (5 seed) ve DANN (5 seed) için 5-fold CV Balanced Accuracy ve MMD^2 ölçülür.
"""

import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
from models import DynamicDANN, GradReverse
from utils import calc_cv_balanced_acc, compute_mmd_rbf, set_seed


def evaluate_predictions(model, cell_mat, cidx, didx, drug_ids_arr, y_true, fp_mat):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(cidx), 1024):
            g = cell_mat[cidx[i : i + 1024]]
            d = fp_mat[didx[i : i + 1024]]
            out = model.predict_task(g, d)
            preds.append(out.squeeze(-1).cpu().numpy())
    preds = np.concatenate(preds)
    global_r, _ = pearsonr(y_true, preds)
    rmse = float(np.sqrt(mean_squared_error(y_true, preds)))
    df_ev = pd.DataFrame({"drug": drug_ids_arr, "true": y_true, "pred": preds})
    drug_r_map = {}
    for d_id, grp in df_ev.groupby("drug"):
        if len(grp) >= 10 and grp["true"].std() > 0 and grp["pred"].std() > 0:
            drug_r_map[int(d_id)] = float(pearsonr(grp["true"], grp["pred"])[0])
    mean_drug_r = float(np.nanmean(list(drug_r_map.values()))) if drug_r_map else np.nan
    return float(global_r), mean_drug_r, rmse, drug_r_map, preds


def train_single_model(
    seed: int,
    alpha: float,
    epochs: int,
    bs: int,
    tgt_bs: int,
    cell_mat,
    cidx_tr,
    didx_tr,
    ytr_t,
    cidx_val,
    didx_val,
    drug_ids_val,
    y_val,
    fp_mat,
    tcga_tensor,
    gene_dim: int,
    drug_dim: int,
    device,
):
    set_seed(seed)
    model_tag = "DANN" if alpha > 0.0 else "Source-Only"
    model = DynamicDANN(gene_dim, drug_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    task_crit = nn.MSELoss()
    dom_crit = nn.BCEWithLogitsLoss()

    n = len(ytr_t)
    spe = n // bs
    total_steps = epochs * spe
    step = 0
    history_rows = []

    for epoch in range(epochs):
        t_ep = time.time()
        model.train()
        perm = torch.randperm(n, device=device)
        ep_task, ep_dom = 0.0, 0.0

        for b in range(spe):
            idx = perm[b * bs : (b + 1) * bs]
            g_src = cell_mat[cidx_tr[idx]]
            d_src = fp_mat[didx_tr[idx]]
            y_src = ytr_t[idx]
            step += 1

            if alpha > 0.0:
                p = float(step) / total_steps
                lambda_p = 2.0 / (1.0 + math.exp(-10.0 * p)) - 1.0
                tgt_idx = torch.randint(0, tcga_tensor.size(0), (tgt_bs,), device=device)
                g_tgt = tcga_tensor[tgt_idx]

                combined_g = torch.cat([g_src, g_tgt], dim=0)
                feat_all = model.feature_extractor(combined_g)
                feat_src = feat_all[:bs]

                task_pred = model.task_predictor(torch.cat([feat_src, d_src], dim=1))
                loss_task = task_crit(task_pred.squeeze(-1), y_src)

                dom_pred = model.domain_classifier(GradReverse.apply(feat_all, lambda_p))
                dom_labels = torch.cat([torch.zeros(bs, 1), torch.ones(tgt_bs, 1)], dim=0).to(device)
                loss_dom = 0.5 * (
                    dom_crit(dom_pred[:bs], dom_labels[:bs])
                    + dom_crit(dom_pred[bs:], dom_labels[bs:])
                )
                total_loss = loss_task + alpha * loss_dom
                ep_dom += float(loss_dom.item())
            else:
                feat_src = model.feature_extractor(g_src)
                task_pred = model.task_predictor(torch.cat([feat_src, d_src], dim=1))
                loss_task = task_crit(task_pred.squeeze(-1), y_src)
                total_loss = loss_task

            ep_task += float(loss_task.item())
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

        tr_task = ep_task / spe
        tr_dom = (ep_dom / spe) if alpha > 0.0 else np.nan
        val_gr, val_dr, val_rmse, _, _ = evaluate_predictions(
            model, cell_mat, cidx_val, didx_val, drug_ids_val, y_val, fp_mat
        )
        print(
            f"  [Seed {seed} | {model_tag:11s} | ep {epoch+1:02d}/{epochs}] "
            f"task={tr_task:.4f} dom={tr_dom:.4f} | val_dr={val_dr:.4f} val_rmse={val_rmse:.4f} ({time.time()-t_ep:.1f}s)",
            flush=True,
        )
        history_rows.append({
            "seed": seed,
            "model": model_tag,
            "alpha": alpha,
            "epoch": epoch + 1,
            "train_task_loss": tr_task,
            "train_dom_loss": tr_dom,
            "val_global_r": val_gr,
            "val_drug_r": val_dr,
            "val_rmse": val_rmse,
        })

    return model, history_rows


def main() -> None:
    torch.set_num_threads(8)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Hesaplama Birimi: {device} | CPU Threads: {torch.get_num_threads()}", flush=True)

    cell_mat = torch.from_numpy(np.load(cfg.PROCESSED_DIR / "cell_matrix.npy")).to(device)
    cidx_tr = torch.from_numpy(np.load(cfg.PROCESSED_DIR / "cell_idx_tr.npy")).to(device)
    cidx_val = torch.from_numpy(np.load(cfg.PROCESSED_DIR / "cell_idx_val.npy")).to(device)
    cidx_te = torch.from_numpy(np.load(cfg.PROCESSED_DIR / "cell_idx_te.npy")).to(device)

    y_tr = np.load(cfg.PROCESSED_DIR / "y_ic50_tr.npy")
    y_val = np.load(cfg.PROCESSED_DIR / "y_ic50_val.npy")
    y_te = np.load(cfg.PROCESSED_DIR / "y_ic50_te.npy")

    drug_ids_tr = np.load(cfg.PROCESSED_DIR / "drug_ids_tr.npy")
    drug_ids_val = np.load(cfg.PROCESSED_DIR / "drug_ids_val.npy")
    drug_ids_te = np.load(cfg.PROCESSED_DIR / "drug_ids_te.npy")

    drug_fp = pd.read_csv(cfg.OUT_DRUG_FP, index_col=0, compression="gzip")
    fp_mat = torch.FloatTensor(drug_fp.values.astype(np.float32)).to(device)
    fp_row = {int(d): i for i, d in enumerate(drug_fp.index)}

    didx_tr = torch.tensor([fp_row[int(d)] for d in drug_ids_tr], device=device)
    didx_val = torch.tensor([fp_row[int(d)] for d in drug_ids_val], device=device)
    didx_te = torch.tensor([fp_row[int(d)] for d in drug_ids_te], device=device)
    ytr_t = torch.FloatTensor(y_tr).to(device)

    tcga_mat = np.load(cfg.PROCESSED_DIR / "tcga_scaled.npy")
    tcga_tensor = torch.FloatTensor(tcga_mat).to(device)

    uniq_te_idx = np.unique(cidx_te.cpu().numpy())
    test_cell_np = cell_mat[uniq_te_idx].cpu().numpy()
    test_cell_tensor = torch.FloatTensor(test_cell_np).to(device)

    gene_dim = cell_mat.shape[1]
    drug_dim = fp_mat.shape[1]
    print(f"Gen Boyutu: {gene_dim} | İlaç Vektör Boyutu: {drug_dim}", flush=True)

    # İlaç-Ortalaması Baseline
    drug_means_train = pd.DataFrame({"drug": drug_ids_tr, "ic50": y_tr}).groupby("drug")["ic50"].mean().to_dict()
    global_train_mean = float(np.mean(y_tr))
    with open(cfg.RESULTS_DIR / "drug_means_train.pkl", "wb") as f:
        pickle.dump({"drug_means": drug_means_train, "global_mean": global_train_mean}, f)

    pred_base = np.array([drug_means_train.get(int(d), global_train_mean) for d in drug_ids_te])
    rmse_base = float(np.sqrt(mean_squared_error(y_te, pred_base)))
    r_base, _ = pearsonr(y_te, pred_base)
    print(f"[-] Drug-Mean Baseline (Test) -> Global r: {r_base:.4f} | RMSE: {rmse_base:.4f}", flush=True)

    # Ham Uzay Domain Ayrışması (Test vs TCGA)
    bacc_raw, std_raw = calc_cv_balanced_acc(test_cell_np, tcga_mat)
    mmd_raw = compute_mmd_rbf(test_cell_np, tcga_mat)
    print(f"[-] Ham Uzay (Test vs TCGA) -> 5-Fold BACC: {bacc_raw:.4f} ± {std_raw:.4f} | MMD^2: {mmd_raw:.6f}", flush=True)

    # Validasyon (Adım 3a) sonucunda alpha=1.0 DANN için seçildi (en yüksek val_drug_r ve en düşük val_rmse)
    ALPHA_DANN = 1.0
    EPOCHS = 15
    BS = 512
    TGT_BS = 128

    all_history = []
    seed_rows = []
    drug_meta = pd.read_csv(cfg.OUT_DRUG_META)
    drug_to_pathway = dict(zip(drug_meta["DRUG_ID"].astype(int), drug_meta["TARGET_PATHWAY"].fillna("Unclassified")))
    drug_to_name = dict(zip(drug_meta["DRUG_ID"].astype(int), drug_meta["DRUG_NAME"].astype(str)))

    dann_drug_rmaps, src_drug_rmaps = [], []
    dann_global_r, dann_drug_r, dann_rmse = [], [], []
    src_global_r, src_drug_r, src_rmse = [], [], []
    dann_bacc_list, dann_mmd_list = [], []
    src_bacc_list, src_mmd_list = [], []

    for s in cfg.SEEDS:
        print("\n" + "=" * 70, flush=True)
        print(f"SEED {s} EĞİTİLİYOR (DANN alpha={ALPHA_DANN} ve Source-Only)", flush=True)
        print("=" * 70, flush=True)

        m_d, h_d = train_single_model(
            s, ALPHA_DANN, EPOCHS, BS, TGT_BS,
            cell_mat, cidx_tr, didx_tr, ytr_t,
            cidx_val, didx_val, drug_ids_val, y_val,
            fp_mat, tcga_tensor, gene_dim, drug_dim, device,
        )
        all_history.extend(h_d)
        torch.save(m_d.state_dict(), cfg.MODELS_DIR / f"model_dann_seed_{s}.pth")

        m_s, h_s = train_single_model(
            s, 0.0, EPOCHS, BS, TGT_BS,
            cell_mat, cidx_tr, didx_tr, ytr_t,
            cidx_val, didx_val, drug_ids_val, y_val,
            fp_mat, tcga_tensor, gene_dim, drug_dim, device,
        )
        all_history.extend(h_s)
        torch.save(m_s.state_dict(), cfg.MODELS_DIR / f"model_source_seed_{s}.pth")

        # Test Değerlendirmesi
        gd, dd, rd, rmap_d, _ = evaluate_predictions(m_d, cell_mat, cidx_te, didx_te, drug_ids_te, y_te, fp_mat)
        gs, ds, rs, rmap_s, _ = evaluate_predictions(m_s, cell_mat, cidx_te, didx_te, drug_ids_te, y_te, fp_mat)
        dann_global_r.append(gd); dann_drug_r.append(dd); dann_rmse.append(rd); dann_drug_rmaps.append(rmap_d)
        src_global_r.append(gs); src_drug_r.append(ds); src_rmse.append(rs); src_drug_rmaps.append(rmap_s)

        # Multi-seed Domain Uyumu (Test vs TCGA)
        m_d.eval(); m_s.eval()
        with torch.no_grad():
            f_te_d = m_d.feature_extractor(test_cell_tensor).cpu().numpy()
            f_tg_d = m_d.feature_extractor(tcga_tensor).cpu().numpy()
            f_te_s = m_s.feature_extractor(test_cell_tensor).cpu().numpy()
            f_tg_s = m_s.feature_extractor(tcga_tensor).cpu().numpy()

        bd, _ = calc_cv_balanced_acc(f_te_d, f_tg_d)
        bs_acc, _ = calc_cv_balanced_acc(f_te_s, f_tg_s)
        md = compute_mmd_rbf(f_te_d, f_tg_d)
        ms = compute_mmd_rbf(f_te_s, f_tg_s)
        dann_bacc_list.append(bd); dann_mmd_list.append(md)
        src_bacc_list.append(bs_acc); src_mmd_list.append(ms)

        print(
            f"=> Seed {s} TEST | DANN drug_r={dd:.4f} (glob={gd:.4f}, RMSE={rd:.4f}, BACC={bd:.4f}, MMD2={md:.4f}) "
            f"| Source drug_r={ds:.4f} (glob={gs:.4f}, RMSE={rs:.4f}, BACC={bs_acc:.4f}, MMD2={ms:.4f})",
            flush=True,
        )

        seed_rows.append({
            "seed": s,
            "dann_global_r": gd, "dann_drug_r": dd, "dann_rmse": rd, "dann_cv_bacc": bd, "dann_mmd2": md,
            "source_global_r": gs, "source_drug_r": ds, "source_rmse": rs, "source_cv_bacc": bs_acc, "source_mmd2": ms,
        })

        # Her seed sonrası ara kayıt (veri kaybını önler)
        pd.DataFrame(all_history).to_csv(cfg.RESULTS_DIR / "step3_training_history.csv", index=False)
        pd.DataFrame(seed_rows).to_csv(cfg.RESULTS_DIR / "step3_seed_details.csv", index=False)

    # İlaç ve TARGET_PATHWAY bazlı test performansı (5 seed ortalaması)
    all_eval_drugs = sorted(list(set(dann_drug_rmaps[0].keys()) & set(src_drug_rmaps[0].keys())))
    drug_perf_rows = []
    for d_id in all_eval_drugs:
        d_vals = [rm[d_id] for rm in dann_drug_rmaps if d_id in rm]
        s_vals = [rm[d_id] for rm in src_drug_rmaps if d_id in rm]
        drug_perf_rows.append({
            "drug_id": d_id,
            "drug_name": drug_to_name.get(d_id, str(d_id)),
            "target_pathway": drug_to_pathway.get(d_id, "Unclassified"),
            "dann_r_mean": float(np.mean(d_vals)),
            "dann_r_std": float(np.std(d_vals)),
            "source_r_mean": float(np.mean(s_vals)),
            "source_r_std": float(np.std(s_vals)),
        })
    df_drug_perf = pd.DataFrame(drug_perf_rows)
    df_drug_perf.to_csv(cfg.RESULTS_DIR / "step3_per_drug_test_r.csv", index=False, encoding="utf-8-sig")

    df_pathway = (
        df_drug_perf.groupby("target_pathway")
        .agg(
            n_drugs=("drug_id", "count"),
            dann_r_mean=("dann_r_mean", "mean"),
            dann_r_median=("dann_r_mean", "median"),
            source_r_mean=("source_r_mean", "mean"),
            source_r_median=("source_r_mean", "median"),
        )
        .reset_index()
        .sort_values("source_r_mean", ascending=False)
    )
    df_pathway.to_csv(cfg.RESULTS_DIR / "step3_pathway_performance.csv", index=False, encoding="utf-8-sig")

    step3_metrics = {
        "alpha_dann": ALPHA_DANN,
        "epochs": EPOCHS,
        "baseline_global_r": float(r_base),
        "baseline_rmse": float(rmse_base),
        "dann_global_r_mean": float(np.mean(dann_global_r)),
        "dann_global_r_std": float(np.std(dann_global_r)),
        "dann_drug_r_mean": float(np.mean(dann_drug_r)),
        "dann_drug_r_std": float(np.std(dann_drug_r)),
        "dann_rmse_mean": float(np.mean(dann_rmse)),
        "dann_rmse_std": float(np.std(dann_rmse)),
        "source_global_r_mean": float(np.mean(src_global_r)),
        "source_global_r_std": float(np.std(src_global_r)),
        "source_drug_r_mean": float(np.mean(src_drug_r)),
        "source_drug_r_std": float(np.std(src_drug_r)),
        "source_rmse_mean": float(np.mean(src_rmse)),
        "source_rmse_std": float(np.std(src_rmse)),
        "cv_bacc_raw": float(bacc_raw),
        "mmd2_raw": float(mmd_raw),
        "cv_bacc_source_mean": float(np.mean(src_bacc_list)),
        "cv_bacc_source_std": float(np.std(src_bacc_list)),
        "mmd2_source_mean": float(np.mean(src_mmd_list)),
        "mmd2_source_std": float(np.std(src_mmd_list)),
        "cv_bacc_dann_mean": float(np.mean(dann_bacc_list)),
        "cv_bacc_dann_std": float(np.std(dann_bacc_list)),
        "mmd2_dann_mean": float(np.mean(dann_mmd_list)),
        "mmd2_dann_std": float(np.std(dann_mmd_list)),
        "cv_bacc_source": float(src_bacc_list[0]),
        "cv_bacc_dann": float(dann_bacc_list[0]),
        "seeds": cfg.SEEDS,
    }
    with open(cfg.RESULTS_DIR / "step3_in_vitro_metrics.pkl", "wb") as f:
        pickle.dump(step3_metrics, f)

    print("\n" + "=" * 70, flush=True)
    print("[TAMAMLANDI] Adım 3 (v2) başarıyla tamamlandı.", flush=True)
    print("=" * 70, flush=True)


if __name__ == "__main__":
    main()
