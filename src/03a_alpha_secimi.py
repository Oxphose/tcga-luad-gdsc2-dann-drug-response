# -*- coding: utf-8 -*-
"""
ADIM 3a (v2): VALİDASYON KÜMESİ ÜZERİNDE DANN ALAN KAYBI AĞIRLIĞI (ALPHA) ARAMASI
- Yalnızca Train ve Validation setleri kullanılır (Test ve klinik etiketlere DOKUNULMAZ).
- Farklı alpha değerleri (0.0, 1.0, 3.0, 5.0) için:
  val_drug_r, val_rmse, dom_loss, latent 5-fold CV balanced accuracy ve MMD^2 ölçülür.
"""

import math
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


def eval_regression(model, cell_mat, cidx, didx, drug_ids_arr, y_true, fp_mat):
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
    d_rs = [
        pearsonr(grp["true"], grp["pred"])[0]
        for _, grp in df_ev.groupby("drug")
        if len(grp) >= 10 and grp["true"].std() > 0 and grp["pred"].std() > 0
    ]
    return float(global_r), float(np.nanmean(d_rs)), rmse


def main() -> None:
    torch.set_num_threads(8)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Hesaplama Birimi: {device} | CPU Threads: {torch.get_num_threads()}", flush=True)

    cell_mat = torch.from_numpy(np.load(cfg.PROCESSED_DIR / "cell_matrix.npy")).to(device)
    cidx_tr = torch.from_numpy(np.load(cfg.PROCESSED_DIR / "cell_idx_tr.npy")).to(device)
    cidx_val = torch.from_numpy(np.load(cfg.PROCESSED_DIR / "cell_idx_val.npy")).to(device)

    y_tr = np.load(cfg.PROCESSED_DIR / "y_ic50_tr.npy")
    y_val = np.load(cfg.PROCESSED_DIR / "y_ic50_val.npy")
    drug_ids_tr = np.load(cfg.PROCESSED_DIR / "drug_ids_tr.npy")
    drug_ids_val = np.load(cfg.PROCESSED_DIR / "drug_ids_val.npy")

    drug_fp = pd.read_csv(cfg.OUT_DRUG_FP, index_col=0, compression="gzip")
    fp_mat = torch.FloatTensor(drug_fp.values.astype(np.float32)).to(device)
    fp_row = {int(d): i for i, d in enumerate(drug_fp.index)}

    didx_tr = torch.tensor([fp_row[int(d)] for d in drug_ids_tr], device=device)
    didx_val = torch.tensor([fp_row[int(d)] for d in drug_ids_val], device=device)
    ytr_t = torch.FloatTensor(y_tr).to(device)

    tcga_mat = np.load(cfg.PROCESSED_DIR / "tcga_scaled.npy")
    tcga_tensor = torch.FloatTensor(tcga_mat).to(device)

    uniq_val_idx = np.unique(cidx_val.cpu().numpy())
    val_cell_mat_np = cell_mat[uniq_val_idx].cpu().numpy()
    val_cell_tensor = torch.FloatTensor(val_cell_mat_np).to(device)

    gene_dim = cell_mat.shape[1]
    drug_dim = fp_mat.shape[1]
    print(f"Gen Boyutu: {gene_dim} | İlaç FP Boyutu: {drug_dim}", flush=True)

    raw_bacc, _ = calc_cv_balanced_acc(val_cell_mat_np, tcga_mat)
    raw_mmd = compute_mmd_rbf(val_cell_mat_np, tcga_mat)
    print(f"[HAM UZAY] Val-TCGA 5-Fold BACC: {raw_bacc:.4f} | MMD^2: {raw_mmd:.6f}", flush=True)

    alphas = [0.0, 1.0, 3.0, 5.0]
    epochs = 12
    bs = 512
    tgt_bs = 128
    n = len(ytr_t)
    spe = n // bs
    total_steps = epochs * spe

    records = []
    for alpha in alphas:
        t0 = time.time()
        set_seed(cfg.RANDOM_SEED)
        model = DynamicDANN(gene_dim, drug_dim).to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
        task_crit = nn.MSELoss()
        dom_crit = nn.BCEWithLogitsLoss()

        step = 0
        last_task_loss, last_dom_loss = 0.0, np.nan
        for epoch in range(epochs):
            ep_t0 = time.time()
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
                    # Sınıf dengesizliği ağırlığı olmadan eşitlenmiş ortalama kayıp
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

            last_task_loss = ep_task / spe
            last_dom_loss = (ep_dom / spe) if alpha > 0.0 else np.nan
            val_gr, val_dr, val_rmse = eval_regression(model, cell_mat, cidx_val, didx_val, drug_ids_val, y_val, fp_mat)
            print(
                f"  [alpha={alpha:.1f} ep={epoch+1:02d}/{epochs}] task={last_task_loss:.3f} dom={last_dom_loss:.3f} "
                f"val_dr={val_dr:.4f} val_rmse={val_rmse:.3f} ({time.time()-ep_t0:.1f}s)",
                flush=True,
            )

        model.eval()
        with torch.no_grad():
            f_val = model.feature_extractor(val_cell_tensor).cpu().numpy()
            f_tcga = model.feature_extractor(tcga_tensor).cpu().numpy()
        bacc, bacc_std = calc_cv_balanced_acc(f_val, f_tcga)
        mmd2 = compute_mmd_rbf(f_val, f_tcga)
        elapsed = time.time() - t0

        print(
            f"=> SONUÇ alpha={alpha:3.1f} | Val drug_r={val_dr:.4f} (global={val_gr:.4f}, RMSE={val_rmse:.4f}) "
            f"| BACC={bacc:.4f} | MMD^2={mmd2:.6f} ({elapsed:.1f}s)\n",
            flush=True,
        )
        records.append({
            "alpha": alpha,
            "val_global_r": val_gr,
            "val_drug_r": val_dr,
            "val_rmse": val_rmse,
            "final_train_task_loss": last_task_loss,
            "final_train_dom_loss": last_dom_loss,
            "val_tcga_cv_bacc": bacc,
            "val_tcga_cv_bacc_std": bacc_std,
            "val_tcga_mmd2": mmd2,
            "raw_val_tcga_cv_bacc": raw_bacc,
            "raw_val_tcga_mmd2": raw_mmd,
            "elapsed_sec": elapsed,
        })

    df_res = pd.DataFrame(records)
    out_csv = cfg.RESULTS_DIR / "step3a_alpha_tuning_val.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"[+] Kaydedildi: {out_csv}", flush=True)


if __name__ == "__main__":
    main()
