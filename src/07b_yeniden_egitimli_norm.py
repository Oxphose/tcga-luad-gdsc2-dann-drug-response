# -*- coding: utf-8 -*-
"""
ADIM 7b (v2): YENİDEN EĞİTİMLİ (RETRAINED) NORMALİZASYON ABLASYONU (SEED 42)
- Adım 7'deki 'modeller eğitimde GDSC-scaler ile ölçeklenmiş TCGA gördü' sınırlılığını gidermek için
  DANN (seed=42) doğrudan Internal_ZScore ölçeklenmiş TCGA verisiyle sıfırdan eğitilir ve
  aynı TCGA içindeki klinik AUC ile Reference_GDSC_Scaler eğitimi kıyaslanır.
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
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
from models import DynamicDANN, GradReverse
from utils import build_drug_lookup, calc_cv_balanced_acc, compute_mmd_rbf, match_drug_dynamic, set_seed


def main() -> None:
    torch.set_num_threads(8)
    device = torch.device("cpu")
    seed = cfg.RANDOM_SEED

    with open(cfg.PROCESSED_DIR / "split_metadata.pkl", "rb") as f:
        meta = pickle.load(f)
    with open(cfg.RESULTS_DIR / "drug_means_train.pkl", "rb") as f:
        dm_data = pickle.load(f)

    drug_means_train = dm_data["drug_means"]
    global_train_mean = dm_data["global_mean"]
    train_drugs_set = set(meta["train_drugs"])
    tcga_barcodes = np.array(meta["tcga_patient_barcodes"])

    cell_mat = torch.from_numpy(np.load(cfg.PROCESSED_DIR / "cell_matrix.npy")).to(device)
    cidx_tr = torch.from_numpy(np.load(cfg.PROCESSED_DIR / "cell_idx_tr.npy")).to(device)
    cidx_te = torch.from_numpy(np.load(cfg.PROCESSED_DIR / "cell_idx_te.npy")).to(device)
    y_tr = np.load(cfg.PROCESSED_DIR / "y_ic50_tr.npy")
    y_te = np.load(cfg.PROCESSED_DIR / "y_ic50_te.npy")
    drug_ids_tr = np.load(cfg.PROCESSED_DIR / "drug_ids_tr.npy")
    drug_ids_te = np.load(cfg.PROCESSED_DIR / "drug_ids_te.npy")

    drug_fp = pd.read_csv(cfg.OUT_DRUG_FP, index_col=0, compression="gzip")
    fp_mat = torch.FloatTensor(drug_fp.values.astype(np.float32)).to(device)
    fp_row = {int(d): i for i, d in enumerate(drug_fp.index)}
    didx_tr = torch.tensor([fp_row[int(d)] for d in drug_ids_tr], device=device)
    didx_te = torch.tensor([fp_row[int(d)] for d in drug_ids_te], device=device)
    ytr_t = torch.FloatTensor(y_tr).to(device)

    tcga_internal = np.load(cfg.PROCESSED_DIR / "tcga_internal_scaled.npy")
    tcga_int_t = torch.FloatTensor(tcga_internal).to(device)
    uniq_te_idx = np.unique(cidx_te.cpu().numpy())
    test_cell_np = cell_mat[uniq_te_idx].cpu().numpy()
    test_cell_t = torch.FloatTensor(test_cell_np).to(device)

    gene_dim = cell_mat.shape[1]
    drug_dim = fp_mat.shape[1]

    print("=" * 70, flush=True)
    print("ADIM 7b: YENİDEN EĞİTİMLİ INTERNAL Z-SCORE DANN ABLASYONU (SEED 42)", flush=True)
    print("=" * 70, flush=True)

    set_seed(seed)
    model = DynamicDANN(gene_dim, drug_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    task_crit = nn.MSELoss()
    dom_crit = nn.BCEWithLogitsLoss()

    epochs, bs, tgt_bs, alpha = 15, 512, 128, 1.0
    n = len(ytr_t)
    spe = n // bs
    total_steps = epochs * spe
    step = 0
    for ep in range(epochs):
        t0 = time.time()
        model.train()
        perm = torch.randperm(n, device=device)
        ep_t, ep_d = 0.0, 0.0
        for b in range(spe):
            idx = perm[b * bs : (b + 1) * bs]
            g_src = cell_mat[cidx_tr[idx]]
            d_src = fp_mat[didx_tr[idx]]
            y_src = ytr_t[idx]
            step += 1

            p = float(step) / total_steps
            lambda_p = 2.0 / (1.0 + math.exp(-10.0 * p)) - 1.0
            tgt_idx = torch.randint(0, tcga_int_t.size(0), (tgt_bs,), device=device)
            g_tgt = tcga_int_t[tgt_idx]

            combined = torch.cat([g_src, g_tgt], dim=0)
            feat_all = model.feature_extractor(combined)
            task_pred = model.task_predictor(torch.cat([feat_all[:bs], d_src], dim=1))
            loss_task = task_crit(task_pred.squeeze(-1), y_src)
            dom_pred = model.domain_classifier(GradReverse.apply(feat_all, lambda_p))
            dom_lbl = torch.cat([torch.zeros(bs, 1), torch.ones(tgt_bs, 1)], dim=0).to(device)
            loss_dom = 0.5 * (dom_crit(dom_pred[:bs], dom_lbl[:bs]) + dom_crit(dom_pred[bs:], dom_lbl[bs:]))
            loss = loss_task + alpha * loss_dom

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            ep_t += float(loss_task.item())
            ep_d += float(loss_dom.item())
        print(f"  [Retrained Internal-Z ep {ep+1:02d}/{epochs}] task={ep_t/spe:.4f} dom={ep_d/spe:.4f} ({time.time()-t0:.1f}s)", flush=True)

    torch.save(model.state_dict(), cfg.MODELS_DIR / "model_dann_retrained_internalz_seed_42.pth")

    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(cidx_te), 1024):
            preds.append(model.predict_task(cell_mat[cidx_te[i : i + 1024]], fp_mat[didx_te[i : i + 1024]]).squeeze(-1).cpu().numpy())
    preds = np.concatenate(preds)
    glob_r, _ = pearsonr(y_te, preds)
    df_ev = pd.DataFrame({"drug": drug_ids_te, "true": y_te, "pred": preds})
    drug_r = float(np.nanmean([pearsonr(g["true"], g["pred"])[0] for _, g in df_ev.groupby("drug") if len(g) >= 10 and g["true"].std() > 0 and g["pred"].std() > 0]))

    with torch.no_grad():
        f_te = model.feature_extractor(test_cell_t).cpu().numpy()
        f_tg = model.feature_extractor(tcga_int_t).cpu().numpy()
    bacc, _ = calc_cv_balanced_acc(f_te, f_tg)
    mmd2 = compute_mmd_rbf(f_te, f_tg)

    # Klinik AUC (Birincil Docetaxel ID)
    verified_drugs = pd.read_csv(cfg.OUT_DRUG_META)
    tcga_labels = pd.read_csv(cfg.OUT_TCGA_LABELS)
    train_counts = pd.Series(drug_ids_tr).value_counts().to_dict()
    primary_map, all_cands = build_drug_lookup(verified_drugs, set(drug_fp.index.astype(int)), train_drugs_set, train_counts)
    primary_doce_id = all_cands["docetaxel"][0][0]

    tcga_labels["drug_id"] = tcga_labels["drug_name"].apply(lambda x: match_drug_dynamic(x, primary_map, {"docetaxel": primary_doce_id}))
    matched = tcga_labels.dropna(subset=["drug_id"]).copy()
    matched["drug_id"] = matched["drug_id"].astype(int)
    matched = matched[matched["drug_id"].isin(drug_fp.index) & matched["drug_id"].isin(train_drugs_set) & matched["patient_barcode"].isin(tcga_barcodes)].reset_index(drop=True)

    tcga_df_int = pd.DataFrame(tcga_internal, index=tcga_barcodes)
    g_arr = np.array([tcga_df_int.loc[bc].values for bc in matched["patient_barcode"]], dtype=np.float32)
    d_arr = np.array([drug_fp.loc[did].values for did in matched["drug_id"]], dtype=np.float32)
    with torch.no_grad():
        raw_p = model.predict_task(torch.FloatTensor(g_arr), torch.FloatTensor(d_arr)).squeeze(-1).cpu().numpy()
    dm_vec = np.array([drug_means_train.get(d, global_train_mean) for d in matched["drug_id"]])
    matched["score"] = raw_p - dm_vec
    matched["score_tcga_ctr"] = matched["score"] - matched.groupby("drug_id")["score"].transform("mean")
    pat = matched.groupby("patient_barcode").agg({"score": "mean", "score_tcga_ctr": "mean", "label_standard": "max"}).reset_index()

    auc_pat = float(roc_auc_score(pat["label_standard"], pat["score"]))
    auc_ctr = float(roc_auc_score(pat["label_standard"], pat["score_tcga_ctr"]))

    res = pd.DataFrame([{
        "model": "DANN_Retrained_Internal_ZScore_Seed42",
        "test_global_r": float(glob_r),
        "test_drug_r": drug_r,
        "test_tcga_cv_bacc": bacc,
        "test_tcga_mmd2": mmd2,
        "clinical_patient_auc": auc_pat,
        "clinical_tcga_drug_ctr_auc": auc_ctr,
    }])
    res.to_csv(cfg.RESULTS_DIR / "step7b_retrained_internalz.csv", index=False)
    print(res.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
