# -*- coding: utf-8 -*-
"""Ortak yardımcı fonksiyonlar: seed sabitleme, ilaç eşleme, domain metrikleri."""

import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clean_drug_name(name: str) -> str:
    if not isinstance(name, str):
        return ""
    s = name.lower()
    for token in ["hydrochloride", "disodium", "tartrate", "nab-"]:
        s = s.replace(token, "")
    return " ".join(s.split())


def build_drug_lookup(
    verified_drugs_df: pd.DataFrame,
    valid_fp_ids: set,
    train_drugs_set: set,
    train_counts: Dict[int, int],
) -> Tuple[Dict[str, int], Dict[str, List[Tuple[int, int]]]]:
    """
    Aynı isimde birden fazla GDSC2 ID'si varsa (örn. Docetaxel, Cisplatin, Gemcitabine),
    sessiz üzerine yazmayı önleyerek eğitim satır sayısı en yüksek ID'yi birincil seçer.
    Döner: (primary_map[clean_name -> drug_id], all_candidates[clean_name -> [(id, n_tr), ...]])
    """
    candidates: Dict[str, List[Tuple[int, int]]] = {}
    for _, row in verified_drugs_df.iterrows():
        cname = clean_drug_name(str(row["DRUG_NAME"]))
        d_id = int(row["DRUG_ID"])
        if not cname:
            continue
        if d_id in valid_fp_ids and d_id in train_drugs_set:
            n_tr = int(train_counts.get(d_id, 0))
            candidates.setdefault(cname, []).append((d_id, n_tr))

    primary_map: Dict[str, int] = {}
    for cname, id_list in candidates.items():
        # Tekilleştir ve eğitim satır sayısına göre azalan sırala (eşitlikte küçük ID öncelikli)
        uniq = sorted(set(id_list), key=lambda x: (-x[1], x[0]))
        candidates[cname] = uniq
        primary_map[cname] = uniq[0][0]

    return primary_map, candidates


def match_drug_dynamic(
    drug_name: str,
    primary_map: Dict[str, int],
    override_map: Optional[Dict[str, int]] = None,
) -> Optional[int]:
    if not isinstance(drug_name, str):
        return None
    cname = clean_drug_name(drug_name)
    if not cname:
        return None
    if override_map and cname in override_map:
        return override_map[cname]
    return primary_map.get(cname, None)


def calc_cv_balanced_acc(
    feat_s: np.ndarray, feat_t: np.ndarray, random_state: int = 42
) -> Tuple[float, float]:
    X = np.vstack([feat_s, feat_t])
    y = np.array([0] * len(feat_s) + [1] * len(feat_t))
    lr = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=random_state)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    scores = cross_val_score(lr, X, y, cv=cv, scoring="balanced_accuracy")
    return float(np.mean(scores)), float(np.std(scores))


def compute_mmd_rbf(
    X: np.ndarray,
    Y: np.ndarray,
    max_samples: int = 400,
    seed: int = 42,
) -> float:
    """Çoklu ölçekli RBF çekirdeği ile yansız/örneklenmiş MMD^2 tahmini."""
    rng = np.random.RandomState(seed)
    if len(X) > max_samples:
        X = X[rng.choice(len(X), size=max_samples, replace=False)]
    if len(Y) > max_samples:
        Y = Y[rng.choice(len(Y), size=max_samples, replace=False)]

    X = X.astype(np.float64)
    Y = Y.astype(np.float64)

    XX = np.sum(X * X, axis=1, keepdims=True)
    YY = np.sum(Y * Y, axis=1, keepdims=True)
    dist_xx = np.maximum(XX + XX.T - 2.0 * (X @ X.T), 0.0)
    dist_yy = np.maximum(YY + YY.T - 2.0 * (Y @ Y.T), 0.0)
    dist_xy = np.maximum(XX + YY.T - 2.0 * (X @ Y.T), 0.0)

    # Medyan sezgisel bant genişliği
    all_dists = dist_xy.ravel()
    med = np.median(all_dists[all_dists > 0]) if np.any(all_dists > 0) else 1.0
    gammas = [1.0 / (med * factor) for factor in (0.25, 1.0, 4.0)]

    m = len(X)
    n = len(Y)
    mmd2 = 0.0
    for g in gammas:
        K_xx = np.exp(-g * dist_xx)
        K_yy = np.exp(-g * dist_yy)
        K_xy = np.exp(-g * dist_xy)
        np.fill_diagonal(K_xx, 0.0)
        np.fill_diagonal(K_yy, 0.0)
        term_xx = K_xx.sum() / (m * (m - 1))
        term_yy = K_yy.sum() / (n * (n - 1))
        term_xy = 2.0 * K_xy.mean()
        mmd2 += term_xx + term_yy - term_xy

    return float(mmd2 / len(gammas))
