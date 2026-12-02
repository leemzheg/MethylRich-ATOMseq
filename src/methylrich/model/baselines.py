# -*- coding: UTF-8 -*-
"""Optional baseline models on the same cross-validation folds."""
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from .. import config as cfgmod
from ..log import get_logger
from .data import kfold_by_label
from .metrics import auc_ci, cp_ci, roc_auc, tiers_loro


def _make_model(cfg, name, seed):
    if name == "lr":
        return LogisticRegression(
            penalty=cfgmod.get(cfg, "model.baseline.lr_penalty", "l2"),
            C=float(cfgmod.get(cfg, "model.baseline.lr_C", 0.01)),
            max_iter=int(cfgmod.get(cfg, "model.baseline.lr_max_iter", 300)),
            solver="lbfgs")
    if name == "gbm":
        return HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=15, max_bins=64,
            min_samples_leaf=10, l2_regularization=1.0, early_stopping=False,
            random_state=seed)
    raise ValueError("未知基线：%s（lr|gbm）" % name)


def _tiers_from_consensus(cfg, samples, y, cons, fold_of_sample):
    pred = [{"sample": s, "label": int(label), "seed": 0, "fold": int(fold_of_sample[s]),
             "score": float(score)}
            for s, label, score in zip(samples, y, cons)]
    final, thresholds, summary = tiers_loro(
        pred, sens_target=float(cfgmod.get(cfg, "model.sens_target", 0.98)),
        spec_target=float(cfgmod.get(cfg, "model.spec_target", 0.90)))
    return final, thresholds, summary


def run(cfg, X, y, samples, outdir, method="lr", seeds=None):
    """X 是原始张量（未标准化），内部摊平并按折标准化。"""
    logger = get_logger()
    os.makedirs(outdir, exist_ok=True)
    samples = np.asarray(samples)
    y = np.asarray(y).astype(int)
    X = np.asarray(X).reshape(len(X), -1).astype(np.float32)
    seeds = list(seeds or cfgmod.seeds(cfg))
    folds_k = int(cfgmod.get(cfg, "model.folds", 5))
    logger.info("基线 %s：%d 例 × %d 维，%d 个种子", method, len(y), X.shape[1], len(seeds))

    oof_by_seed = []
    fold_rows = []
    started = time.time()
    for seed in seeds:
        oof = np.full(len(y), np.nan)
        for fold_id, (train_idx, valid_idx) in enumerate(
                kfold_by_label(y, folds_k, seed), start=1):
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X[train_idx])
            X_valid = scaler.transform(X[valid_idx])
            model = _make_model(cfg, method, seed)
            model.fit(X_train, y[train_idx])
            oof[valid_idx] = model.predict_proba(X_valid)[:, 1]
            fold_rows.append({
                "seed": seed, "fold": fold_id,
                "valid_auc": round(float(roc_auc_score(y[valid_idx], oof[valid_idx])), 4),
                "train_n": len(train_idx), "valid_n": len(valid_idx)})
        oof_by_seed.append(oof)
        logger.info("  seed %d：AUC %.4f（累计 %.0fs）", seed,
                    roc_auc_score(y, oof), time.time() - started)

    cons = np.mean(oof_by_seed, axis=0)
    auc = roc_auc(y, cons)
    lo, hi = auc_ci(y, cons, n_boot=int(cfgmod.get(cfg, "model.bootstrap", 2000)))
    fold_of_sample = {}
    for fold_id, (_, valid_idx) in enumerate(kfold_by_label(y, folds_k, seeds[0]), 1):
        for idx in valid_idx:
            fold_of_sample[samples[idx]] = fold_id
    final, thresholds, tier_summary = _tiers_from_consensus(
        cfg, samples, y, cons, fold_of_sample)

    out = pd.DataFrame({"sample": samples, "label": y, "score": cons})
    out.to_csv(os.path.join(outdir, "%s_consensus_scores.tsv" % method),
               sep="\t", index=False)
    final.to_csv(os.path.join(outdir, "%s_tiers.tsv" % method), sep="\t", index=False)
    pd.DataFrame(fold_rows).to_csv(os.path.join(outdir, "%s_fold_metrics.tsv" % method),
                                   sep="\t", index=False)
    summary = {
        "method": method, "n": int(len(y)),
        "auc": round(auc, 4), "auc_ci": [round(lo, 4), round(hi, 4)],
        "seeds": [int(s) for s in seeds],
        "tiers": {k: tier_summary[k]["n"] for k in ("low", "intermediate", "high")},
        "threshold": tier_summary["threshold_median"],
        "ppv_high": tier_summary["ppv_high"], "npv_low": tier_summary["npv_low"],
        "ppv_high_ci": tier_summary["ppv_high_ci"],
        "npv_low_ci": tier_summary["npv_low_ci"],
    }
    with open(os.path.join(outdir, "%s_summary.json" % method), "w",
              encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    logger.info("基线 %s 共识 AUC %.4f（%.4f–%.4f）；三层 %d/%d/%d",
                method, auc, lo, hi, summary["tiers"]["low"],
                summary["tiers"]["intermediate"], summary["tiers"]["high"])
    return summary
