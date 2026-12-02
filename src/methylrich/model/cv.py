# -*- coding: UTF-8 -*-
"""Repeated stratified cross-validation and per-fold predictions."""
import os

import numpy as np
import pandas as pd

from .. import config as cfgmod
from ..log import get_logger
from . import cnn
from .data import kfold_by_label
from .metrics import metrics_at, roc_auc, youden_threshold


def _opts(cfg, seed, fold, inner_frac, save_models):
    return {
        "seed": int(seed),
        "epochs": int(cfgmod.get(cfg, "model.epochs", 50)),
        "batch_size": int(cfgmod.get(cfg, "model.batch_size", 32)),
        "lr": float(cfgmod.get(cfg, "model.lr", 1e-3)),
        "weight_decay": float(cfgmod.get(cfg, "model.weight_decay", 5e-4)),
        "patience": int(cfgmod.get(cfg, "model.patience", 15)),
        "loss": cfgmod.get(cfg, "model.loss", "bce"),
        "dropout": float(cfgmod.get(cfg, "model.dropout", 0.05)),
        "widths": tuple(cfgmod.get(cfg, "model.channels", [16, 32, 64, 128])),
        "device": "cpu",
        "tag": "seed%d.fold%d" % (seed, fold),
        "fold": int(fold),
        "inner_frac": float(inner_frac),
        "save_models": bool(save_models),
    }


def run(cfg, X, y, samples, outdir, seeds, inner_frac=None, save_models=True):
    """跑一组种子；返回 (predictions, inner_predictions, fold_metrics)。"""
    logger = get_logger()
    os.makedirs(outdir, exist_ok=True)
    folds = int(cfgmod.get(cfg, "model.folds", 5))
    inner_frac = float(cfgmod.get(cfg, "model.inner_valid_frac", 0.2)
                       if inner_frac is None else inner_frac)
    samples = np.asarray(samples)
    y = np.asarray(y).astype(int)
    valid_rows, inner_rows, fold_rows = [], [], []

    for seed in seeds:
        for fold_id, (train_idx, valid_idx) in enumerate(
                kfold_by_label(y, folds, seed), start=1):
            result = cnn.train_one_fold(
                X[train_idx], y[train_idx], X[valid_idx], y[valid_idx],
                _opts(cfg, seed, fold_id, inner_frac, save_models), outdir)
            score = result["prob"]
            fold_auc = roc_auc(y[valid_idx], score)
            if inner_frac > 0:
                threshold = youden_threshold(result["inner_y"], result["inner_prob"])
            else:
                threshold = youden_threshold(y[train_idx], result["train_prob"])
            sens, spec, _ = metrics_at(y[valid_idx], score, threshold)
            fold_rows.append({
                "seed": seed, "fold": fold_id,
                "best_epoch": result["epoch"],
                "valid_auc": round(float(fold_auc), 4),
                "valid_loss": round(float(result["loss"]), 4),
                "threshold": round(float(threshold), 4),
                "sensitivity": round(float(sens), 4),
                "specificity": round(float(spec), 4),
                "train_n": len(train_idx), "valid_n": len(valid_idx),
            })
            for sample, label, prob in zip(samples[valid_idx], y[valid_idx], score):
                valid_rows.append({"sample": sample, "label": int(label), "seed": seed,
                                   "fold": fold_id, "score": round(float(prob), 4),
                                   "pred": int(prob >= threshold)})
            if inner_frac > 0 and result.get("inner_index") is not None:
                inner_idx = result["inner_index"]
                for sample, label, prob in zip(
                        samples[train_idx][inner_idx], result["inner_y"], result["inner_prob"]):
                    inner_rows.append({"sample": sample, "label": int(label), "seed": seed,
                                       "fold": fold_id, "score": round(float(prob), 4)})
            logger.info("  seed %s fold %d：内层第 %d 轮，外层 AUC %.4f",
                        seed, fold_id, result["epoch"], fold_auc)

    valid_table = pd.DataFrame(valid_rows)
    inner_table = pd.DataFrame(inner_rows)
    fold_table = pd.DataFrame(fold_rows)
    valid_table.to_csv(os.path.join(outdir, "predictions.tsv"), sep="\t", index=False)
    if len(inner_table):
        inner_table.to_csv(os.path.join(outdir, "inner_predictions.tsv"),
                           sep="\t", index=False)
    fold_table.to_csv(os.path.join(outdir, "fold_metrics.tsv"), sep="\t", index=False)
    return valid_table, inner_table, fold_table
