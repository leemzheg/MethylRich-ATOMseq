# -*- coding: UTF-8 -*-
"""Metrics, thresholds and risk tiers."""
import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.metrics import roc_auc_score, roc_curve


# Basic metrics
def roc_auc(y, score):
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, score))


def auc_ci(y, score, n_boot=2000, seed=42):
    """患者级 bootstrap 95% CI（百分位法）。"""
    y = np.asarray(y).astype(int)
    score = np.asarray(score)
    rng = np.random.RandomState(seed)
    vals = []
    for _ in range(int(n_boot)):
        idx = rng.randint(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(roc_auc_score(y[idx], score[idx]))
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def cp_ci(k, n, alpha=0.05):
    """Clopper-Pearson 精确区间。"""
    if n == 0:
        return float("nan"), float("nan")
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def mannwhitney_p(group1, group0):
    from scipy.stats import mannwhitneyu
    if len(group1) == 0 or len(group0) == 0:
        return float("nan")
    return float(mannwhitneyu(group1, group0, alternative="two-sided")[1])


def youden_threshold(y, score):
    """Youden 指数最大处的阈值；只在训练/内层数据上算。"""
    fpr, tpr, thresholds = roc_curve(np.asarray(y).astype(int), score)
    return float(thresholds[int(np.argmax(tpr - fpr))])


def metrics_at(y, score, threshold):
    y = np.asarray(y).astype(int)
    pred = (np.asarray(score) >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    acc = (tp + tn) / max(len(y), 1)
    return sens, spec, acc


def sens_at_spec(y, score, target=0.5):
    """ROC 上特异度最接近 target 的点的 (阈值, 敏感度, 特异度)。"""
    fpr, tpr, thr = roc_curve(np.asarray(y).astype(int), score)
    k = int(np.argmin(np.abs((1 - fpr) - target)))
    return float(thr[k]), float(tpr[k]), float(1 - fpr[k])


# Consensus and tiers
def consensus(pred):
    """逐样本跨重复平均：sample/label/n_run/mean/median/std + vote_ratio。"""
    frame = pd.DataFrame(pred)
    grouped = frame.groupby(["sample", "label"], as_index=False).agg(
        n_run=("score", "size"),
        mean_score=("score", "mean"),
        median_score=("score", "median"),
        std_score=("score", "std"))
    if "pred" in frame.columns:
        grouped["vote_ratio"] = frame.groupby(["sample", "label"])["pred"].mean().to_numpy()
    grouped = grouped.sort_values("sample").reset_index(drop=True)
    for column in ("mean_score", "median_score", "std_score", "vote_ratio"):
        if column in grouped.columns:
            grouped[column] = grouped[column].round(4)
    return grouped


def tiers_loro(pred, sens_target=0.98, spec_target=0.90):
    """留一折导出阈值：每折阈值来自其余四折的共识分数，绝不看被分层的那折。

    返回 (final, thresholds, summary)。
    """
    frame = pd.DataFrame(pred)
    cons = (frame.groupby(["sample", "label"], as_index=False)
            .agg(n=("score", "size"), mean_score=("score", "mean")))
    # first-seed fold assignment
    first_seed = frame["seed"].min()
    part = frame[frame["seed"] == first_seed][["sample", "fold"]].drop_duplicates("sample")
    cons = cons.merge(part, on="sample", how="left")

    rows, thr_rows = [], []
    for g in sorted(cons["fold"].dropna().unique()):
        other = cons[cons["fold"] != g]
        cur = cons[cons["fold"] == g]
        t_low = float(np.percentile(other.loc[other["label"] == 1, "mean_score"],
                                    100 * (1 - sens_target)))
        t_high = float(np.percentile(other.loc[other["label"] == 0, "mean_score"],
                                     100 * spec_target))
        thr_rows.append({"fold": int(g), "t_low": round(t_low, 4),
                         "t_high": round(t_high, 4)})
        tier = np.where(cur["mean_score"] < t_low, "low",
                        np.where(cur["mean_score"] < t_high, "intermediate", "high"))
        for sample, label, score, t in zip(cur["sample"], cur["label"],
                                          cur["mean_score"], tier):
            rows.append({"sample": sample, "label": int(label), "fold": int(g),
                         "score": float(score), "tier": t})
    final = pd.DataFrame(rows)
    thresholds = pd.DataFrame(thr_rows)
    summary = _tier_summary(final, thresholds)
    return final, thresholds, summary


def _tier_summary(final, thresholds):
    summary = {
        "method": "loro",
        "n": int(len(final)),
        "threshold_per_fold": thresholds.to_dict("records"),
        "threshold_median": {
            "t_low": round(float(thresholds["t_low"].median()), 4),
            "t_high": round(float(thresholds["t_high"].median()), 4)},
        "threshold_range": {
            "t_low": [round(float(thresholds["t_low"].min()), 4),
                      round(float(thresholds["t_low"].max()), 4)],
            "t_high": [round(float(thresholds["t_high"].min()), 4),
                       round(float(thresholds["t_high"].max()), 4)]},
    }
    for tier in ("low", "intermediate", "high"):
        sub = final[final["tier"] == tier]
        mal = int((sub["label"] == 1).sum())
        ben = int((sub["label"] == 0).sum())
        lo_m, hi_m = cp_ci(mal, len(sub))
        lo_b, hi_b = cp_ci(ben, len(sub))
        summary[tier] = {
            "n": int(len(sub)), "malignant": mal, "benign": ben,
            "malignant_pct": round(100 * mal / len(sub), 1) if len(sub) else None,
            "malignant_ci": [round(100 * lo_m, 1), round(100 * hi_m, 1)],
            "benign_pct": round(100 * ben / len(sub), 1) if len(sub) else None,
            "benign_ci": [round(100 * lo_b, 1), round(100 * hi_b, 1)]}
    high = final[final["tier"] == "high"]
    low = final[final["tier"] == "low"]
    summary["ppv_high"] = round(float((high["label"] == 1).mean()), 4) if len(high) else None
    summary["ppv_high_ci"] = [round(100 * v, 1) for v in
                              cp_ci(int((high["label"] == 1).sum()), len(high))]
    summary["npv_low"] = round(float((low["label"] == 0).mean()), 4) if len(low) else None
    summary["npv_low_ci"] = [round(100 * v, 1) for v in
                             cp_ci(int((low["label"] == 0).sum()), len(low))]
    summary["sens_low_tier_negative"] = round(
        float((final["label"][final["tier"] != "low"] == 1).sum())
        / float((final["label"] == 1).sum()), 4)
    summary["spec_low_tier_negative"] = round(
        float((final["label"][final["tier"] == "low"] == 0).sum())
        / float((final["label"] == 0).sum()), 4)
    return summary


def evaluate_cohort(name, y, score, n_boot=2000, threshold=None):
    y = np.asarray(y).astype(int)
    score = np.asarray(score)
    auc = roc_auc(y, score)
    lo, hi = auc_ci(y, score, n_boot=n_boot)
    t50, sens50, spec50 = sens_at_spec(y, score, 0.5)
    out = {
        "cohort": name, "n": int(len(y)),
        "n_positive": int((y == 1).sum()), "n_negative": int((y == 0).sum()),
        "auc": round(auc, 4), "auc_ci_low": round(lo, 4), "auc_ci_high": round(hi, 4),
        "bootstrap": int(n_boot),
        "threshold_50spec": round(t50, 4),
        "sensitivity_50spec": round(sens50, 4),
        "specificity_50spec": round(spec50, 4),
        "n_sens": [int((score[y == 1] >= t50).sum()), int((y == 1).sum())],
        "mwu_p": mannwhitney_p(score[y == 1], score[y == 0]),
        "median_positive": round(float(np.median(score[y == 1])), 4) if (y == 1).any() else None,
        "median_negative": round(float(np.median(score[y == 0])), 4) if (y == 0).any() else None,
    }
    if threshold is not None:
        sens, spec, acc = metrics_at(y, score, threshold)
        out.update({"threshold": round(float(threshold), 4),
                    "sensitivity": round(sens, 4), "specificity": round(spec, 4),
                    "accuracy": round(acc, 4)})
    return out


def stage_sensitivity(consensus_frame, threshold, stages):
    """各分期在固定阈值下的敏感度 + Clopper-Pearson CI。"""
    out = {}
    labels = consensus_frame["label"].to_numpy()
    scores = consensus_frame["mean_score"].to_numpy()
    stage_arr = np.array([stages.get(s, "unknown") for s in consensus_frame["sample"]])
    for stage in sorted({s for s in stage_arr if s not in ("unknown", "", "nan", "None")}):
        mask = (stage_arr == stage) & (labels == 1)
        n = int(mask.sum())
        if n == 0:
            continue
        hit = int((scores[mask] >= threshold).sum())
        lo, hi = cp_ci(hit, n)
        out[stage] = {"hit": hit, "n": n, "pct": round(100 * hit / n, 1),
                      "ci": [round(100 * lo, 1), round(100 * hi, 1)]}
    return out
