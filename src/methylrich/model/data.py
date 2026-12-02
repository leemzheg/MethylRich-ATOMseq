# -*- coding: UTF-8 -*-
"""Sample table, four-channel matrices, tensors and fold splits."""
import os

import numpy as np
import pandas as pd

from .. import config as cfgmod
from ..log import get_logger


# Sample table
def load_manifest(cfg) -> pd.DataFrame:
    """Load the sample sheet and return sample, label and stage."""
    from .. import samples as samplemod
    rows = samplemod.load_sheet(cfg)
    masks = samplemod.label_mask(rows, cfg)
    data = []
    for row, label in zip(rows, masks):
        if label is None:
            continue
        data.append({"sample": row["sample"], "label": int(label),
                     "stage": row.get("stage") or "unknown"})
    frame = pd.DataFrame(data).sort_values("sample").reset_index(drop=True)
    if frame["label"].nunique() < 2:
        raise ValueError("样本表里只有一类样本，无法做二分类")
    get_logger().info("队列 %d 例（阳性 %d / 阴性 %d）", len(frame),
                      int((frame.label == 1).sum()), int((frame.label == 0).sum()))
    return frame


# Matrix paths
def _candidates(matrix_dir, channel, tag):
    """按优先级列出可能的矩阵路径。"""
    if channel in ("depth", "meth"):
        return [
            os.path.join(matrix_dir, "%s.%s.txt" % (channel, tag)),
            os.path.join(matrix_dir, "region_%s_merge" % channel,
                         "%s.%s.txt" % (channel, tag)),
        ]
    return [
        os.path.join(matrix_dir, "mHapTk", "03.summary_stat", "%s.%s.tsv" % (tag, channel)),
        os.path.join(matrix_dir, "mHapTk", "03.summary_stat", "%s.%s.tsv" % (channel, tag)),
    ]


def resolve_matrix(matrix_dir, channel, tag):
    # try the requested tag, then common fallbacks
    tags = [tag] + [t for t in ("CGnum_15-25_nonNA_1", "CGnum_15-25") if t != tag]
    tried = []
    for one in tags:
        for path in _candidates(matrix_dir, channel, one):
            tried.append(path)
            if os.path.exists(path):
                return path
    raise FileNotFoundError(
        "%s 的 %s 矩阵找不到；试过：%s" % (matrix_dir, channel, "\n  ".join(tried)))


def read_channel(path):
    table = pd.read_csv(path, sep="\t")
    if "region" not in table.columns:
        raise ValueError("%s 缺 region 列" % path)
    drop = [c for c in ("chrom", "start", "end", "CG_num", "chr") if c in table.columns]
    return table.drop(columns=drop).set_index("region").apply(pd.to_numeric, errors="coerce")


def load_channels(cfg, matrix_dir=None, tag=None):
    """读四个通道，返回 {channel: DataFrame(region × sample)}。"""
    matrix_dir = matrix_dir or cfgmod.resolve(
        cfgmod.get(cfg, "model.matrix_dir") or
        os.path.join(cfgmod.get(cfg, "project.outdir", "results"), "features"))
    tag = tag or cfgmod.get(cfg, "model.filter_mode") or \
        cfgmod.get(cfg, "features.tag", "CGnum_15-25")
    channels = list(cfgmod.get(cfg, "features.channels",
                                ["depth", "meth", "Entropy", "MBS"]))
    mats = {}
    for channel in channels:
        path = resolve_matrix(matrix_dir, channel, tag)
        mats[channel] = read_channel(path)
        get_logger().info("通道 %-8s %s", channel, path)
    return mats


# Tensor
def stack_channels(mats, samples, channels, h_size, w_size, fit_mode="crop",
                   permute_seed=None):
    """四通道堆成 (N,C,H,W)；permute_seed 非空时先打乱区域顺序（置换对照）。"""
    blocks = []
    for name in channels:
        mat = mats[name]
        missing = [s for s in samples if s not in mat.columns]
        if missing:
            raise ValueError("%s 矩阵缺 %d 个样本，例如 %s" % (name, len(missing), missing[:3]))
        blocks.append(np.nan_to_num(mat[samples].to_numpy(dtype="float32").T, nan=0.0))
    n_sample, n_region = blocks[0].shape
    if permute_seed is not None:
        rng = np.random.RandomState(int(permute_seed))
        order = rng.permutation(n_region)
        blocks = [b[:, order] for b in blocks]
    target = h_size * w_size
    if fit_mode == "crop":
        if n_region < target:
            raise ValueError("区域数 %d < %d；改小 h/w 或用 pad" % (n_region, target))
        arrays = [b[:, :target] for b in blocks]
    elif fit_mode == "pad":
        if n_region > target:
            raise ValueError("区域数 %d > %d；改用 crop" % (n_region, target))
        arrays = [np.pad(b, ((0, 0), (0, target - n_region))) for b in blocks]
    else:
        lin = np.linspace(0, n_region - 1, target)
        index = np.arange(n_region)
        arrays = [np.interp(lin, index, b) for b in blocks]
    return np.stack(arrays, axis=1).reshape(n_sample, len(channels), h_size, w_size)


def standardize_by_channel(X_train, others):
    """按通道标准化；均值/方差只来自训练集。"""
    mean = X_train.mean(axis=(0, 2, 3), keepdims=True)
    std = X_train.std(axis=(0, 2, 3), keepdims=True)
    std[std < 1e-6] = 1.0
    out = [(X_train - mean) / std]
    for x in others:
        out.append(None if x is None else (x - mean) / std)
    return out


def kfold_by_label(labels, k, seed):
    """Stratified k-fold split by label."""
    rng = np.random.RandomState(seed)
    labels = np.asarray(labels).astype(int)
    folds_of = {}
    for label in np.unique(labels):
        index = np.where(labels == label)[0]
        rng.shuffle(index)
        folds_of[label] = np.array_split(index, k)
    out = []
    for f in range(k):
        valid = np.concatenate([folds_of[label][f] for label in folds_of])
        train = np.concatenate(
            [folds_of[label][i] for label in folds_of for i in range(k) if i != f])
        out.append((np.sort(train), np.sort(valid)))
    return out


def build(cfg, matrix_dir=None, permute_seed=None):
    """一次把 manifest / 矩阵 / 张量 / 标签准备好。"""
    manifest = load_manifest(cfg)
    mats = load_channels(cfg, matrix_dir)
    X = stack_channels(
        mats, list(manifest["sample"]), list(cfgmod.get(cfg, "features.channels",
                                                     ["depth", "meth", "Entropy", "MBS"])),
        int(cfgmod.get(cfg, "model.h_size", 200)),
        int(cfgmod.get(cfg, "model.w_size", 200)),
        cfgmod.get(cfg, "model.fit_mode", "crop"),
        permute_seed=permute_seed)
    return manifest, X, mats
