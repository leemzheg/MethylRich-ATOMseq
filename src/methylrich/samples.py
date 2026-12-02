# -*- coding: UTF-8 -*-
"""Sample sheet loading and FASTQ discovery."""
import csv
import os
from typing import Dict, List

from . import config as cfgmod
from .log import get_logger


def load_sheet(cfg) -> List[Dict]:
    path = cfgmod.resolve(cfgmod.get(cfg, "input.sample_sheet"))
    sample_col = cfgmod.get(cfg, "input.sample_col", "sample")
    label_col = cfgmod.get(cfg, "input.label_col", "标签")
    stage_col = cfgmod.get(cfg, "input.stage_col", "stage")

    rows = []
    with open(path, encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if sample_col not in (reader.fieldnames or []):
            raise ValueError("样本表没有列 %r，现有列：%s" % (sample_col, reader.fieldnames))
        for row in reader:
            name = (row.get(sample_col) or "").strip()
            if not name:
                continue
            rows.append({
                "sample": name,
                "label": (row.get(label_col) or "").strip(),
                "stage": (row.get(stage_col) or "").strip() if stage_col else "",
                "_row": row,
            })
    _apply_stage_sheet(cfg, rows)
    return rows


def _apply_stage_sheet(cfg, rows: List[Dict]):
    """Override stage values from an optional stage sheet, matched by sample."""
    path = cfgmod.get(cfg, "input.stage_sheet")
    if not path:
        return
    path = cfgmod.resolve(path)
    if not os.path.exists(path):
        get_logger().warning("分期表不存在，沿用主表分期：%s", path)
        return
    column = cfgmod.get(cfg, "input.stage_col", "stage_fixed")
    with open(path, encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if column not in (reader.fieldnames or []):
            get_logger().warning("分期表没有列 %r，沿用主表分期", column)
            return
        fixed = {(row.get("sample") or "").strip(): (row.get(column) or "").strip()
                 for row in reader}
    for row in rows:
        if row["sample"] in fixed and fixed[row["sample"]]:
            row["stage"] = fixed[row["sample"]]


def attach_fastq(cfg, rows: List[Dict]) -> List[Dict]:
    """给每个样本挂上 fq 路径；找不到的标 present=False 并计数。"""
    dirs = [cfgmod.resolve(d) for d in (cfgmod.get(cfg, "input.fastq_dirs") or [])]
    r1s = cfgmod.get(cfg, "input.r1_suffix", "_1.fq.gz")
    r2s = cfgmod.get(cfg, "input.r2_suffix", "_2.fq.gz")
    logger = get_logger()
    missing = 0
    for row in rows:
        row["fq1"] = row["fq2"] = ""
        for base in dirs:
            one = os.path.join(base, row["sample"] + r1s)
            two = os.path.join(base, row["sample"] + r2s)
            if os.path.exists(one) and os.path.exists(two):
                row["fq1"], row["fq2"] = one, two
                break
        row["present"] = bool(row["fq1"])
        if not row["present"]:
            missing += 1
    if missing:
        logger.warning("有 %d 个样本的 fq 不存在（断链/已清理），跳过", missing)
    return rows


def select(rows: List[Dict], names: List[str] = None, limit: int = 0,
           require_fastq: bool = True) -> List[Dict]:
    if names:
        wanted = set(names)
        rows = [r for r in rows if r["sample"] in wanted]
        got = {r["sample"] for r in rows}
        absent = wanted - got
        if absent:
            raise SystemExit("样本表里没有这些样本：%s" % ",".join(sorted(absent)))
    if require_fastq:
        rows = [r for r in rows if r.get("present")]
    if limit:
        rows = rows[:limit]
    return rows


def label_mask(rows, cfg):
    """按 config 的正负标签把样本分成 case/control；其它返回 None。"""
    pos = {x.strip().lower() for x in (cfgmod.get(cfg, "input.positive_labels") or [])}
    neg = {x.strip().lower() for x in (cfgmod.get(cfg, "input.negative_labels") or [])}
    out = []
    for row in rows:
        label = (row["label"] or "").strip().lower()
        if label in pos:
            out.append(1)
        elif label in neg:
            out.append(0)
        else:
            out.append(None)
    return out
