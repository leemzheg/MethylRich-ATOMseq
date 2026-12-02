# -*- coding: UTF-8 -*-
"""Streaming table I/O for window tables, matrices and region BED files."""
import gzip
import io as _io
import os
from typing import Dict, Iterable, Optional, Set

import pandas as pd


def open_text(path: str):
    """按扩展名决定是否 gzip；统一 utf-8。"""
    if path.endswith(".gz"):
        return _io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8")
    return open(path, encoding="utf-8")


def iter_window_values(path: str, keep: Optional[Set[str]] = None,
                       value_col: int = 5, region_col: int = 3):
    """Yield (region, value) from a window table without loading it into memory."""
    with open_text(path) as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) <= max(value_col, region_col):
                continue
            region = parts[region_col]
            if keep is not None and region not in keep:
                continue
            raw = parts[value_col]
            if raw in (".", "", "NA", "nan"):
                continue
            try:
                yield region, float(raw)
            except ValueError:
                continue


def window_column(path: str, keep: Set[str]) -> Dict[str, float]:
    """读一个样本的一列（region → value），内存只占命中区域。"""
    return dict(iter_window_values(path, keep))


def read_regions(bed_path: str) -> pd.DataFrame:
    """读区域 BED：chrom start end region CG_num（tab 分隔，无表头）。"""
    return pd.read_csv(bed_path, sep="\t", header=None, dtype={0: str},
                       names=["chrom", "start", "end", "region", "CG_num"])


def read_matrix(path: str) -> pd.DataFrame:
    """读通道矩阵（region 为索引）。"""
    table = pd.read_csv(path, sep="\t")
    if "region" not in table.columns:
        raise ValueError("%s 没有 region 列" % path)
    drop = [c for c in ("chrom", "start", "end", "CG_num") if c in table.columns]
    table = table.drop(columns=drop).set_index("region")
    return table.apply(pd.to_numeric, errors="coerce")


def write_matrix(table: pd.DataFrame, path: str):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    out = table.copy()
    out.index.name = "region"
    out.to_csv(path, sep="\t", float_format="%.6g")


def write_tsv(rows: Iterable[dict], path: str, columns: list):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    pd.DataFrame(list(rows), columns=columns).to_csv(path, sep="\t", index=False)
