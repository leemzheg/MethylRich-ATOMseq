# -*- coding: UTF-8 -*-
"""Build region x sample depth and methylation matrices from 300-bp window tables."""
import os
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from .. import config as cfgmod
from .. import io as bio
from ..log import get_logger


def build_region_bed(cfg, out_path=None, keep_regions=None):
    """从全窗口 BED 里截出 CG 数在区间内的区域（保持基因组顺序）。"""
    window_bed = cfgmod.resolve(cfgmod.get(cfg, "reference.window_bed"))
    lo = int(cfgmod.get(cfg, "features.cg_min", 15))
    hi = int(cfgmod.get(cfg, "features.cg_max", 25))
    out_path = out_path or cfgmod.resolve(cfgmod.get(cfg, "reference.region_bed"))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    kept = 0
    with open(window_bed) as src, open(out_path, "w") as dst:
        for line in src:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5:
                continue
            try:
                cg = int(parts[4])
            except ValueError:
                continue
            if lo <= cg <= hi and (keep_regions is None or parts[3] in keep_regions):
                dst.write(line if line.endswith("\n") else line + "\n")
                kept += 1
    get_logger().info("区域子集：CG %d-%d，共 %d 个窗口 → %s", lo, hi, kept, out_path)
    return out_path


def _scan_sample(task):
    """Read one sample's depth and methylation window tables."""
    sample, windows_dir, keep, scale = task
    depth_total = 0.0
    depth = {}
    keep_b = {k.encode() for k in keep}
    with open(os.path.join(windows_dir, "region_depth",
                           sample + ".300bp_depth.txt"), "rb", buffering=8 << 20) as handle:
        for line in handle:
            parts = line.rstrip(b"\n").split(b"\t")
            if len(parts) < 6:
                continue
            raw = parts[5]
            if raw in (b".", b"", b"NA"):
                continue
            try:
                val = float(raw)
            except ValueError:
                continue
            depth_total += val
            region = parts[3]
            if region in keep_b:
                depth[region.decode()] = val

    meth = {}
    with open(os.path.join(windows_dir, "region_meth",
                           sample + ".300bp_meth.txt"), "rb", buffering=8 << 20) as handle:
        for line in handle:
            parts = line.rstrip(b"\n").split(b"\t")
            if len(parts) < 6:
                continue
            region = parts[3]
            if region not in keep_b:
                continue
            raw = parts[5]
            if raw in (b".", b"", b"NA"):
                continue
            try:
                meth[region.decode()] = float(raw)
            except ValueError:
                continue

    if depth_total > 0:
        depth = {r: v * scale / depth_total for r, v in depth.items()}
    meth = {r: v / 100.0 for r, v in meth.items()}
    return sample, depth, meth


def _assemble(columns, regions, out_path, samples):
    table = pd.DataFrame(columns).reindex(regions["region"].values)
    table = table.loc[table.notna().any(axis=1)]
    out = regions.set_index("region").loc[table.index, ["chrom", "start", "end", "CG_num"]]
    out = out.join(table[samples])
    out.index.name = "region"
    bio.write_matrix(out, out_path)
    return out_path, len(table)


def build_matrices(cfg, windows_dir, samples, outdir, jobs=None):
    """一次跑完 depth + meth 矩阵；返回两个路径。"""
    logger = get_logger()
    os.makedirs(outdir, exist_ok=True)
    region_bed = cfgmod.resolve(cfgmod.get(cfg, "reference.region_bed"))
    if not os.path.exists(region_bed):
        region_bed = build_region_bed(cfg, region_bed)
    regions = bio.read_regions(region_bed)
    keep = set(regions["region"])
    window_size = float(cfgmod.get(cfg, "features.window_size", 300))
    scale = 4.0 * 1e6 * 1000.0 / window_size

    jobs = jobs or min(8, (os.cpu_count() or 4))
    logger.info("矩阵构建：%d 样本 × %d 区域，%d 进程", len(samples), len(keep), jobs)
    tasks = [(s, windows_dir, keep, scale) for s in samples]
    depth_cols, meth_cols = {}, {}
    if jobs > 1 and len(samples) > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            for i, (sample, depth, meth) in enumerate(pool.map(_scan_sample, tasks), 1):
                depth_cols[sample], meth_cols[sample] = depth, meth
                if i % 20 == 0 or i == len(samples):
                    logger.info("  已处理 %d/%d", i, len(samples))
    else:
        for i, task in enumerate(tasks, 1):
            sample, depth, meth = _scan_sample(task)
            depth_cols[sample], meth_cols[sample] = depth, meth
            if i % 20 == 0:
                logger.info("  已处理 %d/%d", i, len(samples))

    tag = "CGnum_%d-%d" % (cfgmod.get(cfg, "features.cg_min", 15),
                           cfgmod.get(cfg, "features.cg_max", 25))
    meth_table = pd.DataFrame(meth_cols).reindex(regions["region"].values)
    meth_table = meth_table.loc[meth_table.notna().any(axis=1)]
    keep_final = list(meth_table.index)
    regions_used = regions.loc[regions["region"].isin(keep_final)]
    depth_path = os.path.join(outdir, "depth.%s.txt" % tag)
    meth_path = os.path.join(outdir, "meth.%s.txt" % tag)
    _assemble(depth_cols, regions_used, depth_path, list(samples))
    _assemble(meth_cols, regions_used, meth_path, list(samples))
    logger.info("矩阵完成：%d 区域；depth=%s；meth=%s", len(keep_final),
                depth_path, meth_path)
    return {"depth": depth_path, "meth": meth_path}


def build_all(cfg, windows_dir, samples, outdir, jobs=None):
    return build_matrices(cfg, windows_dir, samples, outdir, jobs=jobs)
