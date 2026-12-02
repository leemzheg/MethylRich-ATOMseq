# -*- coding: UTF-8 -*-
"""Assemble depth, meth, Entropy and MBS matrices from window tables and mHap files."""
import os
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from .. import config as cfgmod
from .. import io as bio
from ..log import get_logger
from . import matrix, mhap


# Paths
def _run_bam(cfg, sample):
    """NGS 跑完后的去重 bam。"""
    return os.path.join(cfgmod.resolve(cfgmod.get(cfg, "project.outdir", "results")),
                        "ngs", sample, "03.align", sample + ".deduplicated.sorted.bam")


def _find_mhap(cfg, sample, mhap_dir=""):
    """Look for an existing mHap file next to the run or in a supplied directory."""
    if mhap_dir:
        candidate = os.path.join(mhap_dir, sample + ".custom.mhap.gz")
        if os.path.exists(candidate):
            return candidate
    default = os.path.join(cfgmod.resolve(cfgmod.get(cfg, "project.outdir", "results")),
                           "mHapTk", "01.bamTomHap", sample + ".custom.mhap.gz")
    return default if os.path.exists(default) else ""


# mHap
def ensure_mhap(cfg, sample, mhap_dir="", log_dir=None):
    """返回样本的 .custom.mhap.gz；没有就从去重 bam 现做。"""
    path = _find_mhap(cfg, sample, mhap_dir)
    if path:
        return path
    bam = _run_bam(cfg, sample)
    if not os.path.exists(bam):
        raise FileNotFoundError("既没有 mHap，也没有去重 bam：%s" % bam)
    out = os.path.join(mhap_dir or os.path.join(
        cfgmod.resolve(cfgmod.get(cfg, "project.outdir", "results")), "mHapTk", "01.bamTomHap"),
        sample + ".custom.mhap.gz")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out) and os.path.getsize(out) > 0:
        return out
    cpg = mhap.load_cpg_positions(cfgmod.resolve(cfgmod.get(cfg, "reference.cpg_bed")))
    mhap.bam_to_mhap(bam, cpg, out,
                     min_mapq=int(cfgmod.get(cfg, "features.mhap.min_mapq", 0)))
    return out


def _region_key(frame):
    """统一成 region 列：官方输出是 chr/start/end，自研是 region 索引。"""
    if "region" in frame.columns:
        return frame["region"].astype(str)
    if {"chr", "start", "end"}.issubset(frame.columns):
        return (frame["chr"].astype(str) + ":" + frame["start"].astype(str)
                + "-" + frame["end"].astype(str))
    return frame.index.astype(str)


def stat_one(cfg, sample, mhap_path, out_tsv):
    """单个样本跑 mHapTk 官方统计；已有结果就跳过。"""
    if os.path.exists(out_tsv) and os.path.getsize(out_tsv) > 0:
        return out_tsv
    metrics = list(cfgmod.get(cfg, "features.mhap.metrics",
                              ["MM", "PDR", "CHALM", "MBS", "Entropy"]) or [])
    k = int(cfgmod.get(cfg, "features.mhap.kmer", 4))
    bed = cfgmod.resolve(cfgmod.get(cfg, "reference.region_bed"))
    cpg = cfgmod.resolve(cfgmod.get(cfg, "reference.cpg_bed"))
    prefix = cfgmod.get(cfg, "tools.mhaptk", "mhaptk")
    cmd = shlex.split(prefix) + [
        "stat", "--mhapPath", mhap_path, "--cpgPath", cpg,
        "--bedPath", bed, "--outputFile", out_tsv,
        "--metrics", *metrics, "--K", str(k),
    ]
    log_path = out_tsv + ".log"
    with open(log_path, "wb") as sink:
        proc = subprocess.run(cmd, stdout=sink, stderr=sink)
    if proc.returncode != 0:
        raise RuntimeError("mHapTk 失败：%s（见 %s）" % (sample, log_path))
    return out_tsv


def native_stats(cfg, sample, mhap_path):
    """Native implementation: cross-check only, not for production numbers."""
    cpg = mhap.load_cpg_positions(cfgmod.resolve(cfgmod.get(cfg, "reference.cpg_bed")))
    regions = bio.read_regions(cfgmod.resolve(cfgmod.get(cfg, "reference.region_bed")))
    regions = [(r["chrom"], int(r["start"]), int(r["end"]), r["region"])
               for r in regions.to_dict("records")]
    return mhap.stats_from_mhap(
        mhap_path, regions, cpg,
        k=int(cfgmod.get(cfg, "features.mhap.kmer", 4)),
        mbs_cut=int(cfgmod.get(cfg, "features.mhap.mbs_cut", 4)))


def merge_channels(per_sample, region_bed, outdir, tag, channels=("Entropy", "MBS")):
    """把逐样本统计表按区域顺序拼成矩阵（region + 样本列）。"""
    regions = bio.read_regions(region_bed)["region"].astype(str).tolist()
    order = {r: i for i, r in enumerate(regions)}
    os.makedirs(outdir, exist_ok=True)
    paths = {}
    for channel in channels:
        columns = {}
        for sample, table in per_sample.items():
            if channel in table.columns:
                columns[sample] = pd.to_numeric(table[channel], errors="coerce")
        mat = pd.DataFrame(columns)
        if mat.empty:
            continue
        mat.index = mat.index.astype(str)
        mat = mat.reindex([r for r in regions if r in mat.index])
        out = mat.copy()
        out.insert(0, "region", out.index)
        path = os.path.join(outdir, "%s.%s.tsv" % (tag, channel))
        out.to_csv(path, sep="\t", float_format="%.6g", index=False)
        paths[channel] = path
    return paths


def build_mhap(cfg, samples, outroot, mhap_dir="", jobs=4):
    """逐样本 mHap 统计 → Entropy/MBS 矩阵。"""
    logger = get_logger()
    method = str(cfgmod.get(cfg, "features.mhap.method", "official")).lower()
    stat_dir = os.path.join(outroot, "mHapTk", "02.mhap_stat")
    matrix_dir = os.path.join(outroot, "mHapTk", "03.summary_stat")
    os.makedirs(stat_dir, exist_ok=True)
    tag = cfgmod.get(cfg, "features.tag", "CGnum_15-25")
    per_sample = {}

    def one(sample):
        mhap_path = ensure_mhap(cfg, sample, mhap_dir)
        if method == "native":
            stats = native_stats(cfg, sample, mhap_path)
            frame = pd.DataFrame.from_dict(stats, orient="index")
            frame.index.name = "region"
        else:
            out_tsv = os.path.join(stat_dir, "%s.%s.tsv" % (sample, tag))
            stat_one(cfg, sample, mhap_path, out_tsv)
            frame = pd.read_csv(out_tsv, sep="\t")
            frame.columns = [str(c).lstrip("#") for c in frame.columns]
            frame.index = _region_key(frame)
        return sample, frame

    with ThreadPoolExecutor(max_workers=max(1, int(jobs))) as pool:
        futures = {pool.submit(one, s): s for s in samples}
        for i, future in enumerate(as_completed(futures), 1):
            sample = futures[future]
            try:
                name, frame = future.result()
                per_sample[name] = frame
            except Exception as exc:                       # noqa: BLE001
                logger.error("mHap 失败 %s：%s", sample, exc)
            if i % 10 == 0 or i == len(samples):
                logger.info("  mHap %d/%d", i, len(samples))

    if not per_sample:
        raise RuntimeError("没有任何样本完成 mHap 统计")
    paths = merge_channels(per_sample, cfgmod.resolve(cfgmod.get(cfg, "reference.region_bed")),
                           matrix_dir, tag)
    if not paths:
        raise RuntimeError("mHap 统计完成，但没有拼出 Entropy/MBS 矩阵（检查列名）")
    logger.info("mHap 通道：%s", paths)
    return paths


# Assembly
def build_all(cfg, windows_dir, samples, outdir, jobs=None, mhap_dir="",
              with_mhap=True):
    """四通道一次出齐；返回各通道路径。"""
    logger = get_logger()
    jobs = int(jobs or cfgmod.get(cfg, "features.jobs", 8))
    os.makedirs(outdir, exist_ok=True)
    depth_meth = matrix.build_matrices(cfg, windows_dir, samples, outdir, jobs=jobs)
    out = dict(depth_meth)
    if with_mhap:
        out.update(build_mhap(cfg, samples, os.path.dirname(outdir), mhap_dir=mhap_dir,
                              jobs=min(jobs, 8)))
    logger.info("四通道就绪：%s", ", ".join(sorted(out)))
    return out
