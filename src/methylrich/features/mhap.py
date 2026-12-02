# -*- coding: UTF-8 -*-
"""Native mHap metrics for cross-checking. Production runs use the official mHapTk command."""
import gzip
import math
import os

import numpy as np

from ..log import get_logger


# CpG annotation
def load_cpg_positions(cpg_bed):
    """读 CpG 注释 → {chrom: np.array(位置)}；只留 chr1..chr22。"""
    positions = {}
    with gzip.open(cpg_bed, "rt") as handle:
        for line in handle:
            parts = line.split("\t", 3)
            if len(parts) < 2:
                continue
            chrom = parts[0]
            if not chrom.startswith("chr") or chrom in ("chrX", "chrY", "chrM") or "_" in chrom:
                continue
            positions.setdefault(chrom, []).append(int(parts[1]))
    return {c: np.asarray(sorted(v), dtype=np.int64) for c, v in positions.items()}


# Read-level records
def iter_mhap_records(path):
    """流式读 mHap 文件（.gz 或纯文本）。"""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            hap = parts[3]
            if not hap or set(hap) - {"0", "1"}:
                continue
            try:
                start, end = int(parts[1]), int(parts[2])
            except ValueError:
                continue
            count = int(parts[4]) if len(parts) > 4 and parts[4].isdigit() else 1
            yield parts[0], start, end, hap, count


def bam_to_mhap(bam_path, cpg_positions, out_path, min_mapq=0):
    """Convert a BAM to mHap records using XM/XR tags."""
    import pysam

    total = written = 0
    with pysam.AlignmentFile(bam_path, "rb") as bam, gzip.open(out_path, "wt",
                                                               compresslevel=4) as out:
        for read in bam:
            if read.is_unmapped or read.is_secondary or read.is_supplementary:
                continue
            if read.mapping_quality < min_mapq:
                continue
            try:
                xm = read.get_tag("XM")
                strand = read.get_tag("XR")
            except KeyError:
                continue
            total += 1
            chrom = read.reference_name
            pos_arr = cpg_positions.get(chrom)
            if pos_arr is None:
                continue
            cps = []
            ref_pos = read.reference_start
            query_pos = 0
            for op, length in read.cigartuples:
                if op == 0:  # M
                    lo = np.searchsorted(pos_arr, ref_pos, side="left")
                    hi = np.searchsorted(pos_arr, ref_pos + length, side="left")
                    for p in pos_arr[lo:hi]:
                        q = query_pos + int(p) - ref_pos
                        if q < len(xm):
                            cps.append((int(p), xm[q]))
                    ref_pos += length
                    query_pos += length
                elif op == 1:  # I
                    query_pos += length
                elif op == 2 or op == 3:  # D/N
                    ref_pos += length
                elif op == 4:  # S
                    query_pos += length
            if not cps:
                continue
            if strand == "GA":  # reverse strand
                cps = cps[::-1]
            # Z=methylated, z=unmethylated; other contexts are skipped
            hap = "".join({"Z": "1", "z": "0"}.get(c, ".") for _, c in cps)
            hap = hap.replace(".", "")
            if not hap:
                continue
            out.write("%s\t%d\t%d\t%s\t1\t%s\n" % (
                chrom, read.reference_start, read.reference_end, hap, strand))
            written += 1
    get_logger().info("bam→mHap：%s 读入 %d，写出 %d", os.path.basename(bam_path),
                      total, written)
    return out_path


# Region statistics
def _windows_by_chrom(regions):
    """{chrom: [(start, end, region)]}，按 start 排序。"""
    table = {}
    for chrom, start, end, region in regions:
        table.setdefault(chrom, []).append((int(start), int(end), region))
    for chrom in table:
        table[chrom].sort()
    return table


def stats_from_mhap(mhap_path, regions, cpg_positions, k=4, mbs_cut=4):
    """Return per-region mHap statistics."""
    windows = _windows_by_chrom(regions)
    acc = {}
    for chrom, items in windows.items():
        for _start, _end, region in items:
            acc[region] = {"nReads": 0, "tBase": 0, "mBase": 0,
                           "K": 0, "nDR": 0, "nMR": 0,
                           "mbs_sum": 0.0, "mbs_n": 0, "kmer": {}}
    starts = {c: np.asarray([w[0] for w in v]) for c, v in windows.items()}

    for chrom, start, end, hap, count in iter_mhap_records(mhap_path):
        if chrom not in windows:
            continue
        pos_arr = cpg_positions.get(chrom)
        if pos_arr is None:
            continue
        lo = np.searchsorted(pos_arr, start, side="left")
        hi = np.searchsorted(pos_arr, end, side="left")
        covered = pos_arr[lo:hi]
        if len(covered) != len(hap):
            continue  # skip malformed records
        idx = np.searchsorted(starts[chrom], covered, side="right") - 1
        per_window = {}
        for j, wi in enumerate(idx):
            if wi < 0:
                continue
            w_start, w_end, region = windows[chrom][wi]
            if w_start <= covered[j] < w_end:
                per_window.setdefault(region, []).append(hap[j])
        for region, chars in per_window.items():
            cell = acc[region]
            seq = "".join(chars)
            cell["nReads"] += count
            cell["tBase"] += len(seq) * count
            cell["mBase"] += seq.count("1") * count
            if len(seq) >= k:
                cell["K"] += count
                if "1" in seq:
                    cell["nMR"] += count
                if "0" in seq:
                    cell["nDR"] += count
                for i in range(len(seq) - k + 1):
                    kmer = seq[i:i + k]
                    cell["kmer"][kmer] = cell["kmer"].get(kmer, 0) + count
            if len(seq) >= mbs_cut:
                blocks = seq.split("0")
                cell["mbs_sum"] += sum(len(b) ** 2 for b in blocks) / (len(seq) ** 2) * count
                cell["mbs_n"] += count

    out = {}
    for region, cell in acc.items():
        if cell["nReads"] == 0:
            out[region] = {"nReads": 0, "MM": None, "PDR": None, "CHALM": None,
                           "MBS": None, "Entropy": None}
            continue
        entropy = None
        if cell["kmer"]:
            total = sum(cell["kmer"].values())
            h = -sum((v / total) * math.log2(v / total) for v in cell["kmer"].values())
            entropy = h / k
        out[region] = {
            "nReads": cell["nReads"],
            "MM": cell["mBase"] / cell["tBase"] if cell["tBase"] else None,
            "PDR": cell["nDR"] / cell["K"] if cell["K"] else None,
            "CHALM": cell["nMR"] / cell["K"] if cell["K"] else None,
            "MBS": cell["mbs_sum"] / cell["mbs_n"] if cell["mbs_n"] else None,
            "Entropy": entropy,
        }
    return out


def build_mhap_matrix(stats, samples, outdir, tag="CGnum_15-25", channels=("Entropy", "MBS")):
    """把多样本统计结果拼成通道矩阵（region 列 + 各样本列）。"""
    import pandas as pd
    os.makedirs(outdir, exist_ok=True)
    paths = {}
    for channel in channels:
        data = {}
        for sample in samples:
            data[sample] = {r: v[channel] for r, v in stats[sample].items()}
        table = pd.DataFrame(data)
        table.index.name = "region"
        path = os.path.join(outdir, "%s.%s.tsv" % (tag, channel))
        table.to_csv(path, sep="\t", float_format="%.6g")
        paths[channel] = path
    return paths
