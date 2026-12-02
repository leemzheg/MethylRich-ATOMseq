# -*- coding: UTF-8 -*-
"""Methylation calling and 300-bp window depth/methylation tables."""
import gzip
import os
import subprocess

from .. import config as cfgmod
from ..log import get_logger
from ..shell import is_done, mark_done, marker_path, run_stage, which_or_die

_SKIP_CHROM = ("chrX", "chrY", "chrM")


def _filter_and_sort(cov_gz, out_gz, sort_bin="sort", gzip_bin="gzip"):
    """Filter and sort Bismark coverage records into a gzip file."""
    env = dict(os.environ, LC_ALL="C")
    tmp = out_gz + ".plain"
    sorter = None
    with open(tmp, "w") as sink:
        sorter = subprocess.Popen([sort_bin, "-k1,1V", "-k2,2n", "-S", "2G"],
                                  stdin=subprocess.PIPE, stdout=sink, env=env, text=True)
        with gzip.open(cov_gz, "rt") as src:
            for line in src:
                parts = line.split("\t")
                if len(parts) < 6 or not parts[0].startswith("chr"):
                    continue
                if "_" in parts[0] or parts[0] in _SKIP_CHROM:
                    continue
                sorter.stdin.write(line)
        sorter.stdin.close()
        if sorter.wait() != 0:
            raise RuntimeError("排序失败：%s" % cov_gz)
    with open(out_gz, "wb") as out_handle:
        proc = subprocess.Popen([gzip_bin, "-c", tmp], stdout=out_handle)
        if proc.wait() != 0:
            raise RuntimeError("压缩失败：%s" % tmp)
    os.remove(tmp)


def _collapse_cpg(cov_sorted_gz, out_gz, min_depth, cpg_bed, genome_file, bedtools,
                  decimals=2):
    """bedtools map 把每个 CpG 的两条链合并成 (甲基化, 未甲基化)，深度不足的丢掉。"""
    with gzip.open(out_gz, "wt", compresslevel=4) as sink:
        mapper = subprocess.Popen(
            [bedtools, "map", "-a", cpg_bed, "-b", cov_sorted_gz, "-c", "5,6",
             "-g", genome_file, "-sorted"],
            stdout=subprocess.PIPE, text=True,
        )
        for line in mapper.stdout:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5 or "." in parts[3] or "." in parts[4]:
                continue
            meth, unmeth = float(parts[3]), float(parts[4])
            depth = meth + unmeth
            if depth < min_depth:
                continue
            rate = meth / depth * 100.0
            # two decimals by default; configurable via features.cpg_rate_decimals
            fmt = "%s\t%s\t%s\t%." + str(decimals) + "f\t%d\t%d\n"
            sink.write(fmt % (parts[0], parts[1], parts[2], rate,
                              int(meth), int(unmeth)))
        if mapper.wait() != 0:
            raise RuntimeError("CpG 合并失败")


def _window_mean(bedtools, window_bed, cov_gz, out_txt, genome_file):
    with open(out_txt, "w") as sink:
        proc = subprocess.Popen(
            [bedtools, "map", "-a", window_bed, "-b", cov_gz,
             "-c", "4", "-o", "mean", "-g", genome_file],
            stdout=sink, stderr=subprocess.PIPE, text=True)
        _, err = proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError("窗口甲基化失败：%s" % (err[-500:] if err else ""))


def _window_depth(bedtools, window_bed, bam, out_txt, genome_file):
    with open(out_txt, "w") as sink:
        proc = subprocess.Popen(
            [bedtools, "coverage", "-a", window_bed, "-b", bam, "-mean",
             "-sorted", "-g", genome_file],
            stdout=sink, stderr=subprocess.PIPE, text=True)
        _, err = proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError("窗口深度失败：%s" % (err[-500:] if err else ""))


def run(cfg, pool, sample, dedup_bam, outdir, log_dir, windows_dir):
    """跑甲基化调用 + 窗口 meth/depth。windows_dir 下放 region_meth/ 与 region_depth/。"""
    logger = get_logger()
    bedtools = which_or_die(cfgmod.get(cfg, "tools.bedtools", "bedtools"))
    extractor = which_or_die(cfgmod.get(cfg, "tools.bismark_methylation_extractor",
                                       "bismark_methylation_extractor"))
    window_bed = cfgmod.resolve(cfgmod.get(cfg, "reference.window_bed"))
    genome_file = cfgmod.resolve(cfgmod.get(cfg, "reference.genome_file"))
    cpg_bed = cfgmod.resolve(cfgmod.get(cfg, "reference.cpg_bed"))
    min_depth = int(cfgmod.get(cfg, "features.min_cpg_depth", 5))

    meth_txt = os.path.join(windows_dir, "region_meth", sample + ".300bp_meth.txt")
    depth_txt = os.path.join(windows_dir, "region_depth", sample + ".300bp_depth.txt")
    if is_done(log_dir, "windows", meth_txt, depth_txt):
        logger.info("   窗口结果已存在，跳过 %s", sample)
        return {"meth_txt": meth_txt, "depth_txt": depth_txt}

    # 1) methylation extraction
    res = cfgmod.stage_resources(cfg, "calmeth")
    res["retries"] = cfgmod.get(cfg, "resources.oom_retries", 2)
    args = list(cfgmod.get(cfg, "ngs.bismark.extractor_args",
                           ["--single-end", "--comprehensive", "--bedGraph",
                            "--gzip", "--multicore"]) or [])

    def build(threads):
        return ([extractor] + args + ["--multicore", str(max(1, threads // 2)),
                                      "-o", outdir, dedup_bam])

    cov_guess = dedup_bam.replace(".bam", ".bismark.cov.gz")
    if is_done(log_dir, "calmeth", cov_guess):
        logger.info("   bismark 结果已存在，跳过提取 %s", sample)
    else:
        run_stage(pool, "calmeth", sample, res, build, log_dir)
        mark_done(log_dir, "calmeth")

    # use the 6-column .bismark.cov.gz (columns 5,6), not the 4-column bedGraph
    cov_path = dedup_bam.replace(".bam", ".bismark.cov.gz")
    if not os.path.exists(cov_path):
        cands = [f for f in os.listdir(outdir) if f.endswith(".bismark.cov.gz")]
        if not cands:
            raise FileNotFoundError("没找到 bismark cov 文件：%s" % outdir)
        cov_path = os.path.join(outdir, sorted(cands)[0])

    # 2) filter/sort, collapse CpGs, window statistics
    cov_res = cfgmod.stage_resources(cfg, "coverage")
    cov_sorted = os.path.join(outdir, sample + ".cov.sorted.gz")
    cpg_cov = os.path.join(outdir, sample + ".5x_CpG.cov.gz")
    os.makedirs(os.path.join(windows_dir, "region_meth"), exist_ok=True)
    os.makedirs(os.path.join(windows_dir, "region_depth"), exist_ok=True)
    with pool.acquire("%s:coverage" % sample, cov_res["threads"], cov_res["mem_gb"]):
        logger.info("▶ 窗口统计 %s", sample)
        _filter_and_sort(cov_path, cov_sorted)
        _collapse_cpg(cov_sorted, cpg_cov, min_depth, cpg_bed, genome_file, bedtools,
                      decimals=int(cfgmod.get(cfg, "features.cpg_rate_decimals", 2)))
        _window_mean(bedtools, window_bed, cpg_cov, meth_txt, genome_file)
        if os.path.getsize(meth_txt) == 0:
            raise RuntimeError("窗口甲基化输出为空：检查 %s" % cpg_cov)
        _window_depth(bedtools, window_bed, dedup_bam, depth_txt, genome_file)
        # remove large intermediates unless keep_intermediate is set
        if not cfgmod.get(cfg, "features.keep_intermediate", False):
            for path in (cov_sorted, cpg_cov, cov_path):
                try:
                    os.remove(path)
                except OSError:
                    pass
            try:
                os.remove(marker_path(log_dir, "calmeth"))
            except OSError:
                pass
        else:
            logger.info("   保留中间文件：%s", outdir)
    mark_done(log_dir, "windows")
    logger.info("✔ 窗口统计 %s", sample)
    return {"meth_txt": meth_txt, "depth_txt": depth_txt}
