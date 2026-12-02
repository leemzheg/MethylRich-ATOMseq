# -*- coding: UTF-8 -*-
"""Adapter trimming, PE merging and UMI tagging with fastp."""
import os

from .. import config as cfgmod
from ..shell import is_done, mark_done, run_stage, which_or_die


def read_num(data_gb: float) -> int:
    if not data_gb:
        return 0
    return int(data_gb * 1e9 / (2 * 150) + 1)


def build_cmd(cfg, fq1, fq2, outdir, sample, threads):
    p = cfgmod.get(cfg, "ngs.fastp", {}) or {}
    fastp = which_or_die(cfgmod.get(cfg, "tools.fastp", "fastp"))
    prefix = os.path.join(outdir, sample)
    cmd = [
        fastp,
        "-i", fq1, "-I", fq2,
        "-o", prefix + "_CleanReads_1.fq.gz",
        "-O", prefix + "_CleanReads_2.fq.gz",
        "-m", "--merged_out", prefix + "_Merge.fq.gz",
        "--reads_to_process", str(read_num(cfgmod.get(cfg, "ngs.data_gb", 0))),
        "--correction", "--fix_mgi_id", "--cut_tail",
        "--overlap_len_require", str(p.get("overlap_len_require", 10)),
        "--umi", "--umi_loc", "per_read", "--umi_len", str(p.get("umi_len", 10)),
        "--adapter_sequence", p.get("adapter_r1", ""),
        "--adapter_sequence_r2", p.get("adapter_r2", ""),
        "-q", str(p.get("qualified_quality", 15)),
        "-u", str(p.get("unqualified_percent", 40)),
        "-w", str(threads),
        "-n", str(p.get("n_base_limit", 5)),
        "-l", str(p.get("length_required", 30)),
        "-j", prefix + "_fastp.json",
        "-h", prefix + "_fastp.html",
    ]
    return cmd


def run(cfg, pool, sample, fq1, fq2, outdir, log_dir):
    os.makedirs(outdir, exist_ok=True)
    merged = os.path.join(outdir, sample + "_Merge.fq.gz")
    if is_done(log_dir, "fastp", merged):
        from ..log import get_logger
        get_logger().info("   fastp 已存在，跳过 %s", sample)
        return {"merged": merged,
                "json": os.path.join(outdir, sample + "_fastp.json")}
    res = cfgmod.stage_resources(cfg, "fastp")
    res["retries"] = cfgmod.get(cfg, "resources.oom_retries", 2)
    run_stage(pool, "fastp", sample, res,
              lambda threads: build_cmd(cfg, fq1, fq2, outdir, sample, threads),
              log_dir)
    mark_done(log_dir, "fastp")
    return {
        "merged": os.path.join(outdir, sample + "_Merge.fq.gz"),
        "json": os.path.join(outdir, sample + "_fastp.json"),
    }
