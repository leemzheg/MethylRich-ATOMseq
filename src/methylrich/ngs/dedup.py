# -*- coding: UTF-8 -*-
"""Sort, deduplicate with UMI barcodes, and index BAM files."""
import os

from .. import config as cfgmod
from ..log import get_logger
from ..shell import is_done, mark_done, run_stage, which_or_die


def _sort_index(pool, sample, samtools, bam, out_bam, log_dir, label, res):
    run_stage(pool, label, sample, res,
              lambda threads: [samtools, "sort", "-@", str(threads), "-m", "1G",
                               "-o", out_bam, bam],
              log_dir)
    # index is cheap: request 1 thread / 1 GB separately
    run_stage(pool, label + "_index", sample, dict(res, threads=1, mem_gb=1),
              lambda _t: [samtools, "index", out_bam], log_dir)


def run(cfg, pool, sample, in_bam, outdir, log_dir):
    logger = get_logger()
    os.makedirs(outdir, exist_ok=True)
    samtools = which_or_die(cfgmod.get(cfg, "tools.samtools", "samtools"))
    sorted_bam = os.path.join(outdir, sample + ".hisat-3n.sorted.bam")
    dedup_bam = os.path.join(outdir, sample + ".deduplicated.bam")
    dedup_sorted = os.path.join(outdir, sample + ".deduplicated.sorted.bam")

    # resume: skip if the deduplicated BAM already exists
    if is_done(log_dir, "dedup", dedup_sorted):
        logger.info("   去重结果已存在，跳过 %s", sample)
        return {"dedup_bam": dedup_sorted,
                "dedup_report": os.path.join(outdir, sample + ".deduplication_report.txt")}

    sort_res = cfgmod.stage_resources(cfg, "sort")
    sort_res["retries"] = cfgmod.get(cfg, "resources.oom_retries", 2)
    _sort_index(pool, sample, samtools, in_bam, sorted_bam, log_dir, "sort", sort_res)

    dedup_res = cfgmod.stage_resources(cfg, "dedup")
    dedup_res["retries"] = cfgmod.get(cfg, "resources.oom_retries", 2)
    dedup_bin = which_or_die(cfgmod.get(cfg, "tools.deduplicate_bismark",
                                        "deduplicate_bismark"))
    args = list(cfgmod.get(cfg, "ngs.bismark.dedup_args", ["--bam"]) or [])

    def build(_threads):
        return ([dedup_bin, "--single", "--barcode"] + args
                + [sorted_bam, "-o", sample, "--output_dir", outdir])

    run_stage(pool, "dedup", sample, dedup_res, build, log_dir)
    _sort_index(pool, sample, samtools, dedup_bam, dedup_sorted, log_dir,
                "dedup_sort", sort_res)
    mark_done(log_dir, "dedup")
    logger.info("✔ 去重 %s", sample)
    return {"dedup_bam": dedup_sorted,
            "dedup_report": os.path.join(outdir, sample + ".deduplication_report.txt")}
