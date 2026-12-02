# -*- coding: UTF-8 -*-
"""Normalize UMI-tagged FASTQ records."""
import os
import shlex
import subprocess

from .. import config as cfgmod
from ..log import get_logger
from ..shell import is_done, mark_done, run_stage


def process(in_path: str, out_path: str, compresslevel: int = 4, threads: int = 1):
    """Remove comments after the first read-name field, keeping four-line records."""
    tmp = out_path + ".tmp"
    cmd = (f"gzip -dc {shlex.quote(in_path)} | "
           f"awk 'NR%4==1{{sub(/ .*/,\"\",$0)}}1' | "
           f"gzip -{compresslevel} > {shlex.quote(tmp)}")
    with open(os.devnull, "wb") as sink:
        proc = subprocess.run(["bash", "-c", cmd], stdout=sink, stderr=sink)
    if proc.returncode != 0:
        raise RuntimeError("umi 管道失败：%s" % in_path)
    os.replace(tmp, out_path)


def run(cfg, pool, sample, merged_fq, outdir, log_dir):
    """Single-threaded I/O stage that still acquires a resource quota."""
    logger = get_logger()
    os.makedirs(outdir, exist_ok=True)
    out_path = os.path.join(outdir, sample + "_Merge.addUMI.fq.gz")
    if is_done(log_dir, "umi", out_path):
        logger.info("   umi 已存在，跳过：%s", os.path.basename(out_path))
        return {"umi_fq": out_path}
    res = cfgmod.stage_resources(cfg, "umi")
    res["retries"] = 0
    with pool.acquire("%s:umi" % sample, res["threads"], res["mem_gb"]):
        logger.info("▶ umi %s", sample)
        process(merged_fq, out_path)
    mark_done(log_dir, "umi")
    logger.info("✔ umi %s", sample)
    return {"umi_fq": out_path}
