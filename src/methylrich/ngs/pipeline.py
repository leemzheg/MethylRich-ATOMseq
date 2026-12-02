# -*- coding: UTF-8 -*-
"""NGS orchestration: stages run sequentially per sample and in parallel across samples."""
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from .. import config as cfgmod
from ..log import get_logger
from . import dedup, fastp, meth, umi
from . import xm as align_pipeline


def run_sample(cfg, pool, row, outroot, force=False):
    """跑一个样本的全流程；返回产物路径和耗时。"""
    logger = get_logger()
    sample = row["sample"]
    sdir = os.path.join(outroot, sample)
    log_dir = os.path.join(sdir, "logs")
    if force:
        # --force also clears intermediate files and window tables
        import shutil
        if os.path.isdir(sdir):
            shutil.rmtree(sdir, ignore_errors=True)
        for sub, suffix in (("region_meth", ".300bp_meth.txt"),
                            ("region_depth", ".300bp_depth.txt")):
            stale = os.path.join(outroot, sub, sample + suffix)
            if os.path.exists(stale):
                os.remove(stale)
    os.makedirs(log_dir, exist_ok=True)
    started = time.time()
    steps = {}

    t = time.time()
    fastp_out = fastp.run(cfg, pool, sample, row["fq1"], row["fq2"],
                          os.path.join(sdir, "01.fastp"), log_dir)
    steps["fastp"] = round(time.time() - t, 1)

    t = time.time()
    umi_out = umi.run(cfg, pool, sample, fastp_out["merged"],
                      os.path.join(sdir, "02.umi"), log_dir)
    steps["umi"] = round(time.time() - t, 1)

    t = time.time()
    align_out = align_pipeline.run(cfg, pool, sample, umi_out["umi_fq"],
                                   os.path.join(sdir, "03.align"), log_dir)
    steps["align"] = round(time.time() - t, 1)

    t = time.time()
    dedup_out = dedup.run(cfg, pool, sample, align_out["bam"],
                          os.path.join(sdir, "03.align"), log_dir)
    steps["dedup"] = round(time.time() - t, 1)

    t = time.time()
    win_out = meth.run(cfg, pool, sample, dedup_out["dedup_bam"],
                       os.path.join(sdir, "03.align"), log_dir, outroot)
    steps["windows"] = round(time.time() - t, 1)

    result = {
        "sample": sample,
        "label": row.get("label", ""),
        "stage_time_s": steps,
        "elapsed_s": round(time.time() - started, 1),
        "meth_txt": win_out["meth_txt"],
        "depth_txt": win_out["depth_txt"],
        "fastp_json": fastp_out["json"],
    }
    with open(os.path.join(sdir, "run_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    logger.info("★ %s 完成，用时 %.1f 分钟", sample, result["elapsed_s"] / 60)
    return result


def balanced_batches(n, k):
    """Split n items into batches of at most k, as evenly as possible."""
    if n <= 0:
        return []
    if n <= k:
        return [n]
    rounds = -(-n // k)
    base, rem = divmod(n, rounds)
    sizes = [base + 1] * rem + [base] * (rounds - rem)
    while len(sizes) > 1 and sizes[-1] == 1:  # merge a trailing single sample
        if sizes[-2] + 1 <= k:
            sizes[-2] += 1
            sizes.pop()
        else:
            break
    return sizes


def run_many(cfg, rows, outroot, jobs=None, force=False):
    """多样本并发；返回每个样本的结果（失败的样本带 error 字段，不中断整批）。"""
    logger = get_logger()
    os.makedirs(outroot, exist_ok=True)
    max_par = jobs or int(cfgmod.get(cfg, "resources.max_samples_parallel", 2))
    if not force:
        done, todo = [], []
        for row in rows:
            depth_txt = os.path.join(outroot, "region_depth",
                                     row["sample"] + ".300bp_depth.txt")
            (done if os.path.exists(depth_txt) and os.path.getsize(depth_txt) > 0
             else todo).append(row)
        if done:
            logger.info("已有窗口结果，跳过 %d 个样本（--force 可强制重跑）", len(done))
        rows = todo
    if not rows:
        return []

    from ..resources import ResourcePool
    pool = ResourcePool(cfgmod.get(cfg, "resources.cpu_total", 60),
                        cfgmod.get(cfg, "resources.mem_gb_total", 120),
                        cfgmod.get(cfg, "resources.mem_reserve_gb", 12))
    # require about 20 GB free per 30-Gb sample
    need_gb = 20.0 * len(rows)
    free_gb = shutil.disk_usage(outroot).free / 1024 ** 3
    if free_gb < need_gb:
        raise RuntimeError("磁盘不足：需要约 %.0f GB，当前可用 %.0f GB（%s）"
                           % (need_gb, free_gb, outroot))
    plan = cfgmod.plan_concurrency(cfg)
    logger.info("队列 %d 个样本；并发空位 %d（每样本 %d 线程，跑完一个立刻补下一个）；"
                "总配额 %d 线程 / %dG；可用磁盘 %.0fG",
                len(rows), plan["k"], plan["threads_per_sample"],
                pool.cpu_total, pool.mem_total, free_gb)
    # all samples are queued; each stage acquires its own quota

    align_threads = int((cfgmod.get(cfg, "resources.stage", {}) or {}).get("align", {}).get("threads", 14))
    logger.info("全部 %d 个样本入队；阶段级限流：比对 %d 线程/例 → 最多 %d 个同时比对；"
                "谁先完成谁补位", len(rows), align_threads,
                max(1, pool.cpu_total // align_threads))
    results = []
    with ThreadPoolExecutor(max_workers=max(len(rows), 1)) as executor:
        futures = {executor.submit(run_sample, cfg, pool, row, outroot, force): row
                   for row in rows}
        for future in as_completed(futures):
            row = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:  # a failed sample does not stop the batch
                logger.error("样本 %s 失败：%s", row["sample"], exc)
                results.append({"sample": row["sample"], "error": str(exc)})
    ok = sum(1 for r in results if "error" not in r)
    logger.info("批量结束：成功 %d / 失败 %d", ok, len(results) - ok)
    return results
