# -*- coding: UTF-8 -*-
"""Model entry point: sharding, merging, consensus scores and thresholds."""
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import yaml

from .. import config as cfgmod
from ..log import get_logger
from . import baselines, cv, data, metrics


# Paths
def _outdir(cfg, outdir=None):
    path = outdir or cfgmod.get(cfg, "model.outdir") or \
        os.path.join(cfgmod.get(cfg, "project.outdir", "results"), "model")
    return cfgmod.resolve(path)


def _matrix_dir(cfg, matrix_dir=None):
    path = matrix_dir or cfgmod.get(cfg, "model.matrix_dir") or \
        os.path.join(cfgmod.get(cfg, "project.outdir", "results"), "features")
    return cfgmod.resolve(path)


# Sharding
def _split_seeds(seeds, shards):
    return [list(seeds[i::shards]) for i in range(shards)]


def _run_shards(cfg, outdir, seeds, shards, threads, matrix_dir, permute, save_models):
    logger = get_logger()
    parts_dir = os.path.join(outdir, "parts")
    if os.path.isdir(parts_dir):
        shutil.rmtree(parts_dir)
    os.makedirs(parts_dir, exist_ok=True)
    groups = _split_seeds(seeds, shards)
    # write the resolved config for worker processes
    resolved = os.path.join(outdir, "resolved_config.yml")
    with open(resolved, "w", encoding="utf-8") as handle:
        yaml.safe_dump({k: v for k, v in cfg.items() if not k.startswith("_")},
                       handle, allow_unicode=True, sort_keys=False)
    env = dict(os.environ)
    src = os.path.join(cfg["_root"], "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    procs = []
    for index, group in enumerate(groups):
        if not group:
            continue
        part = os.path.join(parts_dir, "part%d" % index)
        os.makedirs(part, exist_ok=True)
        cmd = [sys.executable, "-m", "methylrich.model.worker",
               "--config", resolved, "--profile", "base",
               "--outdir", part, "--seeds", ",".join(str(s) for s in group),
               "--threads", str(threads), "--matrix-dir", str(matrix_dir),
               "--inner-frac", str(cfgmod.get(cfg, "model.inner_valid_frac", 0.2)),
               "--models" if save_models else "--no-models"]
        if permute is not None:
            cmd += ["--permute", str(permute)]
        log_path = os.path.join(part, "run.log")
        sink = open(log_path, "w", encoding="utf-8")
        logger.info("分片 %d：seeds %s → %s", index, group, part)
        procs.append((index, subprocess.Popen(cmd, stdout=sink, stderr=subprocess.STDOUT,
                                              env=env), sink, log_path))
    failed = []
    for index, proc, sink, log_path in procs:
        code = proc.wait()
        sink.close()
        if code != 0:
            failed.append((index, log_path))
    if failed:
        for index, log_path in failed:
            tail = "".join(open(log_path, encoding="utf-8").readlines()[-20:])
            logger.error("分片 %d 失败，日志尾部：\n%s", index, tail)
        raise RuntimeError("%d 个分片失败" % len(failed))
    for name in ("predictions", "inner_predictions", "fold_metrics"):
        frames = []
        for index in range(len(groups)):
            path = os.path.join(parts_dir, "part%d" % index, name + ".tsv")
            if os.path.exists(path):
                frames.append(pd.read_csv(path, sep="\t"))
        if frames:
            pd.concat(frames, ignore_index=True).to_csv(
                os.path.join(outdir, name + ".tsv"), sep="\t", index=False)
    logger.info("分片合并完成：%d 片", len(groups))


# Summary
def finalize(cfg, outdir, manifest, profile="base", permute=None):
    """读 predictions 出共识、阈值、三层、summary。"""
    logger = get_logger()
    pred_path = os.path.join(outdir, "predictions.tsv")
    if not os.path.exists(pred_path):
        raise FileNotFoundError("没有 %s；先跑 model" % pred_path)
    pred = pd.read_csv(pred_path, sep="\t")
    cons = metrics.consensus(pred)
    final, thresholds, tier_summary = metrics.tiers_loro(
        pred, sens_target=float(cfgmod.get(cfg, "model.sens_target", 0.98)),
        spec_target=float(cfgmod.get(cfg, "model.spec_target", 0.90)))
    evaluation = metrics.evaluate_cohort(
        "cross_valid", cons["label"].to_numpy(), cons["mean_score"].to_numpy(),
        n_boot=int(cfgmod.get(cfg, "model.bootstrap", 2000)))
    stage_map = dict(zip(manifest["sample"], manifest["stage"]))
    stages = metrics.stage_sensitivity(cons, evaluation["threshold_50spec"], stage_map)

    summary = {
        "profile": profile,
        "permute_windows": permute,
        "seeds": sorted(int(s) for s in pred["seed"].unique()),
        "n_runs": int(pred.groupby("sample").size().min()),
        "evaluation": evaluation,
        "tiers": tier_summary,
        "by_stage": stages,
    }
    cons.to_csv(os.path.join(outdir, "consensus.tsv"), sep="\t", index=False)
    final.to_csv(os.path.join(outdir, "tiers.tsv"), sep="\t", index=False)
    thresholds.to_csv(os.path.join(outdir, "fold_thresholds.tsv"), sep="\t", index=False)
    pd.DataFrame([evaluation]).to_csv(os.path.join(outdir, "metrics.tsv"),
                                      sep="\t", index=False)
    with open(os.path.join(outdir, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    logger.info("共识 AUC %.4f（%.4f–%.4f）；敏感度@50%%特异度 %.1f%%；"
                "阈值 %.2f/%.2f；三层 %d/%d/%d",
                evaluation["auc"], evaluation["auc_ci_low"], evaluation["auc_ci_high"],
                100 * evaluation["sensitivity_50spec"],
                tier_summary["threshold_median"]["t_low"],
                tier_summary["threshold_median"]["t_high"],
                tier_summary["low"]["n"], tier_summary["intermediate"]["n"],
                tier_summary["high"]["n"])
    return summary


# Entry point
def run(cfg, method="cnn", outdir=None, matrix_dir=None, seeds=None, shards=None,
        threads=None, permute=None, save_models=True, force=False):
    logger = get_logger()
    if permute is None:
        permute = cfgmod.get(cfg, "model.permute_windows")
    outdir = _outdir(cfg, outdir)
    os.makedirs(outdir, exist_ok=True)
    seeds = list(seeds or cfgmod.seeds(cfg))
    matrix_dir = _matrix_dir(cfg, matrix_dir)
    summary_path = os.path.join(outdir, "summary.json")
    if os.path.exists(summary_path) and not force:
        logger.info("已有 %s，跳过（--force 重跑）", summary_path)
        return json.load(open(summary_path, encoding="utf-8"))

    manifest = data.load_manifest(cfg)
    if method in ("lr", "gbm"):
        if permute is not None:
            raise SystemExit("置换只用于 CNN")
        _, X, _ = data.build(cfg, matrix_dir)
        return baselines.run(cfg, X, manifest["label"].to_numpy(),
                             manifest["sample"].to_numpy(), outdir, method, seeds)

    shards = int(shards or cfgmod.get(cfg, "model.parallel.groups", 8))
    threads = int(threads or cfgmod.get(cfg, "model.parallel.threads_per_group", 7))
    if shards > 1:
        _run_shards(cfg, outdir, seeds, shards, threads, matrix_dir,
                    permute, save_models)
    else:
        import torch
        torch.set_num_threads(max(1, threads))
        _, X, _ = data.build(cfg, matrix_dir, permute_seed=permute)
        cv.run(cfg, X, manifest["label"].to_numpy(), manifest["sample"].to_numpy(),
               outdir, seeds, save_models=save_models)
    return finalize(cfg, outdir, manifest, profile=cfg.get("_profile", "base"),
                    permute=permute)
