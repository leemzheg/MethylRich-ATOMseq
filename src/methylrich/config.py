# -*- coding: UTF-8 -*-
"""Configuration loading and validation."""
import os
from typing import Any, Dict

import yaml

# Repository root = two levels above this file (src/methylrich/config.py).
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def resolve(path: str) -> str:
    """相对路径按项目根解析；绝对路径原样返回。"""
    if not path:
        return path
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def deep_merge(base: Dict, override: Dict) -> Dict:
    """递归合并：override 的叶子覆盖 base，字典逐层合并，列表整体替换。"""
    out = dict(base or {})
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load(path: str = "config/config.yml", profile: str = None) -> Dict[str, Any]:
    cfg_path = resolve(path)
    with open(cfg_path, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    if profile:
        profile_path = os.path.join(os.path.dirname(cfg_path), "profiles", profile + ".yml")
        if not os.path.exists(profile_path):
            raise SystemExit("找不到配置覆盖层：%s" % profile_path)
        with open(profile_path, encoding="utf-8") as handle:
            cfg = deep_merge(cfg, yaml.safe_load(handle) or {})
    cfg["_path"] = cfg_path
    cfg["_root"] = PROJECT_ROOT
    cfg["_profile"] = profile or "base"
    os.makedirs(resolve(get(cfg, "project.outdir", "results")), exist_ok=True)
    os.makedirs(resolve(get(cfg, "figures.outdir", "pictures")), exist_ok=True)
    return cfg


def get(cfg: Dict[str, Any], dotted: str, default: Any = None) -> Any:
    """按 'a.b.c' 取嵌套值。"""
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def seeds(cfg) -> list:
    """model.repeats + seed_start → 种子列表；也允许直接给 model.seeds。"""
    explicit = get(cfg, "model.seeds")
    if explicit:
        return [int(s) for s in explicit]
    start = int(get(cfg, "model.seed_start", 42))
    repeats = int(get(cfg, "model.repeats", 50))
    return list(range(start, start + repeats))


def plan_concurrency(cfg: Dict[str, Any]) -> Dict[str, int]:
    """Return sample concurrency and per-sample thread count."""
    cpu = int(get(cfg, "resources.cpu_total", 60))
    mem = int(get(cfg, "resources.mem_gb_total", 120))
    align_threads = int(get(cfg, "resources.stage.align.threads", 14))
    align_mem = int(get(cfg, "resources.stage.align.mem_gb", 14))
    post_threads = int(get(cfg, "resources.post_threads", 4))
    k_cfg = int(get(cfg, "resources.max_samples_parallel", 4))
    if str(get(cfg, "resources.scheduling", "pipeline")) == "pipeline":
        k = max(1, cpu // max(align_threads, 1))
        k = min(k, k_cfg)
    else:
        k = k_cfg
    k_mem = max(1, mem // max(align_mem, 1))
    k = max(1, min(k, k_mem))
    need = k * align_threads + post_threads
    if need > cpu:
        raise ValueError(
            "并发配置不自洽：K=%d × align=%d + post=%d = %d > cpu_total=%d；"
            "改 resources.max_samples_parallel / stage.align.threads / post_threads"
            % (k, align_threads, post_threads, need, cpu))
    return {"k": k, "threads_per_sample": align_threads,
            "post_threads": post_threads, "total_threads": need,
            "k_mem_cap": k_mem, "cpu_total": cpu, "mem_total": mem}


def stage_resources(cfg: Dict[str, Any], stage: str) -> Dict[str, int]:
    """取某阶段的 (threads, mem_gb, timeout_min)；超时按数据量放大。"""
    table = get(cfg, "resources.stage", {}) or {}
    item = table.get(stage, {}) or {}
    base_timeout = int((get(cfg, "resources.stage_timeout_min", {}) or {}).get(stage, 120))
    data_gb = float(get(cfg, "ngs.data_gb", 0) or 0)
    scale = max(1.0, data_gb / 5.0) if data_gb else 1.0
    return {
        "threads": int(item.get("threads", 1)),
        "mem_gb": int(item.get("mem_gb", 4)),
        "timeout_min": int(round(base_timeout * scale)),
    }


def validate(cfg: Dict[str, Any]) -> list:
    """跑之前体检；返回问题列表（空 = 通过）。不在这里建目录/改状态。"""
    problems = []
    sheet = resolve(get(cfg, "input.sample_sheet", ""))
    if not os.path.exists(sheet):
        problems.append("样本表不存在：%s" % sheet)
    region = resolve(get(cfg, "reference.region_bed", ""))
    if not os.path.exists(region):
        problems.append("区域 BED 不存在：%s" % region)
    try:
        plan = plan_concurrency(cfg)
        if plan["total_threads"] > plan["cpu_total"]:
            problems.append("并发超配额：%s" % plan)
    except Exception as exc:                       # noqa: BLE001
        problems.append("资源规划失败：%s" % exc)
    channels = get(cfg, "model.channels", []) or []
    if len(channels) != 4:
        problems.append("模型通道应为 4 个，当前 %r" % (channels,))
    if int(get(cfg, "model.repeats", 0)) <= 0:
        problems.append("model.repeats 必须 > 0")
    return problems
