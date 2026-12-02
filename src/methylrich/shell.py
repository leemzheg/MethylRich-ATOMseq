# -*- coding: UTF-8 -*-
"""External command runner with logging, timeout and peak-memory tracking."""
import os
import shutil
import signal
import subprocess
import threading
import time

from .log import get_logger
from .resources import ResourcePool

OOM_MARKERS = (
    "out of memory",
    "cannot allocate memory",
    "std::bad_alloc",
    "memoryerror",
    "killed",
    "oom",
)


def _time_bin():
    """/usr/bin/time 存在就用它记峰值 RSS（单位 KB）。"""
    return "/usr/bin/time" if os.path.exists("/usr/bin/time") else None


def run_command(cmd, log_path, timeout_min=120, env=None, cwd=None):
    """执行一条命令，返回 dict(rc, elapsed, peak_mb, oom, tail)。"""
    logger = get_logger()
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    time_bin = _time_bin()
    peak_file = log_path + ".peak"
    real_cmd = list(cmd)
    if time_bin:
        real_cmd = [time_bin, "-f", "%M", "-o", peak_file] + real_cmd
        # remove stale peak-memory file
        if os.path.exists(peak_file):
            os.remove(peak_file)

    logger.info("▶ %s", " ".join(cmd))
    started = time.time()
    with open(log_path, "wb") as sink:
        proc = subprocess.Popen(
            real_cmd,
            stdout=sink,
            stderr=subprocess.STDOUT,
            env=env or os.environ.copy(),
            cwd=cwd,
            preexec_fn=os.setsid,  # own process group for timeout kill
        )
        try:
            proc.wait(timeout=timeout_min * 60)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            logger.error("✖ 超时 %d 分钟：%s", timeout_min, log_path)
            return {
                "rc": 124,
                "elapsed": time.time() - started,
                "peak_mb": _read_peak(peak_file),
                "oom": False,
                "tail": _tail(log_path),
            }
    elapsed = time.time() - started
    peak_mb = _read_peak(peak_file)
    tail = _tail(log_path)
    oom = proc.returncode in (-9, 137) or any(m in tail.lower() for m in OOM_MARKERS)
    if proc.returncode == 0:
        logger.info("✔ %s（%.1fs，峰值 %.1fG）", os.path.basename(log_path), elapsed,
                    peak_mb / 1024.0 / 1024.0)  # KB -> MB
    else:
        logger.error("✖ rc=%s（%.1fs）%s", proc.returncode, elapsed,
                     "疑似 OOM" if oom else "见 " + log_path)
    return {"rc": proc.returncode, "elapsed": elapsed, "peak_mb": peak_mb,
            "oom": oom, "tail": tail}


def run_stage(pool: ResourcePool, stage: str, label: str, res: dict, build_cmd, log_dir: str,
              env=None, cwd=None):
    """带资源配额、超时、OOM 降配重试地跑一个阶段。

    build_cmd(threads) 返回命令列表 —— 降配重试时用更少的线程重建命令。
    """
    logger = get_logger()
    threads, mem_gb = res["threads"], res["mem_gb"]
    timeout_min = res.get("timeout_min", 120)
    attempts = int(res.get("retries", 2)) + 1
    last = None
    for attempt in range(1, attempts + 1):
        log_path = os.path.join(log_dir, "%s.attempt%d.log" % (stage, attempt))
        with pool.acquire("%s:%s" % (label, stage), threads, mem_gb):
            cmd = build_cmd(threads)
            last = run_command(cmd, log_path, timeout_min=timeout_min, env=env, cwd=cwd)
        if last["rc"] == 0:
            return last
        if last["oom"] and attempt < attempts:
            threads = max(1, threads // 2)
            mem_gb = max(2, int(mem_gb * 0.75))
            logger.warning("   ↻ %s 疑似内存不够，降配重试：%d 线程 / %dG", stage, threads, mem_gb)
            continue
        break
    tail = (last or {}).get("tail", "")
    raise RuntimeError("阶段 %s 失败（%s）：\n%s" % (stage, label, tail[-2000:]))


def _read_peak(peak_file):
    try:
        with open(peak_file, encoding="utf-8", errors="ignore") as handle:
            return int(float(handle.read().strip().split()[-1]))
    except Exception:
        return 0


def _tail(path, n=20):
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - 8000))
            lines = handle.read().decode("utf-8", "ignore").splitlines()
        return "\n".join(lines[-n:])
    except Exception:
        return ""


def which_or_die(tool: str):
    if shutil.which(tool) is None:
        raise RuntimeError("找不到工具 %s，检查 PATH 或 config.tools" % tool)
    return shutil.which(tool)


# Completion markers
def marker_path(log_dir, stage):
    """每个阶段成功后在 logs/ 下写 <stage>.done；跳过判断只看它，不看产物大小。"""
    return os.path.join(log_dir, "%s.done" % stage)


def is_done(log_dir, stage, *outputs):
    """完成标记存在且产物都非空才算完成（防止半截文件）。"""
    if not os.path.exists(marker_path(log_dir, stage)):
        return False
    return all(os.path.exists(p) and os.path.getsize(p) > 0 for p in outputs)


def mark_done(log_dir, stage):
    with open(marker_path(log_dir, stage), "w") as handle:
        handle.write("%s\n" % time.strftime("%Y-%m-%d %H:%M:%S"))
