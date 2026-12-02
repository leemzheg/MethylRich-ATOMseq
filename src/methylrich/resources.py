# -*- coding: UTF-8 -*-
"""CPU and memory quota scheduler."""
import threading
import time
from contextlib import contextmanager


def _mem_available_gb():
    """系统当前可用内存（GB）。用来兜底：即使配额没超，也不能把机器吃到没内存。"""
    try:
        with open("/proc/meminfo") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) / 1024.0 / 1024.0
    except OSError:
        pass
    return 1e9


class ResourcePool:
    def __init__(self, cpu_total: int, mem_gb_total: int, mem_reserve_gb: int = 12):
        self.cpu_total = int(cpu_total)
        self.mem_total = int(mem_gb_total)
        # pause when available memory falls below the reserve
        self.mem_reserve = int(mem_reserve_gb)
        self._cpu_free = self.cpu_total
        self._mem_free = self.mem_total
        self._cond = threading.Condition()
        self._in_use = []  # (label, threads, mem_gb)

    @contextmanager
    def acquire(self, label: str, threads: int, mem_gb: int, timeout: float = None):
        if threads > self.cpu_total or mem_gb > self.mem_total:
            raise ValueError(
                "单任务请求超过总配额：%s 要 %d 线程/%dG，总配额 %d/%d"
                % (label, threads, mem_gb, self.cpu_total, self.mem_total)
            )
        deadline = None if timeout is None else time.time() + timeout
        with self._cond:
            while (self._cpu_free < threads or self._mem_free < mem_gb
                   or _mem_available_gb() < self.mem_reserve):
                remain = None if deadline is None else deadline - time.time()
                if remain is not None and remain <= 0:
                    raise TimeoutError("等资源超时：%s（%d 线程/%dG）" % (label, threads, mem_gb))
                self._cond.wait(timeout=min(30.0, remain) if remain else 30.0)
            self._cpu_free -= threads
            self._mem_free -= mem_gb
            self._in_use.append((label, threads, mem_gb))
        try:
            yield
        finally:
            with self._cond:
                self._cpu_free += threads
                self._mem_free += mem_gb
                self._in_use = [x for x in self._in_use if x[0] != label]
                self._cond.notify_all()

    def snapshot(self):
        with self._cond:
            return {
                "cpu_free": self._cpu_free,
                "mem_free_gb": self._mem_free,
                "running": list(self._in_use),
            }
