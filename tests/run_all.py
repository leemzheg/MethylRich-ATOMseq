#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""Run all tests that do not require patient data.

The NGS stage itself needs FASTQ files and external tools; use a 2-Gb
`methylrich ngs` run on a new server as the first end-to-end check.
"""
import importlib.util
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TESTS = ["test_config.py", "test_metrics_folds.py", "test_features_smoke.py",
         "test_model_smoke.py"]
if importlib.util.find_spec("torch") is None:
    TESTS.remove("test_model_smoke.py")
    print("SKIP test_model_smoke: PyTorch is not installed")


def main():
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(ROOT, "src")
    failed = []
    for name in TESTS:
        print("=" * 20, name)
        code = subprocess.call([sys.executable, os.path.join(HERE, name)],
                               cwd=ROOT, env=env)
        if code:
            failed.append(name)
    print("failed: %s" % (failed or "none"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
