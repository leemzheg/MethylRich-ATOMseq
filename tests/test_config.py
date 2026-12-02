#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""Configuration and input checks."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from methylrich import config as cfgmod
from methylrich.samples import load_sheet


def main():
    cfg = cfgmod.load()
    assert cfgmod.validate(cfg) == [], cfgmod.validate(cfg)
    plan = cfgmod.plan_concurrency(cfg)
    assert plan["k"] == 4, plan
    assert plan["threads_per_sample"] == 14, plan
    assert plan["total_threads"] == 60, plan
    rows = load_sheet(cfg)
    assert len(rows) == 8, len(rows)
    labels = {row["label"] for row in rows}
    assert labels == {"lung_cancer", "healthy"}, labels
    bed = cfgmod.resolve(cfgmod.get(cfg, "reference.region_bed"))
    assert sum(1 for _ in open(bed, encoding="utf-8")) == 500
    print("OK test_config")


if __name__ == "__main__":
    main()
