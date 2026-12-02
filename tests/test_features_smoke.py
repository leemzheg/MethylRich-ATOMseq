#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""Synthetic window tables -> depth/meth matrices."""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from methylrich import config as cfgmod
from methylrich.features import matrix

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TMP = os.path.join(ROOT, ".tmp", "feature_smoke")


def main():
    os.makedirs(os.path.join(TMP, "ngs", "region_depth"), exist_ok=True)
    os.makedirs(os.path.join(TMP, "ngs", "region_meth"), exist_ok=True)
    regions, rows = [], []
    for i in range(60):
        region = "chr1:%d-%d" % (1000 + i * 300, 1300 + i * 300)
        regions.append(region)
        rows.append("chr1\t%d\t%d\t%s\t20" % (1000 + i * 300, 1300 + i * 300, region))
    bed = os.path.join(TMP, "regions.bed")
    open(bed, "w").write("\n".join(rows) + "\n")
    for sample in ("s1", "s2"):
        with open(os.path.join(TMP, "ngs", "region_depth",
                               sample + ".300bp_depth.txt"), "w") as depth, \
             open(os.path.join(TMP, "ngs", "region_meth",
                               sample + ".300bp_meth.txt"), "w") as meth:
            for i, region in enumerate(regions):
                depth.write("chr1\t%d\t%d\t%s\t20\t%.2f\n" % (
                    1000 + i * 300, 1300 + i * 300, region, 10 + i % 5))
                meth.write("chr1\t%d\t%d\t%s\t20\t%.2f\n" % (
                    1000 + i * 300, 1300 + i * 300, region, 50 + i % 30))
    cfg = cfgmod.load()
    cfg["reference"]["region_bed"] = bed
    out = os.path.join(TMP, "features")
    paths = matrix.build_matrices(cfg, os.path.join(TMP, "ngs"),
                                  ["s1", "s2"], out, jobs=2)
    for name in ("depth", "meth"):
        frame = pd.read_csv(paths[name], sep="\t")
        assert len(frame) == 60, (name, len(frame))
        assert "region" in frame.columns and "s1" in frame.columns
        assert frame["s1"].notna().all()
    print("OK test_features_smoke")


if __name__ == "__main__":
    main()
