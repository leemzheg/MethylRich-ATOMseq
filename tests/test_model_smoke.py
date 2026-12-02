#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""Synthetic 40-sample model run with two shards (requires PyTorch)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from methylrich import config as cfgmod
from methylrich import model

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TMP = os.path.join(ROOT, ".tmp", "model_smoke")


def build_data():
    n, nr = 40, 500
    rng = np.random.RandomState(0)
    samples = ["S%02d" % i for i in range(n)]
    os.makedirs(os.path.join(TMP, "matrices"), exist_ok=True)
    pd.DataFrame({"sample": samples,
                  "label": ["lung_cancer"] * 20 + ["healthy"] * 20,
                  "stage": ["IA1"] * 20 + ["unknown"] * 20}).to_csv(
        os.path.join(TMP, "manifest.tsv"), sep="\t", index=False)
    regions = ["chr1:%d-%d" % (1000 + i * 300, 1300 + i * 300) for i in range(nr)]
    base = pd.DataFrame({"region": regions, "chrom": ["chr1"] * nr,
                         "start": [1000 + i * 300 for i in range(nr)],
                         "end": [1300 + i * 300 for i in range(nr)],
                         "CG_num": [20] * nr})
    depth = rng.randn(n, nr)
    depth[:20, :250] += 1.2
    for name, arr in (("depth", depth), ("meth", rng.rand(n, nr))):
        frame = pd.DataFrame(arr.T, index=regions, columns=samples)
        frame.index.name = "region"
        base.merge(frame.reset_index(), on="region").to_csv(
            os.path.join(TMP, "matrices", "%s.CGnum_15-25.txt" % name),
            sep="\t", index=False)
    mdir = os.path.join(TMP, "matrices", "mHapTk", "03.summary_stat")
    os.makedirs(mdir, exist_ok=True)
    for name, arr in (("Entropy", rng.rand(n, nr)), ("MBS", rng.randn(n, nr))):
        frame = pd.DataFrame(arr.T, index=regions, columns=samples)
        frame.index.name = "region"
        frame.reset_index().to_csv(os.path.join(mdir, "CGnum_15-25.%s.tsv" % name),
                                   sep="\t", index=False)


def main():
    try:
        import torch  # noqa: F401
    except ImportError:
        print("SKIP test_model_smoke: PyTorch is not installed")
        return 0
    build_data()
    cfg = cfgmod.load()
    cfg["input"]["sample_sheet"] = os.path.join(TMP, "manifest.tsv")
    cfg["input"]["stage_sheet"] = ""
    cfg["model"]["matrix_dir"] = os.path.join(TMP, "matrices")
    cfg["model"]["outdir"] = os.path.join(TMP, "model")
    cfg["model"]["h_size"] = 20
    cfg["model"]["w_size"] = 25
    cfg["model"]["repeats"] = 1
    cfg["model"]["epochs"] = 2
    cfg["model"]["patience"] = 2
    cfg["model"]["batch_size"] = 8
    cfg["model"]["bootstrap"] = 100
    cfg["model"]["parallel"] = {"groups": 2, "threads_per_group": 2}
    summary = model.run(cfg, shards=2, threads=2, force=True)
    assert summary["evaluation"]["n"] == 40, summary["evaluation"]
    out = os.path.join(TMP, "model")
    for name in ("predictions.tsv", "consensus.tsv", "tiers.tsv", "summary.json"):
        assert os.path.exists(os.path.join(out, name)), name
    assert len(pd.read_csv(os.path.join(out, "consensus.tsv"), sep="\t")) == 40
    print("OK test_model_smoke  AUC=%.3f" % summary["evaluation"]["auc"])


if __name__ == "__main__":
    main()
