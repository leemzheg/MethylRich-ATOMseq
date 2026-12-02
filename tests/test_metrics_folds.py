#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""Fold splitting and metric formulas."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from methylrich.model import data, metrics


def main():
    y = np.array([1] * 130 + [0] * 126)
    folds = data.kfold_by_label(y, 5, 42)
    assert [len(v) for _, v in folds] == [52, 51, 51, 51, 51]
    assert [int(y[v].sum()) for _, v in folds] == [26] * 5
    again = data.kfold_by_label(y, 5, 42)
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(folds, again))

    lo, hi = metrics.cp_ci(0, 10)
    assert lo == 0.0 and 0 < hi < 1
    lo, hi = metrics.cp_ci(10, 10)
    assert hi == 1.0 and 0 < lo < 1

    score = np.array([0.9, 0.8, 0.4, 0.6, 0.3, 0.2])
    label = np.array([1, 1, 1, 0, 0, 0])
    assert abs(metrics.roc_auc(label, score) - 0.8888888889) < 1e-9
    threshold, sensitivity, specificity = metrics.sens_at_spec(label, score, 0.5)
    assert 0 <= threshold <= 1
    assert 0 <= sensitivity <= 1
    assert 0 <= specificity <= 1
    print("OK test_metrics_folds")


if __name__ == "__main__":
    main()
