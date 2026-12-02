# -*- coding: UTF-8 -*-
"""Model shard worker."""
import argparse
import os
import sys

from .. import config as cfgmod
from ..log import setup
from . import cv, data


def main(argv=None):
    parser = argparse.ArgumentParser(description="MethylRich model shard worker")
    parser.add_argument("--config", default="config/config.yml")
    parser.add_argument("--profile", default="base")
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--seeds", required=True, help="逗号分隔，如 42,50,58")
    parser.add_argument("--threads", type=int, default=7)
    parser.add_argument("--matrix-dir", default="")
    parser.add_argument("--inner-frac", type=float, default=0.2)
    parser.add_argument("--permute", type=int, default=None)
    parser.add_argument("--models", dest="models", action="store_true", default=True)
    parser.add_argument("--no-models", dest="models", action="store_false")
    args = parser.parse_args(argv)

    profile = None if args.profile in ("base", "", None) else args.profile
    cfg = cfgmod.load(args.config, profile=profile)
    setup(os.path.join(args.outdir, "worker.log"))
    import torch
    torch.set_num_threads(max(1, args.threads))

    seeds = [int(s) for s in str(args.seeds).split(",") if s.strip()]
    manifest, X, _ = data.build(cfg, args.matrix_dir or None,
                                permute_seed=args.permute)
    cv.run(cfg, X, manifest["label"].to_numpy(), manifest["sample"].to_numpy(),
           args.outdir, seeds, inner_frac=args.inner_frac, save_models=args.models)
    return 0


if __name__ == "__main__":
    sys.exit(main())
