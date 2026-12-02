# -*- coding: UTF-8 -*-
"""Command line interface for the MethylRich-ATOMseq pipeline."""
import argparse
import json
import os
import sys

from . import config as cfgmod
from . import log as logmod
from . import samples as samplemod


def _prepare(args):
    cfg = cfgmod.load(args.config)
    if getattr(args, "project_outdir", ""):
        cfg.setdefault("project", {})["outdir"] = args.project_outdir
    outdir = cfgmod.resolve(cfgmod.get(cfg, "project.outdir", "results"))
    logger = logmod.setup(os.path.join(outdir, "run.log"))
    if getattr(args, "jobs", 0):
        cpu = int(cfgmod.get(cfg, "resources.cpu_total", 60))
        post = int(cfgmod.get(cfg, "resources.post_threads", 4))
        k = int(args.jobs)
        cfg["resources"]["max_samples_parallel"] = k
        cfg["resources"]["stage"]["align"]["threads"] = max(1, (cpu - post) // k)
        logger.info("concurrency: %d samples, %d align threads each", k,
                    cfg["resources"]["stage"]["align"]["threads"])
    for item in cfgmod.validate(cfg):
        logger.warning("configuration: %s", item)
    return cfg, outdir, logger


def _rows(cfg, args, require_fastq):
    rows = samplemod.attach_fastq(cfg, samplemod.load_sheet(cfg))
    return rows, samplemod.select(rows, getattr(args, "samples", None),
                                  getattr(args, "limit", 0),
                                  require_fastq=require_fastq)


def cmd_ngs(args):
    cfg, outdir, logger = _prepare(args)
    if getattr(args, "data_gb", None) is not None:
        cfg["ngs"]["data_gb"] = args.data_gb
        logger.info("data_gb=%s (subset mode)", args.data_gb)
    _, selected = _rows(cfg, args, require_fastq=not getattr(args, "allow_missing", False))
    if not selected:
        raise SystemExit("no usable samples: check fastq_dirs, file names and --samples")
    from .ngs import pipeline
    results = pipeline.run_many(cfg, selected, os.path.join(outdir, "ngs"),
                                jobs=getattr(args, "jobs", 0), force=args.force)
    with open(os.path.join(outdir, "ngs_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(results, handle, ensure_ascii=False, indent=2)
    return 1 if any(item.get("error") for item in results) else 0


def cmd_features(args):
    cfg, outdir, logger = _prepare(args)
    from .features import matrix, pipeline
    if args.build_region_bed:
        path = matrix.build_region_bed(cfg)
        print(json.dumps({"region_bed": path}, ensure_ascii=False, indent=2))
        return 0
    rows, selected = _rows(cfg, args, require_fastq=False)
    names = [row["sample"] for row in selected] if selected else [row["sample"] for row in rows]
    out = pipeline.build_all(
        cfg, os.path.join(outdir, "ngs"), names, os.path.join(outdir, "features"),
        jobs=getattr(args, "jobs", 0) or cfgmod.get(cfg, "features.jobs", 8),
        mhap_dir=getattr(args, "mhap_dir", ""),
        with_mhap=not getattr(args, "no_mhap", False))
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def cmd_model(args):
    cfg, outdir, logger = _prepare(args)
    from . import model
    seeds = cfgmod.seeds(cfg)
    if getattr(args, "seeds", ""):
        seeds = [int(value) for value in args.seeds.replace("，", ",").split(",")
                 if value.strip()]
    summary = model.run(
        cfg, method=getattr(args, "method", "cnn"),
        outdir=getattr(args, "model_outdir", "") or None,
        matrix_dir=getattr(args, "matrix_dir", "") or None,
        seeds=seeds, shards=getattr(args, "shards", 0),
        threads=getattr(args, "threads", 0),
        permute=getattr(args, "permute_windows", None),
        save_models=not getattr(args, "no_models", False), force=args.force)
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    return 0


def cmd_all(args):
    for func in (cmd_ngs, cmd_features, cmd_model):
        code = func(args)
        if code:
            return code
    return 0


def build_parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default="config/config.yml")
    common.add_argument("--samples", nargs="*", help="only these sample IDs")
    common.add_argument("--limit", type=int, default=0, help="only the first N samples")
    common.add_argument("--jobs", type=int, default=0, help="parallel samples")
    common.add_argument("--force", action="store_true", help="re-run existing results")
    common.add_argument("--project-outdir", default="", help="override project.outdir")

    parser = argparse.ArgumentParser(
        prog="methylrich",
        description="MethylRich-ATOMseq analysis pipeline")
    parser.add_argument("--version", action="version", version="methylrich 0.1.0")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ngs", parents=[common], help="FASTQ -> 300-bp depth/methylation tables")
    p.add_argument("--data-gb", type=float, default=None,
                   help="subset each library to N Gb (smoke tests)")
    p.add_argument("--allow-missing", action="store_true")
    p.set_defaults(func=cmd_ngs)

    p = sub.add_parser("features", parents=[common],
                       help="window tables -> four-channel matrices")
    p.add_argument("--no-mhap", action="store_true",
                   help="build depth/meth only (skip Entropy/MBS)")
    p.add_argument("--mhap-dir", default="",
                   help="directory with precomputed <sample>.custom.mhap.gz")
    p.add_argument("--build-region-bed", action="store_true",
                   help="build data/regions_demo_500.bed from the window BED and exit")
    p.set_defaults(func=cmd_features)

    p = sub.add_parser("model", parents=[common],
                       help="CNN training and repeated cross-validation")
    p.add_argument("--method", default="cnn", choices=["cnn", "lr", "gbm"])
    p.add_argument("--matrix-dir", default="", help="matrix directory (default results/features)")
    p.add_argument("--model-outdir", default="", help="output directory (default results/model)")
    p.add_argument("--seeds", default="", help="comma-separated seeds; default 42..42+repeats-1")
    p.add_argument("--shards", type=int, default=0, help="worker processes (default 8)")
    p.add_argument("--threads", type=int, default=0, help="torch threads per worker (default 7)")
    p.add_argument("--permute-windows", type=int, default=None,
                   help="window-position permutation control with this random seed")
    p.add_argument("--no-models", action="store_true", help="do not write .pth checkpoints")
    p.set_defaults(func=cmd_model)

    p = sub.add_parser("all", parents=[common], help="ngs -> features -> model")
    p.add_argument("--data-gb", type=float, default=None)
    p.add_argument("--allow-missing", action="store_true")
    p.add_argument("--no-mhap", action="store_true")
    p.add_argument("--mhap-dir", default="")
    p.add_argument("--build-region-bed", action="store_true")
    p.add_argument("--method", default="cnn", choices=["cnn", "lr", "gbm"])
    p.add_argument("--matrix-dir", default="")
    p.add_argument("--model-outdir", default="")
    p.add_argument("--seeds", default="")
    p.add_argument("--shards", type=int, default=0)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--permute-windows", type=int, default=None)
    p.add_argument("--no-models", action="store_true")
    p.set_defaults(func=cmd_all)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
