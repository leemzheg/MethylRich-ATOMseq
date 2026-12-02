# -*- coding: UTF-8 -*-
"""Logging to console and a run log file."""
import logging
import os
import sys

_FMT = "%(asctime)s [%(levelname)s] %(message)s"
_DATEFMT = "%H:%M:%S"


def setup(log_file: str = None, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger("methylrich")
    if logger.handlers:  # avoid duplicate handlers
        logger.setLevel(level)
        return logger
    logger.setLevel(level)
    fmt = logging.Formatter(_FMT, datefmt=_DATEFMT)

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    logger.addHandler(console)

    if log_file:
        os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)
    logger.propagate = False
    return logger


def get_logger() -> logging.Logger:
    return logging.getLogger("methylrich")
