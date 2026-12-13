"""Utilitas: config, logging, metadata environment, penyimpanan artifact."""
from __future__ import annotations

import datetime as dt
import json
import logging
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path) -> dict:
    p = Path(path)
    p = p if p.is_absolute() else ROOT / p
    cfg = json.loads(p.read_text(encoding="utf-8"))
    required = ["name", "seed", "yA", "nA", "yB", "nB", "B_boot", "B_perm", "a0", "b0", "S_bayes"]
    missing = [k for k in required if k not in cfg]
    if missing:
        raise KeyError(f"config {p.name} kurang kunci: {missing}")
    cfg["_config_file"] = str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
    return cfg


def git_commit() -> str:
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                           text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "src", "experiments"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        return h + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def env_metadata() -> dict:
    import matplotlib
    import scipy
    return {
        "timestamp": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "git_commit": git_commit(),
    }


def get_logger(name: str, logfile: Path) -> logging.Logger:
    logfile.parent.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger(name)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    log.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.FileHandler(logfile, mode="w", encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)
    return log


def save_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
