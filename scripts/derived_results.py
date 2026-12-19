"""Secondary summaries computed from the released result tables.

The notebooks write every primary result. This script adds a few counts that the
paper reports but the notebooks do not write directly (for example, how often each
detector is the best single detector). It reads only the CSV files in ``results/``
and writes ``results/derived/derived_results.csv``. These counts are descriptive
and were not pre-specified.

Usage (from the repository root):
    python scripts/derived_results.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INT = ROOT / "results" / "internal" / "tables"
EXT = ROOT / "results" / "external" / "tables"
OUT = ROOT / "results" / "derived"

BASELINES = ["margin", "TTA std", "ensemble std", "trust score", "kNN distance"]
CF_SIGNALS = ["flip cost", "plausible flip cost", "dispersion"]
SINGLE = BASELINES + CF_SIGNALS          # the eight single detectors compared


def wide(df, keys):
    return df.pivot_table(index=keys, columns="signal", values="auroc")


def single_detector_counts(w, label, source):
    rows = []
    best = w[SINGLE].idxmax(axis=1)
    for sig, n in best.value_counts().items():
        rows.append(dict(analysis=label, quantity=f"best single detector: {sig}",
                         value=int(n), n_settings=len(w), source=source))
    for sig, n in w[BASELINES].idxmax(axis=1).value_counts().items():
        rows.append(dict(analysis=label, quantity=f"best of the five baselines: {sig}",
                         value=int(n), n_settings=len(w), source=source))
    best_base = w[BASELINES].max(axis=1)
    rows += [
        dict(analysis=label, quantity="flip cost AUROC > margin AUROC",
             value=int((w["flip cost"] > w["margin"]).sum()), n_settings=len(w), source=source),
        dict(analysis=label, quantity="flip cost AUROC > best single baseline AUROC",
             value=int((w["flip cost"] > best_base).sum()), n_settings=len(w), source=source),
        dict(analysis=label, quantity="trust score AUROC > flip cost AUROC",
             value=int((w["trust score"] > w["flip cost"]).sum()), n_settings=len(w), source=source),
        dict(analysis=label, quantity="combined base AUROC < best single baseline AUROC",
             value=int((w["combined base"] < best_base).sum()), n_settings=len(w), source=source),
    ]
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []

    # internal benchmark: 3 architectures x 3 seeds x 4 conditions = 36 settings
    src = "results/internal/tables/exp5_detection_per_setting.csv"
    w = wide(pd.read_csv(INT / "exp5_detection_per_setting.csv"), ["arch", "seed", "cond"])
    rows += single_detector_counts(w, "internal (36 settings)", src)

    # external benchmark: 3 architectures x 3 seeds x 2 external sets = 18 settings
    src = "results/external/tables/ext_detection_per_setting.csv"
    e = pd.read_csv(EXT / "ext_detection_per_setting.csv")
    w = wide(e[e.dataset != "internal"], ["dataset", "arch", "seed"])
    rows += single_detector_counts(w, "external (18 settings)", src)

    # what kind of errors the classifiers make externally (share of errors that are missed cancers)
    src = "results/external/tables/ext_fd_per_image.csv"
    p = pd.read_csv(EXT / "ext_fd_per_image.csv")
    for (ds, arch), g in p[p.err == 1].groupby(["dataset", "arch"]):
        rows.append(dict(analysis=f"{ds} / {arch} (3 seeds pooled)",
                         quantity="share of errors that are missed malignancies (y=1, pred=0)",
                         value=round(float((g.y == 1).mean()), 3), n_settings=3, source=src))

    # ProtoNet: validation AUROC before and after the prototype push (from the run log)
    log = (ROOT / "results" / "internal" / "run_log.txt").read_text(encoding="utf-8").splitlines()
    joint, push = {}, {}
    for line in log:
        s = line.strip()
        if s.startswith("Proto joint "):
            key = tuple(s.split()[2:4]); joint[key] = float(s.split("AUROC=")[1].split()[0])
        elif s.startswith("Proto after push "):
            key = tuple(s.split()[3:5]); push[key] = float(s.split("AUROC=")[1].split()[0])
    keys = sorted(set(joint) & set(push))
    rows.append(dict(analysis="ProtoNet training (10 runs: 2 splits x 5 seeds)",
                     quantity="runs whose validation AUROC fell after the prototype push",
                     value=int(sum(push[k] < joint[k] for k in keys)), n_settings=len(keys),
                     source="results/internal/run_log.txt"))

    out = pd.DataFrame(rows)
    out["value"] = [str(r["value"]) for r in rows]   # keep counts as integers in the CSV
    out.to_csv(OUT / "derived_results.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
