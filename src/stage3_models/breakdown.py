#!/usr/bin/env python3
"""
AMSFuse - Stage 3: test scores of every RCAEval run, split by fault type.

Why
    One score over all test windows can hide a weak spot. Stage 1 and Stage 2 found that some
    faults are much harder to see than others (for example Train Ticket loss faults move only
    p90 latency). If even those faults score close to 1.0, the result needs a closer look.

How
    It reads test_scores.parquet of every run under --runs. The fault type is part of each
    RCAEval case name (for example re2ob_checkoutservice_cpu_1 is a cpu fault). For each fault
    type it reports AUPRC and AUROC over the test windows of that fault's cases (each case has
    normal and faulty windows, so both labels are present).

Usage
    python breakdown.py --runs <Drive>/runs --out <Drive>/reports/stage3/by_fault.csv
"""
import argparse
import glob
import os

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

FAULTS = ("cpu", "mem", "disk", "delay", "loss", "socket")


def fault_of(case):
    """The fault type written in an RCAEval case name, or 'other'."""
    parts = str(case).split("_")
    return next((p for p in reversed(parts) if p in FAULTS), "other")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for f in sorted(glob.glob(os.path.join(a.runs, "rcaeval_*", "W*", "*", "split*_seed*", "test_scores.parquet"))):
        run = os.path.relpath(os.path.dirname(f), a.runs)
        if "placebo" in run:
            continue
        d = pd.read_parquet(f)
        d["fault"] = d["case"].map(fault_of)
        for fault, g in d.groupby("fault"):
            if g["label"].nunique() == 2:
                rows.append({"run": run, "fault": fault, "windows": len(g),
                             "auprc": round(average_precision_score(g["label"], g["score"]), 4),
                             "auroc": round(roc_auc_score(g["label"], g["score"]), 4)})
    t = pd.DataFrame(rows)
    t.to_csv(a.out, index=False)
    if len(t):
        print(t.pivot_table(index="run", columns="fault", values="auprc").round(3).to_string())


if __name__ == "__main__":
    main()
