#!/usr/bin/env python3
"""
AMSFuse - Stage 1: list what is inside a downloaded dataset folder.

Used for LEMMA-RCA and LO2. How their files are laid out had to be checked before any
code to read them was written, because guessing file formats leads to bugs.

It reports what is really on disk: the folder tree, the number and size of files of
each type, and the column names and first rows of a few sample table files. It does
not interpret or change the data.

Usage
    python inventory_dataset.py --root data/lemma_rca --name lemma_rca --out-dir inv_out
    python inventory_dataset.py --root data/lo2       --name lo2       --out-dir inv_out
"""
import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import pandas as pd

TABULAR = {".csv", ".tsv", ".parquet", ".json", ".jsonl"}   # file types read as tables
TEXT = {".log", ".txt"}                                     # file types read as plain text
SAMPLES_PER_TYPE = 4          # sample files opened for each file type
TREE_DEPTH = 4                # folder levels shown in the tree
MAX_ENTRIES_PER_DIR = 25      # entries shown per folder before "... more"
# words in a file path that suggest which signal the file holds. Only counted, as a hint
SIGNAL_HINTS = {
    "logs": ["log"],
    "metrics": ["metric", "kpi", "prometheus", "cpu", "mem"],
    "traces": ["trace", "span", "jaeger", "zipkin", "otel"],
    "labels": ["label", "fault", "inject", "ground", "anomal", "root"],
}


def tree(root: Path, depth: int):
    """The folder tree as lines of text, with file sizes, down to 'depth' levels."""
    lines = []

    def walk(d: Path, level: int):
        if level > depth:
            return
        try:
            entries = sorted(d.iterdir(), key=lambda p: (p.is_file(), p.name))
        except PermissionError:
            return
        for i, e in enumerate(entries):
            if i == MAX_ENTRIES_PER_DIR:
                lines.append("  " * level + f"... ({len(entries) - MAX_ENTRIES_PER_DIR} more)")
                break
            size = f"  [{e.stat().st_size / 1e6:.1f} MB]" if e.is_file() else "/"
            lines.append("  " * level + e.name + size)
            if e.is_dir():
                walk(e, level + 1)

    walk(root, 0)
    return lines


def sample_file(p: Path):
    """Open one file and return its column names and first rows (tables) or its first
    lines (text). Only the first 200 rows of large files are read."""
    suf = p.suffix.lower()
    try:
        if suf == ".parquet":
            df = pd.read_parquet(p)
        elif suf in (".csv", ".tsv"):
            df = pd.read_csv(p, sep="\t" if suf == ".tsv" else ",", nrows=200, low_memory=False)
        elif suf == ".jsonl":
            df = pd.read_json(p, lines=True, nrows=200)
        elif suf == ".json":
            try:
                df = pd.read_json(p)
            except ValueError:
                with open(p) as f:
                    obj = json.load(f)
                return {"json_top_level_type": type(obj).__name__,
                        "keys_sample": list(obj)[:30] if isinstance(obj, dict) else None}
        else:
            with open(p, errors="replace") as f:
                return {"first_lines": [next(f, "").rstrip("\n") for _ in range(5)]}
        return {"columns": list(map(str, df.columns))[:60], "n_columns": int(df.shape[1]),
                "rows_read": int(len(df)),
                "head": df.head(3).astype(str).iloc[:, :10].to_dict("records")}
    except Exception as e:
        return {"error": repr(e)}


def main():
    """Walk through the folder, count files by type, sample a few, and write the report."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-dir", default="inv_out")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    by_ext = defaultdict(lambda: {"files": 0, "mb": 0.0})
    hints = defaultdict(int)
    samples = defaultdict(list)
    for dp, _, files in os.walk(root):
        for fn in files:
            p = Path(dp) / fn
            ext = p.suffix.lower() or "(none)"
            by_ext[ext]["files"] += 1
            by_ext[ext]["mb"] += p.stat().st_size / 1e6
            low = str(p.relative_to(root)).lower()
            for sig, keys in SIGNAL_HINTS.items():
                if any(k in low for k in keys):
                    hints[sig] += 1
            if (ext in TABULAR or ext in TEXT) and len(samples[ext]) < SAMPLES_PER_TYPE:
                samples[ext].append({"path": str(p.relative_to(root)), **sample_file(p)})

    report = {
        "dataset": a.name,
        "root": str(root),
        "files_by_extension": {k: {"files": v["files"], "mb": round(v["mb"], 1)} for k, v in by_ext.items()},
        "path_name_hints_count": dict(hints),
        "samples": samples,
    }
    (out / f"{a.name}_inventory.json").write_text(json.dumps(report, indent=2, default=str))
    (out / f"{a.name}_tree.txt").write_text("\n".join(tree(root, TREE_DEPTH)))
    print(f"Inventory written to {out}/{a.name}_inventory.json and {a.name}_tree.txt")


if __name__ == "__main__":
    main()
