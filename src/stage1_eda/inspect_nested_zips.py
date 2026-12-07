#!/usr/bin/env python3
"""
AMSFuse - Stage 1: look inside the zip files in a dataset folder without unzipping them.

LEMMA-RCA stores its logs, traces and metrics as zip files inside other zip files.
For every .zip under --root this script records: the number of files inside, their
total size once unzipped, the file types, the first 30 file names, and the first 15
lines of up to 3 sample files (CSV, JSON, log or text). It looks one level into zips
inside zips. It also copies out the text of any README.pptx slides.

Usage
    python inspect_nested_zips.py --root data/lemma_rca --out inv_out/lemma_rca_nested.json
"""
import argparse, io, json, zipfile
from collections import Counter
from pathlib import Path

# file types whose first lines are shown. "" means a file with no extension
TEXTLIKE = (".csv", ".json", ".log", ".txt", ".jsonl", ".tsv", ".yaml", ".yml", "")


def head_lines(zf, name, n=15, max_bytes=20000):
    """The first n lines of one file inside a zip. At most max_bytes are read."""
    with zf.open(name) as f:
        raw = f.read(max_bytes)
    return raw.decode("utf-8", errors="replace").splitlines()[:n]


def inspect_zip(zf, label, depth=0):
    """Summarise one zip. A zip found inside it is opened in memory and summarised too,
    one level deep only, and only if it is smaller than 1 GB."""
    infos = [i for i in zf.infolist() if not i.is_dir()]
    exts = Counter(Path(i.filename).suffix.lower() or "(none)" for i in infos)
    rep = {"zip": label, "members": len(infos),
           "uncompressed_mb": round(sum(i.file_size for i in infos) / 1e6, 1),
           "by_extension": dict(exts.most_common()),
           "first_members": [f"{i.filename}  [{i.file_size / 1e6:.2f} MB]" for i in infos[:30]],
           "samples": [], "inner_zips": []}
    shown = 0
    for i in infos:
        suf = Path(i.filename).suffix.lower()
        if suf == ".zip" and depth < 1:
            with zf.open(i.filename) as f:
                data = f.read() if i.file_size < 1e9 else None
            if data:
                rep["inner_zips"].append(inspect_zip(zipfile.ZipFile(io.BytesIO(data)), i.filename, depth + 1))
        elif suf in TEXTLIKE and shown < 3:
            rep["samples"].append({"member": i.filename, "first_lines": head_lines(zf, i.filename)})
            shown += 1
    return rep


def pptx_text(path):
    """All text and table rows on the slides of a PowerPoint file, slide by slide."""
    try:
        from pptx import Presentation
    except ImportError:
        return ["python-pptx not installed (pip install python-pptx)"]
    out = []
    for k, slide in enumerate(Presentation(path).slides, 1):
        for shp in slide.shapes:
            if shp.has_text_frame and shp.text_frame.text.strip():
                out.append(f"[slide {k}] {shp.text_frame.text.strip()}")
            if getattr(shp, "has_table", False) and shp.has_table:
                for r in shp.table.rows:
                    out.append(f"[slide {k} table] " + " | ".join(c.text for c in r.cells))
    return out


def main():
    """Inspect every zip under --root, read any README files, and write the report."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(a.root)
    report = {"root": str(root), "zips": [], "readme_md": None, "readme_pptx": []}
    for z in sorted(root.rglob("*.zip")):
        print("inspecting", z)
        try:
            report["zips"].append(inspect_zip(zipfile.ZipFile(z), str(z.relative_to(root))))
        except Exception as e:
            report["zips"].append({"zip": str(z.relative_to(root)), "error": repr(e)})
    for md in root.rglob("README.md"):
        report["readme_md"] = md.read_text(errors="replace")[:5000]
    for p in root.rglob("*.pptx"):
        report["readme_pptx"] += pptx_text(p)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=1))
    print("written", a.out)


if __name__ == "__main__":
    main()
