#!/usr/bin/env python3
"""
AMSFuse - Stage 2b, step 0: look inside the LO2v2 dataset before preparing it.

What this script does
    LO2v2 is large: the full raw data (LO2v2.zip) is 65.6 GB zipped and about 640 GB
    unzipped. Before writing the preparation code, we need to know exactly how the
    files are named and what is inside them. This script finds that out WITHOUT
    downloading the big zip. A zip file keeps a list of its contents at the end, so we
    can read that list, and a few small files, over the internet.

    It records:
      1. the list of files inside each LO2v2 zip (names, sizes, file types)
      2. the first lines of a few example files: the run log, service logs from one
         normal ("correct") test and one error test, the Locust log, metric files and
         trace files
      3. the structure of LO2v2_index.json (31 MB), which lists every run and test
         with its start time, end time and file sizes

How to run (in Google Colab, CPU runtime is enough)
    pip install remotezip
    python inspect_lo2v2.py --out-dir inv_out/lo2v2

    It takes about 5-15 minutes. It downloads only the file lists (up to a few hundred MB
    for the big zip, because it holds many files) and the 31 MB index, never the data itself.
    The results are written to the folder inv_out/lo2v2.

Source
    Bakhtin, A., Nyyssölä, J., Esposito, M., Mäntylä, M. and Taibi, D. (2026)
    LO2v2: An Updated and Improved Microservice Dataset of Logs and Metrics.
    Zenodo. https://doi.org/10.5281/zenodo.18937117  (licence: CC BY 4.0)
"""
import argparse
import json
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

RECORD = "https://zenodo.org/records/18937117/files"
ZIPS = ["LO2v2.zip", "LO2v2-metrics.zip", "light-oauth2-logs.zip", "light-oauth2-metrics.zip"]
INDEX = "LO2v2_index.json"
HEAD_LINES = 25          # how many lines to keep from each example file
HEAD_BYTES = 64_000      # never read more than this from one example file


def say(msg):
    """Print a message with the time, so progress is easy to follow in Colab."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def url_of(name):
    return f"{RECORD}/{name}?download=1"


def open_zip(name, local_dir):
    """Open a zip either from a local copy (if present) or over the internet."""
    local = Path(local_dir) / name if local_dir else None
    if local and local.exists():
        import zipfile
        say(f"{name}: reading the local copy")
        return zipfile.ZipFile(local)
    from remotezip import RemoteZip
    say(f"{name}: reading the file list over the internet")
    return RemoteZip(url_of(name))


def first_lines(zf, member):
    """Read the start of one file inside a zip and return its first lines as text."""
    with zf.open(member) as f:
        raw = f.read(HEAD_BYTES)
    return raw.decode("utf-8", errors="replace").splitlines()[:HEAD_LINES]


def describe_zip(zf, name):
    """Summarise the contents of a zip: counts, sizes, file types and folder layout."""
    infos = [i for i in zf.infolist() if not i.is_dir()]
    types = Counter((Path(i.filename).suffix.lower() or "(no extension)") for i in infos)
    top = Counter(i.filename.split("/")[0] for i in infos)
    second = Counter("/".join(i.filename.split("/")[:2]) for i in infos if i.filename.count("/") >= 1)
    # file names with the run folder replaced by RUN, so the repeating pattern is easy to see
    patterns = Counter()
    for i in infos:
        parts = i.filename.split("/")
        parts = ["RUN" if p.startswith("LO2_run_") else p for p in parts]
        patterns["/".join(parts)] += 1
    return {
        "zip": name,
        "files": len(infos),
        "unzipped_gb": round(sum(i.file_size for i in infos) / 1e9, 3),
        "zipped_gb": round(sum(i.compress_size for i in infos) / 1e9, 3),
        "file_types": dict(types.most_common()),
        "top_level_entries": len(top),
        "top_level_examples": list(top)[:15],
        "second_level_examples": list(second)[:40],
        "name_patterns_most_common": patterns.most_common(80),
        "first_files": [f"{i.filename}  [{i.file_size:,} bytes]" for i in infos[:60]],
    }


def pick_examples(zf):
    """Choose a handful of small, typical files to look inside: the run log, logs from a
    normal test and an error test, the Locust log, and some metric and trace files."""
    infos = [i for i in zf.infolist() if not i.is_dir()]
    runs = sorted({i.filename.split("/")[0] for i in infos if i.filename.startswith("LO2_run_")})
    if not runs:   # zips that are not organised by run: take a few small text-like files
        small = [i for i in infos if i.file_size < 5_000_000 and Path(i.filename).suffix.lower()
                 in (".log", ".txt", ".csv", ".json", ".md", ".py", "")]
        return [i.filename for i in small[:12]], None
    run = runs[0]
    in_run = [i for i in infos if i.filename.startswith(run + "/")]
    chosen = []

    def take(pred, limit):
        for i in in_run:
            if len([c for c in chosen if pred(c)]) >= limit:
                break
            if pred(i.filename) and i.filename not in chosen and i.file_size > 0:
                chosen.append(i.filename)

    take(lambda n: n.endswith("run_log.log"), 1)
    take(lambda n: "/correct" in n.lower() and n.endswith(".log") and "locust" not in n.lower(), 3)
    take(lambda n: "/correct" not in n.lower() and "error" not in n.lower() and n.endswith(".log")
         and "locust" not in n.lower() and "run_log" not in n, 2)
    take(lambda n: "locust" in n.lower(), 1)
    take(lambda n: n.endswith("last_fetch_time.txt"), 1)
    take(lambda n: "/metrics/" in n and n.endswith(".json"), 3)
    take(lambda n: n.endswith(".csv"), 2)
    tests = sorted({i.filename.split("/")[1] for i in in_run if i.filename.count("/") >= 2})
    return chosen, {"example_run": run, "runs_in_zip": len(runs),
                    "tests_in_example_run": len(tests), "test_names": tests,
                    "files_in_example_run": len(in_run),
                    "example_run_unzipped_mb": round(sum(i.file_size for i in in_run) / 1e6, 1)}


def describe_json(obj, depth=0, max_depth=4):
    """Describe the shape of a JSON object (keys, types, list lengths) without printing it all."""
    if depth >= max_depth:
        return type(obj).__name__
    if isinstance(obj, dict):
        keys = list(obj)
        return {"type": "object", "n_keys": len(keys), "keys_sample": keys[:12],
                "first_value": describe_json(obj[keys[0]], depth + 1) if keys else None}
    if isinstance(obj, list):
        return {"type": "list", "length": len(obj),
                "first_item": describe_json(obj[0], depth + 1) if obj else None}
    return type(obj).__name__


def first_items(obj, n=2, depth=0):
    """Return a small sample of the JSON (the first n entries at each level, max 3 levels)."""
    if depth >= 3:
        return obj if not isinstance(obj, (dict, list)) else f"<{type(obj).__name__}>"
    if isinstance(obj, dict):
        return {k: first_items(obj[k], n, depth + 1) for k in list(obj)[:n]}
    if isinstance(obj, list):
        return [first_items(v, n, depth + 1) for v in obj[:n]]
    return obj


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="inv_out/lo2v2")
    ap.add_argument("--local-dir", default=None,
                    help="optional folder that already holds some of the zips (they are then read from disk)")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = {"source": "https://doi.org/10.5281/zenodo.18937117", "checked": time.strftime("%Y-%m-%d %H:%M"),
              "zips": [], "examples": [], "index": None, "problems": []}

    # 1 and 2: file lists and example files of each zip
    for name in ZIPS:
        try:
            zf = open_zip(name, a.local_dir)
            info = describe_zip(zf, name)
            members, run_info = pick_examples(zf)
            info["run_layout"] = run_info
            report["zips"].append(info)
            say(f"{name}: {info['files']:,} files, {info['unzipped_gb']} GB unzipped")
            for m in members:
                try:
                    report["examples"].append({"zip": name, "file": m, "first_lines": first_lines(zf, m)})
                except Exception as e:     # one unreadable example should not stop the rest
                    report["problems"].append(f"{name}: could not read {m}: {e!r}")
        except Exception as e:
            report["problems"].append(f"{name}: {e!r}")
            say(f"{name}: FAILED - {e!r}")

    # 3: the index file (31 MB), downloaded in full because it is small
    try:
        idx_path = out / INDEX
        if not idx_path.exists():
            say(f"downloading {INDEX} (31 MB)")
            urllib.request.urlretrieve(url_of(INDEX), idx_path)
        idx = json.loads(idx_path.read_text())
        report["index"] = {"shape": describe_json(idx), "sample": first_items(idx)}
        idx_path.unlink()      # the sample above is enough, so the 31 MB copy is not kept
        say(f"{INDEX}: structure recorded")
    except Exception as e:
        report["problems"].append(f"{INDEX}: {e!r}")
        say(f"{INDEX}: FAILED - {e!r}")

    (out / "lo2v2_inspection.json").write_text(json.dumps(report, indent=1, default=str))
    say(f"Done. Report saved to {out / 'lo2v2_inspection.json'} "
        f"({len(report['examples'])} example files, {len(report['problems'])} problems)")
    if report["problems"]:
        print("Problems:", *report["problems"], sep="\n  ")


if __name__ == "__main__":
    sys.exit(main())
