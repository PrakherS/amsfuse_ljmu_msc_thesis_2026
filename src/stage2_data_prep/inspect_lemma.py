#!/usr/bin/env python3
"""
AMSFuse - Stage 2c, step 1: look inside the LEMMA-RCA Product Review files (scenario 20220606).

What this script does
    LEMMA-RCA stores each kind of data as a zip inside the scenario folder, and the files
    inside are large JSON dumps: logs and traces from Elasticsearch, metrics from
    Prometheus. Before writing the preparation code we need to know which fields hold
    the time, the namespace, the pod, the service and the message, how often metrics
    were sampled, and which time range each file covers. This script finds that out by
    reading a few files of each kind. It does not unzip the large inner zips.

    For logs and traces (Elasticsearch dumps) it records, from a sample of files spread
    over the zip: the record count, the field names, three example records, the namespaces
    seen and the time range of each file.
    For metrics (Prometheus) it records: every metric name per namespace, the labels of
    each series (for example pod and container), the sampling step and the time range.

How to run (Google Colab, CPU runtime)
    The scenario zip must be downloaded and unzipped first (Cell 2 of the notebook):
        data/lemma_rca/20220606/Log/Log.zip, Jaeger/Jaeger.zip, Metrics/{pod,node,servicemesh}/*.zip
    python inspect_lemma.py --root data/lemma_rca --out inv_out/lemma_inspection.json
    It takes about 5-10 minutes and reads about 1 GB from the zips.

Source
    Zheng, L. et al. (2024) LEMMA-RCA: A Large Multi-modal Multi-domain Dataset for Root
    Cause Analysis. https://huggingface.co/datasets/Lemma-RCA-NEC/Product_Review_Original
"""
import argparse
import json
import time
import zipfile
from collections import Counter
from pathlib import Path

VERSION = "1.0"
SAMPLES_PER_ZIP = 8        # how many files to open in each log or trace zip
RECORDS_TO_KEEP = 3        # example records kept per file
TEXT_LIMIT = 400           # long text values are cut to this length in the report


def say(msg):
    """Print a message with the time, so progress is easy to follow in Colab."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def flat_keys(obj, prefix="", depth=0, out=None):
    """List every field name in a nested record, for example '_source.kubernetes.pod_name'."""
    out = out if out is not None else []
    if isinstance(obj, dict) and depth < 6:
        for k, v in obj.items():
            name = f"{prefix}.{k}" if prefix else k
            out.append(name)
            flat_keys(v, name, depth + 1, out)
    elif isinstance(obj, list) and obj and depth < 6:
        flat_keys(obj[0], prefix + "[]", depth + 1, out)
    return out


def shorten(obj, depth=0):
    """Return a copy of a record with long text cut short and long lists trimmed."""
    if isinstance(obj, dict):
        return {k: shorten(v, depth + 1) for k, v in obj.items()}
    if isinstance(obj, list):
        return [shorten(v, depth + 1) for v in obj[:5]] + (["..."] if len(obj) > 5 else [])
    if isinstance(obj, str) and len(obj) > TEXT_LIMIT:
        return obj[:TEXT_LIMIT] + "..."
    return obj


def find_value(rec, names):
    """Return the first field in a record whose name ends with one of 'names'."""
    for key in flat_keys(rec):
        if any(key.lower().endswith(n) for n in names) and "[]" not in key:
            cur = rec
            for part in key.split("."):
                cur = cur.get(part) if isinstance(cur, dict) else None
            if cur is not None and not isinstance(cur, (dict, list)):
                return key, cur
    return None, None


def spread(items, n):
    """Pick n items spread evenly from first to last."""
    if len(items) <= n:
        return list(items)
    step = (len(items) - 1) / (n - 1)
    return [items[round(i * step)] for i in range(n)]


def inspect_dump_zip(path, kind):
    """Logs and traces: Elasticsearch scroll dumps, one JSON object with hits.hits[]."""
    zf = zipfile.ZipFile(path)
    members = sorted(i.filename for i in zf.infolist() if i.filename.endswith(".json"))
    folders = Counter(m.split("/")[0] for m in members)
    rep = {"zip": str(path), "files": len(members), "folders": dict(folders.most_common(40)),
           "unzipped_gb": round(sum(i.file_size for i in zf.infolist()) / 1e9, 2),
           "file_name_examples": spread(members, 10), "samples": []}
    for m in spread(members, SAMPLES_PER_ZIP):
        t0 = time.time()
        with zf.open(m) as f:
            doc = json.load(f)
        hits = doc.get("hits", {}).get("hits", []) if isinstance(doc, dict) else []
        s = {"file": m, "top_level_keys": list(doc)[:20] if isinstance(doc, dict) else str(type(doc)),
             "records": len(hits), "total_reported": doc.get("hits", {}).get("total") if isinstance(doc, dict) else None}
        if hits:
            keys = Counter()
            for h in hits[:2000]:
                keys.update(set(flat_keys(h)))
            s["field_names"] = [k for k, _ in keys.most_common(150)]
            s["examples"] = [shorten(h) for h in hits[:RECORDS_TO_KEEP]]
            ns, times, services = Counter(), [], Counter()
            for h in hits:
                _, v = find_value(h, ["namespace_name", "namespace"])
                if v is not None:
                    ns[str(v)] += 1
                _, t = find_value(h, ["@timestamp", "starttimemillis", "starttime", "timestamp"])
                if t is not None:
                    times.append(t)
                _, sv = find_value(h, ["servicename", "container_name", "app"])
                if sv is not None:
                    services[str(sv)] += 1
            s["namespaces"] = dict(ns.most_common(25))
            s["services_or_containers"] = dict(services.most_common(40))
            if times:
                s["time_first"], s["time_last"] = str(min(times)), str(max(times))
        s["seconds_to_read"] = round(time.time() - t0, 1)
        rep["samples"].append(s)
        say(f"  {kind}: {m} - {s['records']} records ({s['seconds_to_read']} s)")
    return rep


def inspect_prometheus_zip(path, kind, max_files=6):
    """Metrics: Prometheus query results, {"data": {"result": [{"metric": {...}, "values": [[t, v], ...]}]}}."""
    zf = zipfile.ZipFile(path)
    members = sorted(i.filename for i in zf.infolist() if i.filename.endswith(".json"))
    by_ns = {}
    for m in members:
        parts = m.split("/")
        ns = parts[-2] if len(parts) >= 2 else "(top)"
        metric = parts[-1].rsplit("2022", 1)[0].rstrip("_")
        by_ns.setdefault(ns, Counter())[metric] += 1
    rep = {"zip": str(path), "files": len(members),
           "unzipped_gb": round(sum(i.file_size for i in zf.infolist()) / 1e9, 2),
           "namespaces_or_folders": {ns: len(c) for ns, c in sorted(by_ns.items())},
           "metric_names_per_folder": {ns: dict(c) for ns, c in sorted(by_ns.items())},
           "file_name_examples": spread(members, 12), "samples": []}
    preferred = [m for m in members if "book-info" in m] or members
    for m in spread(preferred, max_files):
        with zf.open(m) as f:
            doc = json.load(f)
        result = doc.get("data", {}).get("result", []) if isinstance(doc, dict) else []
        s = {"file": m, "status": doc.get("status") if isinstance(doc, dict) else None,
             "result_type": doc.get("data", {}).get("resultType") if isinstance(doc, dict) else None,
             "series": len(result)}
        if result:
            label_keys = Counter()
            for r in result:
                label_keys.update(r.get("metric", {}).keys())
            s["label_keys"] = dict(label_keys)
            s["label_examples"] = [r.get("metric", {}) for r in result[:5]]
            for key in ("pod", "container", "namespace", "instance", "destination_workload", "source_workload"):
                vals = Counter(str(r.get("metric", {}).get(key)) for r in result if key in r.get("metric", {}))
                if vals:
                    s[f"values_of_{key}"] = dict(vals.most_common(30))
            v = result[0].get("values", [])
            s["points_in_first_series"] = len(v)
            if len(v) >= 2:
                s["first_point"], s["last_point"] = v[0], v[-1]
                s["step_seconds"] = round(float(v[1][0]) - float(v[0][0]), 3)
            all_t = [float(p[0]) for r in result for p in r.get("values", [])[:1] + r.get("values", [])[-1:]]
            if all_t:
                s["time_first"], s["time_last"] = min(all_t), max(all_t)
        rep["samples"].append(s)
        say(f"  {kind}: {m} - {s['series']} series")
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/lemma_rca", help="folder holding the unzipped 20220606 scenario")
    ap.add_argument("--out", default="inv_out/lemma_inspection.json")
    a = ap.parse_args()
    root = Path(a.root)
    report = {"script": f"inspect_lemma.py {VERSION}", "checked": time.strftime("%Y-%m-%d %H:%M"),
              "root": str(root), "logs": [], "traces": [], "metrics": [], "problems": []}
    jobs = [("logs", "Log/Log.zip", inspect_dump_zip), ("traces", "Jaeger/Jaeger.zip", inspect_dump_zip)]
    for group, pattern, fn in jobs:
        for p in sorted(root.rglob(pattern)):
            say(f"{group}: {p}")
            try:
                report[group].append(fn(p, group))
            except Exception as e:
                report["problems"].append(f"{p}: {e!r}")
                say(f"  FAILED - {e!r}")
    for p in sorted(root.rglob("Metrics/*/*.zip")):
        say(f"metrics: {p}")
        try:
            report["metrics"].append(inspect_prometheus_zip(p, p.parent.name))
        except Exception as e:
            report["problems"].append(f"{p}: {e!r}")
            say(f"  FAILED - {e!r}")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str))
    say(f"Done. Report saved to {out} ({len(report['problems'])} problems)")
    for p in report["problems"]:
        print("  problem:", p)


if __name__ == "__main__":
    main()
