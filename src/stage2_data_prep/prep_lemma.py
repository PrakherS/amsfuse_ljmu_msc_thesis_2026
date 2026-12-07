#!/usr/bin/env python3
"""
AMSFuse - Stage 2c, step 2: prepare LEMMA-RCA Product Review, scenario 20220606.

What this scenario is
    Bookinfo, a small online book shop (productpage, details, reviews v1-v3, ratings v1-v2,
    mongodb), running on an OpenShift cluster with Istio. About 49 hours were recorded,
    from 3 June 2022 09:30 UTC. On 4 June 2022 at 09:30 UTC heavy outside traffic (like a
    DDoS attack) was started. It made reviews-v2 and reviews-v3 run out of memory, so the
    product page returned HTTP 503 errors. (The README slides give these times in Japan
    time, UTC+9: 3 June 18:30 and 4 June 18:30. The data starts at exactly 09:30 UTC.)

    In this project every second from the start of the extra load counts as faulty
    (label 1) and every second before it as normal (label 0). The whole scenario is one
    long incident, so it is used as a single-incident case study, not for statistics.

What this script produces (the same layout as RCAEval and LO2v2, one "case")
    In <out-dir>/20220606/:
      metrics_tensor.npz    X[second, service, kind] scaled, M = 1 where observed.
                            Kinds as RCAEval: cpu and mem are filled from the pod metrics,
                            workload and error (5xx answers) from Istio's request counts,
                            if those files hold data.
      metrics_extra.npz     network bytes and packets in and out, plus the Istio metrics
                            that hold data (one per metric name), same scaling
      labels.parquet        label for every second (0 before the extra load, 1 after)
      logs_tpl.parquet      second, service, template, level, count (after "finalise")
      traces_svc.parquet    second, service: spans, p50 and p90 duration, errors
      traces_edge.parquet   second, caller, callee: calls, mean duration
      windows_{10,30,60}s.parquet, layout.json, meta.json
    In <out-dir>/: templates.parquet (Drain templates)

How to run (Google Colab, CPU runtime). The scenario must be downloaded and its outer zip
unzipped first (notebook Cell 2): <data>/20220606/Log/Log.zip, Jaeger/Jaeger.zip, Metrics/...
    python prep_lemma.py extract  --root /content/data/lemma_rca --out-dir <Drive>/processed/lemma
    python prep_lemma.py finalise --out-dir <Drive>/processed/lemma
    python prep_lemma.py report   --out-dir <Drive>/processed/lemma --report-dir <Drive>/reports/stage2c
For a quick test first, add --max-groups 1 to "extract" and use a test folder.
"extract" reads the large zips piece by piece and saves each finished piece to Drive, so
after a disconnect it carries on with the pieces that are still missing.

Design choices (explained in Chapter 3)
    - Only the book-info namespace is kept. The cluster's own system logs (infra-* folders)
      and the other demo applications on the same cluster are left out.
    - Services are named by deployment and version (reviews-v2), because the fault hit
      reviews-v2 and reviews-v3 but not reviews-v1.
    - Scaling uses the first hour (3,600 s) of the recording, which is long before the
      fault. RCAEval uses 300 s because its cases last only 24 minutes. Windows inside the
      first hour are not used.
    - Models never see time. Within one incident, time alone predicts the label, exactly
      as in RCAEval, so the time-only control in the report is expected to be 1.0.

Source
    Zheng, L., Chen, Z., Wang, D., Deng, C., Matsuoka, R. and Chen, H. (2024) LEMMA-RCA: A
    Large Multi-modal Multi-domain Dataset for Root Cause Analysis.
    https://huggingface.co/datasets/Lemma-RCA-NEC/Product_Review_Original
"""
import argparse
import json
import re
import sys
import time
import traceback
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import prep_rcaeval as rc       # Stage 2a: shared scaling, log masking, Drain

VERSION = "1.0.1"
SCENARIO = "20220606"
NAMESPACE = "book-info"
T_START = 1654248600            # 3 June 2022 09:30 UTC, first second of the pod metrics
FAULT_START = 1654335000        # 4 June 2022 09:30 UTC, start of the extra load (label 1 from here)
BASELINE_S = 3600               # the first hour is used for scaling
KINDS = rc.KINDS
WINDOWS = [10, 30, 60]
STRIDE = {10: 5, 30: 10, 60: 20}

# pod metric file name (without date) -> where it goes: a RCAEval kind or an extra name
POD_METRICS = {"cpu_usage": "cpu", "memory_usage": "mem",
               "received_bandwidth": "x:net_rx_bytes", "transmit_bandwidth": "x:net_tx_bytes",
               "rate_received_packets": "x:net_rx_packets", "rate_transmitted_packets": "x:net_tx_packets"}
# the Istio request count fills the RCAEval "workload" kind (if it holds data)
ISTIO_WORKLOAD = "Incoming_Requests_by_Source_And_Response_Code"

# Python services log as LEVEL:logger:message, for example "DEBUG:urllib3.connectionpool:..."
PY_LOG = re.compile(r"^(?P<lvl>DEBUG|INFO|WARNING|WARN|ERROR|CRITICAL):(?P<logger>[\w.]+):\s?")
BRACKET_DATE = re.compile(r"\[\d{1,2}/\w{3}/\d{4}[: ]\d{2}:\d{2}:\d{2}(?: \w+)?\]\s*")   # [03/Jun/2022 09:33:37]
POD_SERVICE = re.compile(r"^(?P<svc>.+?-v\d+)-[a-z0-9]+-[a-z0-9]+$")                    # reviews-v2-5d8f8b6775-dklkv
FILE_TAIL = re.compile(r"_?\d{8}_\d{6}_\d+\.json$")                                   # _20220606_112044_0.json
NODE_ID_POD = re.compile(r"~(?P<pod>[a-z0-9-]+-v\d+-[a-z0-9]+-[a-z0-9]+)\.book-info~")
RUNLOG = []


def log(msg):
    """Print a message with the time and keep it for the step log file."""
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    RUNLOG.append(line)


def service_of_pod(pod: str) -> str:
    """'reviews-v2-5d8f8b6775-dklkv' -> 'reviews-v2'. Other names are returned unchanged."""
    m = POD_SERVICE.match(str(pod))
    return m.group("svc") if m else str(pod)


def to_epoch(ts) -> float:
    """'2022-06-03T09:33:38.005170+00:00' -> seconds since 1970 (UTC)."""
    return pd.Timestamp(ts).timestamp()


def split_lemma_line(msg: str):
    """Split one Bookinfo log message into (level, body). Python services write
    'LEVEL:logger:message'. Other lines go through the same header rules as RCAEval.
    Dates inside access-log lines are removed so they do not create new templates."""
    m = PY_LOG.match(msg)
    if m:
        lvl = rc.LEVEL_NORM.get(m["lvl"], m["lvl"])
        return lvl, f'{m["logger"]}: {msg[m.end():]}'.strip()
    lvl, body = rc.split_header(msg)
    return lvl, BRACKET_DATE.sub("", body).strip()


def metric_name(file_name: str, prefix: str) -> str:
    """'book-info_cpu_usage20220606_112044_0.json' with prefix 'book-info' -> 'cpu_usage'."""
    name = file_name.split("/")[-1][len(prefix) + 1:]
    return FILE_TAIL.sub("", name)


def parts_dir(out):
    p = Path(out) / SCENARIO / "_parts"
    p.mkdir(parents=True, exist_ok=True)
    return p


# ===================================================================== extract: logs
def extract_logs(root, out, force, max_groups=None):
    """Read the application log files (app-* folders) one folder at a time, keep book-info
    lines, and count them per second, service, level and masked message. Each finished
    folder is saved as one part file, so the work can carry on after a disconnect."""
    zpath = next(Path(root).rglob("Log/Log.zip"))
    zf = zipfile.ZipFile(zpath)
    members = sorted(i.filename for i in zf.infolist() if i.filename.startswith("app-") and i.filename.endswith(".json"))
    folders = sorted({m.split("/")[0] for m in members})[:max_groups]
    log(f"logs: {len(members)} application files in {len(folders)} folders (infra-* folders are skipped)")
    pdir = parts_dir(out)
    mask_cache = {}
    T = int((FAULT_START - T_START) * 2.2)          # generous upper bound for the recording length
    for k, folder in enumerate(folders, 1):
        part = pdir / f"logs_{folder}.parquet"
        if part.exists() and not force:
            log(f"  logs {k}/{len(folders)} {folder}: already done")
            continue
        t0 = time.time()
        counts, stats = Counter(), Counter()
        for m in [x for x in members if x.startswith(folder + "/")]:
            with zf.open(m) as f:
                hits = json.load(f).get("hits", {}).get("hits", [])
            for h in hits:
                s = h.get("_source", {})
                kube = s.get("kubernetes", {})
                stats["records"] += 1
                if kube.get("namespace_name") != NAMESPACE:
                    continue
                stats["book_info"] += 1
                msg = str(s.get("message") or "").strip()
                if not msg:
                    stats["empty"] += 1
                    continue
                try:
                    sec = int(to_epoch(s["@timestamp"])) - T_START
                except Exception:
                    stats["bad_time"] += 1
                    continue
                if sec < 0 or sec >= T:
                    stats["outside"] += 1
                    continue
                svc = service_of_pod(kube.get("pod_name", kube.get("container_name", "unknown")))
                container = str(kube.get("container_name", ""))
                lvl, body = split_lemma_line(msg)
                if container == "istio-proxy":       # the sidecar's access log, kept apart from the app's own lines
                    body = "istio-proxy " + body
                masked = mask_cache.get(body)
                if masked is None:
                    masked = rc.mask_log(body)
                    if len(mask_cache) > 500_000:
                        mask_cache.clear()
                    mask_cache[body] = masked
                counts[(sec, svc, lvl, masked)] += 1
                stats["log_lines_kept"] += 1
        df = pd.DataFrame([(a, b, c, d, n) for (a, b, c, d), n in counts.items()],
                          columns=["sec", "svc", "lvl", "masked", "n"])
        df["sec"] = df["sec"].astype(np.int32)
        df["n"] = df["n"].astype(np.int32)
        df.to_parquet(part, index=False)
        (pdir / f"logs_{folder}.json").write_text(json.dumps(dict(stats)))
        log(f"  logs {k}/{len(folders)} {folder}: {stats['records']:,} records, {stats['log_lines_kept']:,} book-info lines kept "
            f"({time.time() - t0:.0f} s)")


# =================================================================== extract: traces
def extract_traces(root, out, force, max_groups=None, chunk=50):
    """Read the trace files in groups of 50, keep book-info spans, and summarise them per
    second and service (count, p50 and p90 duration, errors) and per caller-callee pair."""
    zpath = next(Path(root).rglob("Jaeger/Jaeger.zip"))
    zf = zipfile.ZipFile(zpath)
    members = sorted(i.filename for i in zf.infolist() if i.filename.endswith(".json"))
    groups = [members[i:i + chunk] for i in range(0, len(members), chunk)][:max_groups]
    log(f"traces: {len(members)} files in {len(groups)} groups")
    pdir = parts_dir(out)
    for k, group in enumerate(groups, 1):
        part = pdir / f"traces_{k:03d}.parquet"
        if part.exists() and not force:
            log(f"  traces {k}/{len(groups)}: already done")
            continue
        t0 = time.time()
        rows, stats = [], Counter()
        for m in group:
            with zf.open(m) as f:
                hits = json.load(f).get("hits", {}).get("hits", [])
            svc_of_span = {}
            spans = []
            for h in hits:
                s = h.get("_source", {})
                stats["spans"] += 1
                name = str(s.get("process", {}).get("serviceName", ""))
                if not name.endswith("." + NAMESPACE) and name != "istio-ingressgateway":
                    continue
                tags = {t.get("key"): t.get("value") for t in s.get("tags", [])}
                pod = NODE_ID_POD.search(str(tags.get("node_id", "")))
                svc = service_of_pod(pod.group("pod")) if pod else name.split(".")[0]
                code = pd.to_numeric(tags.get("http.status_code"), errors="coerce")
                err = bool(str(tags.get("error", "")).lower() == "true" or (code == code and code >= 500))
                ref = (s.get("references") or [{}])[0].get("spanID")
                svc_of_span[s.get("spanID")] = svc
                spans.append((int(s.get("startTime", 0)) / 1e6, svc, float(s.get("duration", np.nan)), err, ref))
                stats["spans_kept"] += 1
            for start, svc, dur, err, ref in spans:
                rows.append((int(start) - T_START, svc, dur, err, svc_of_span.get(ref)))
        d = pd.DataFrame(rows, columns=["sec", "svc", "dur", "err", "src"])
        d = d[(d["sec"] >= 0) & d["dur"].notna()]
        stats["with_parent_found"] = int(d["src"].notna().sum())
        d["sec"] = d["sec"].astype(np.int32)
        d.to_parquet(part, index=False)
        (pdir / f"traces_{k:03d}.json").write_text(json.dumps(dict(stats)))
        log(f"  traces {k}/{len(groups)}: {stats['spans']:,} spans, {stats['spans_kept']:,} book-info kept ({time.time() - t0:.0f} s)")


# ================================================================== extract: metrics
def read_prometheus(zf, member):
    """One Prometheus file -> list of (labels, times, values)."""
    with zf.open(member) as f:
        doc = json.load(f)
    out = []
    for r in doc.get("data", {}).get("result", []):
        v = r.get("values", [])
        if v:
            a = np.array(v, dtype=float)
            out.append((r.get("metric", {}), a[:, 0], a[:, 1]))
    return out


def extract_metrics(root, out, force):
    """Read the book-info pod metrics (every second) and the Istio metrics, and save them
    as one long table: second, service, metric name, value."""
    pdir = parts_dir(out)
    part = pdir / "metrics.parquet"
    if part.exists() and not force:
        log("metrics: already done")
        return
    rows, stats = [], Counter()
    pz = zipfile.ZipFile(next(Path(root).rglob("Metrics/pod/*.zip")))
    for m in sorted(i.filename for i in pz.infolist() if f"/{NAMESPACE}/" in i.filename and i.filename.endswith(".json")):
        name = metric_name(m, NAMESPACE)
        if name not in POD_METRICS:
            continue
        for labels, t, v in read_prometheus(pz, m):
            svc = service_of_pod(labels.get("pod", "unknown"))
            rows.append(pd.DataFrame({"sec": (t - T_START).astype(np.int64), "svc": svc, "metric": name, "value": v}))
            stats[f"pod:{name}"] += len(t)
    iz_path = next(iter(Path(root).rglob("Metrics/servicemesh/*.zip")), None)
    if iz_path:
        iz = zipfile.ZipFile(iz_path)
        for m in sorted(i.filename for i in iz.infolist() if i.filename.endswith(".json")):
            svc = m.split("/")[-2]                              # folder = deployment-version, e.g. details-v1
            name = metric_name(m, svc)
            series = read_prometheus(iz, m)
            stats[f"istio_files:{name}"] += 1
            if not series:
                stats[f"istio_empty_files:{name}"] += 1
                continue
            # Several series per file (one per source, response code, ...). Counts and bytes
            # are added up per second. Durations and success rates are averaged instead.
            how = "mean" if ("Duration" in name or "Rate" in name) else "sum"
            parts = [(name, series)]
            if name == ISTIO_WORKLOAD:                         # requests answered with a 5xx code = errors
                bad = [x for x in series if str(x[0].get("response_code", "")).startswith("5")]
                parts.append(("errors_5xx", bad or [(None, series[0][1], np.zeros_like(series[0][2]))]))
            for nm, ser in parts:
                t_all = np.concatenate([t for _, t, _ in ser])
                v_all = np.concatenate([v for _, _, v in ser])
                g = pd.DataFrame({"sec": (t_all - T_START).astype(np.int64), "value": v_all})
                g = g.groupby("sec")["value"].agg(how).reset_index()
                g["svc"], g["metric"] = svc, "istio:" + nm
                rows.append(g[["sec", "svc", "metric", "value"]])
                stats[f"istio:{nm}"] += len(g)
    d = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["sec", "svc", "metric", "value"])
    d = d[d["sec"] >= 0]
    d.to_parquet(part, index=False)
    (pdir / "metrics.json").write_text(json.dumps(dict(stats)))
    log(f"metrics: {len(d):,} values, {d['metric'].nunique()} metric names, {d['svc'].nunique()} services")


def run_extract(args):
    t0 = time.time()
    extract_metrics(args.root, args.out_dir, args.force)
    extract_traces(args.root, args.out_dir, args.force, args.max_groups)
    extract_logs(args.root, args.out_dir, args.force, args.max_groups)
    log(f"extract finished in {(time.time() - t0) / 60:.1f} minutes")
    (Path(args.out_dir) / f"extract_log_{time.strftime('%Y%m%d_%H%M%S')}.txt").write_text("\n".join(RUNLOG))


# ======================================================================= finalise
def run_finalise(args):
    out = Path(args.out_dir)
    cdir, pdir = out / SCENARIO, parts_dir(out)
    rec = {"case": SCENARIO, "system": "lemma", "namespace": NAMESPACE, "t0": T_START,
           "fault_start": FAULT_START, "inject_sec": FAULT_START - T_START, "baseline_s": BASELINE_S,
           "prep_version": VERSION}
    # ---- metrics
    met = pd.read_parquet(pdir / "metrics.parquet")
    T = int(met.loc[met["metric"].isin(POD_METRICS), "sec"].max()) + 1
    rec["n_seconds"] = T
    services = sorted(s for s in met["svc"].unique() if s != "unknown")
    istio_names = sorted(n for n in met["metric"].unique() if str(n).startswith("istio:"))
    extra = [v[2:] for v in POD_METRICS.values() if v.startswith("x:")] + [n for n in istio_names if n not in ("istio:" + ISTIO_WORKLOAD, "istio:errors_5xx")]
    slots = {v: ("k", KINDS.index(v)) for v in ("cpu", "mem")}
    if "istio:" + ISTIO_WORKLOAD in istio_names:
        slots["istio:" + ISTIO_WORKLOAD] = ("k", KINDS.index("workload"))
        slots["istio:errors_5xx"] = ("k", KINDS.index("error"))
    raw_k = np.full((T, len(services), len(KINDS)), np.nan)
    raw_x = np.full((T, len(services), len(extra)), np.nan)
    met = met[met["sec"] < T]
    for (svc, metric), g in met.groupby(["svc", "metric"]):
        if svc not in services:
            continue
        si = services.index(svc)
        target = POD_METRICS.get(metric, metric)
        if target in slots:
            raw_k[g["sec"].to_numpy(), si, slots[target][1]] = g["value"].to_numpy()
        elif target.startswith("x:") and target[2:] in extra:
            raw_x[g["sec"].to_numpy(), si, extra.index(target[2:])] = g["value"].to_numpy()
        elif target in extra:
            raw_x[g["sec"].to_numpy(), si, extra.index(target)] = g["value"].to_numpy()
    for name, raw, fname in (("kinds", raw_k, "metrics_tensor.npz"), ("extra", raw_x, "metrics_extra.npz")):
        observed = np.isfinite(raw)
        flat = pd.DataFrame(raw.reshape(T, -1)).ffill(limit=rc.FFILL_LIMIT_S).to_numpy()
        scaled, _, _ = rc.robust_scale(flat, flat[:BASELINE_S])
        scaled = np.where(np.isfinite(scaled), scaled, 0.0).reshape(raw.shape)
        np.savez_compressed(cdir / fname, X=scaled.astype(np.float16), M=observed.astype(np.uint8))
        # share of seconds with a real value, per kind, over the services that have that kind at all
        labels = KINDS if name == "kinds" else extra
        rec[f"metric_{name}_observed_share"] = {
            k: round(float(observed[:, observed[:, :, j].any(axis=0), j].mean()), 4)
            for j, k in enumerate(labels) if observed[:, :, j].any()}
    rec["kinds_filled"] = [k for k in KINDS if (raw_k[:, :, KINDS.index(k)] == raw_k[:, :, KINDS.index(k)]).any()]
    rec["extra_kinds"] = extra
    # ---- labels
    lab = pd.DataFrame({"sec": np.arange(T)})
    lab["label"] = (lab["sec"] >= rec["inject_sec"]).astype(np.int8)
    lab.to_parquet(cdir / "labels.parquet", index=False)
    # ---- traces
    tparts = sorted(pdir.glob("traces_*.parquet"))
    if tparts:
        d = pd.concat([pd.read_parquet(p) for p in tparts], ignore_index=True)
        d = d[d["sec"] < T]
        g = d.groupby(["sec", "svc"])["dur"]
        tsvc = pd.DataFrame({"n": g.size(), "p50": g.median(), "p90": g.quantile(0.9),
                             "n_err": d.groupby(["sec", "svc"])["err"].sum().astype(np.int32)}).reset_index()
        e = d[d["src"].notna() & (d["src"] != d["svc"])]
        ge = e.groupby(["sec", "src", "svc"])["dur"]
        tedge = pd.DataFrame({"n": ge.size(), "mean_dur": ge.mean()}).reset_index().rename(columns={"svc": "dst"})
        s_idx = {s: i for i, s in enumerate(services)}
        tsvc["svc_id"] = tsvc["svc"].map(s_idx).fillna(-1).astype(np.int16)
        tedge["src_id"] = tedge["src"].map(s_idx).fillna(-1).astype(np.int16)
        tedge["dst_id"] = tedge["dst"].map(s_idx).fillna(-1).astype(np.int16)
        tsvc.to_parquet(cdir / "traces_svc.parquet", index=False)
        tedge.to_parquet(cdir / "traces_edge.parquet", index=False)
        rec.update(trace_spans_kept=int(len(d)), trace_spans_with_parent=int(d["src"].notna().sum()),
                   trace_services=sorted(d["svc"].unique().tolist()),
                   trace_edges=int(tedge[["src", "dst"]].drop_duplicates().shape[0]))
    # ---- logs: Drain templates
    lparts = sorted(pdir.glob("logs_*.parquet"))
    L = pd.concat([pd.read_parquet(p) for p in lparts], ignore_index=True)
    L = L[L["sec"] < T].groupby(["sec", "svc", "lvl", "masked"], sort=False)["n"].sum().reset_index()
    order = L.sort_values("sec", kind="stable")["masked"].drop_duplicates().tolist()
    log(f"Drain on {len(order):,} unique masked log messages")
    mapping, table = rc.drain_templates(order)
    L["tpl_id"] = L["masked"].map(mapping).astype(np.int32)
    s_idx = {s: i for i, s in enumerate(services)}
    L["svc_id"] = L["svc"].map(s_idx).fillna(-1).astype(np.int16)
    L.groupby(["sec", "svc_id", "tpl_id", "lvl"], sort=True)["n"].sum().reset_index().to_parquet(cdir / "logs_tpl.parquet", index=False)
    table["total_count"] = table["tpl_id"].map(L.groupby("tpl_id")["n"].sum()).fillna(0).astype(np.int64)
    table.to_parquet(out / "templates.parquet", index=False)
    rec.update(log_lines_kept=int(L["n"].sum()), log_masked_unique=len(order), log_templates=int(len(table)),
               log_services=sorted(L["svc"].unique().tolist()),
               log_level_counts={k: int(v) for k, v in L.groupby("lvl")["n"].sum().items()})
    log(f"{len(table):,} templates")
    # ---- windows
    win = {}
    for W in WINDOWS:
        rows = []
        for s in range(BASELINE_S, T - W + 1, STRIDE[W]):
            e = s + W
            rows.append((SCENARIO, s, e, int(e > rec["inject_sec"]), int(s < rec["inject_sec"] < e)))
        w = pd.DataFrame(rows, columns=["case", "start", "end", "label", "transition"])
        w.to_parquet(cdir / f"windows_{W}s.parquet", index=False)
        win[W] = {"windows": int(len(w)), "label_1": int(w["label"].sum()), "transition": int(w["transition"].sum())}
    stats = {}
    for p in sorted(pdir.glob("*.json")):
        for k, v in json.loads(p.read_text()).items():
            stats[k] = stats.get(k, 0) + v
    rec["extract_counts"] = stats
    rec["window_counts"] = win
    rec["services"] = services
    (cdir / "meta.json").write_text(json.dumps(rec, indent=1, default=str))
    (out / "layout.json").write_text(json.dumps({"system": "lemma", "services": services, "kinds": KINDS,
                                                  "extra_kinds": extra, "baseline_s": BASELINE_S,
                                                  "windows": WINDOWS, "stride": STRIDE, "window_counts": win,
                                                  "log_templates": int(len(table)), "prep_version": VERSION}, indent=1))
    log(f"finalised: {T:,} seconds, {len(services)} services, windows {win}")
    (out / f"finalise_log_{time.strftime('%Y%m%d_%H%M%S')}.txt").write_text("\n".join(RUNLOG))


# ========================================================================= report
def run_report(args):
    out, rep = Path(args.out_dir), Path(args.report_dir)
    rep.mkdir(parents=True, exist_ok=True)
    cdir = out / SCENARIO
    meta = json.loads((cdir / "meta.json").read_text())
    st = meta["extract_counts"]
    rows = [("Case", "seconds recorded", meta["n_seconds"], f"{meta['n_seconds'] / 3600:.1f} hours"),
            ("Case", "seconds before the fault (normal)", meta["inject_sec"], ""),
            ("Case", "seconds after the fault starts", meta["n_seconds"] - meta["inject_sec"], ""),
            ("Layout", "services", len(meta["services"]), ", ".join(meta["services"])),
            ("Metrics", "RCAEval kinds filled", ", ".join(meta["kinds_filled"]), ""),
            ("Metrics", "extra metrics", len(meta["extra_kinds"]), ", ".join(meta["extra_kinds"])),
            ]
    rows += [("Metrics", f"seconds with a value: {k} (%)", round(100 * v, 2), "")
             for part in ("kinds", "extra") for k, v in meta.get(f"metric_{part}_observed_share", {}).items()]
    rows += [("Metrics", f"Istio {k.split(':', 1)[1]}: files / empty", st.get(k, 0), st.get(k.replace("istio_files", "istio_empty_files"), 0))
             for k in sorted(st) if k.startswith("istio_files:")]
    rows += [("Logs", "application log records read", st.get("records", 0), "app-* folders only"),
             ("Logs", "book-info records", st.get("book_info", 0), ""),
             ("Logs", "book-info lines kept", meta.get("log_lines_kept", 0), ""),
             ("Logs", "empty / bad time / outside the recording", f"{st.get('empty', 0)} / {st.get('bad_time', 0)} / {st.get('outside', 0)}", ""),
             ("Logs", "unique masked messages -> Drain templates", f"{meta.get('log_masked_unique', 0):,} -> {meta.get('log_templates', 0):,}", ""),
             ("Logs", "services with logs", len(meta.get("log_services", [])), ", ".join(meta.get("log_services", [])))]
    rows += [("Logs", f"lines with level {k} (%)", round(100 * v / max(sum(meta["log_level_counts"].values()), 1), 3), "")
             for k, v in sorted(meta.get("log_level_counts", {}).items(), key=lambda kv: -kv[1])]
    rows += [("Traces", "spans read", st.get("spans", 0), ""), ("Traces", "book-info spans kept", meta.get("trace_spans_kept", 0), ""),
             ("Traces", "spans whose parent was found (%)", round(100 * meta.get("trace_spans_with_parent", 0) / max(meta.get("trace_spans_kept", 1), 1), 2), "parents in another file are not found"),
             ("Traces", "service edges", meta.get("trace_edges", 0), ", ".join(meta.get("trace_services", [])))]
    for W, c in meta["window_counts"].items():
        rows.append(("Windows", f"{W}s windows", c["windows"], f"label 1 share {100 * c['label_1'] / max(c['windows'], 1):.1f}%, {c['transition']} transition"))
    report = pd.DataFrame(rows, columns=["signal", "item", "value", "note"])
    report.to_csv(rep / "lemma_prep_report.csv", index=False)
    w = pd.read_parquet(cdir / "windows_30s.parquet")
    checks = pd.DataFrame([
        {"check": "windows inside the scaling baseline (first hour)", "value": int((w["start"] < BASELINE_S).sum()), "expected": 0},
        {"check": "time-only control AUC (window start)", "value": round(rc.auc(w["label"], w["start"]), 3),
         "expected": "1.0: one incident, so time gives the label away; time is never a model input"}])
    checks.to_csv(rep / "lemma_leakage_checks.csv", index=False)
    # how each signal changes after the fault, for the case-study chapter
    X = np.load(cdir / "metrics_tensor.npz")["X"].astype(np.float32)
    inj = meta["inject_sec"]
    change = []
    for i, s in enumerate(meta["services"]):
        for j, k in enumerate(KINDS):
            a, b = X[BASELINE_S:inj, i, j], X[inj:, i, j]
            if np.abs(a).sum() + np.abs(b).sum() > 0:
                change.append({"service": s, "kind": k, "mean_before": round(float(a.mean()), 3), "mean_after": round(float(b.mean()), 3)})
    pd.DataFrame(change).to_csv(rep / "lemma_metric_change.csv", index=False)
    if (cdir / "traces_svc.parquet").exists():
        t = pd.read_parquet(cdir / "traces_svc.parquet")
        t["after"] = t["sec"] >= inj
        t.groupby(["svc", "after"]).agg(spans=("n", "sum"), p90_median=("p90", "median"), errors=("n_err", "sum")).reset_index().to_csv(rep / "lemma_trace_change.csv", index=False)
    # Activity every 10 minutes, to check by eye that the change really starts at the fault
    # time written in the README (this is how the time zone of the README was checked).
    bins = np.arange(meta["n_seconds"]) // 600
    tl = pd.DataFrame({"minute": np.unique(bins) * 10})
    tl["log_lines"] = tl["minute"].map(pd.read_parquet(cdir / "logs_tpl.parquet").assign(b=lambda d: d["sec"] // 600 * 10)
                                       .groupby("b")["n"].sum()).fillna(0).astype(int)
    if (cdir / "traces_svc.parquet").exists():
        t = pd.read_parquet(cdir / "traces_svc.parquet").assign(b=lambda d: d["sec"] // 600 * 10)
        tl["spans"] = tl["minute"].map(t.groupby("b")["n"].sum()).fillna(0).astype(int)
        tl["span_errors"] = tl["minute"].map(t.groupby("b")["n_err"].sum()).fillna(0).astype(int)
    for j, k in enumerate(KINDS):
        if k in meta["kinds_filled"]:
            tl[f"{k}_mean_scaled"] = pd.Series(X[:, :, j].mean(axis=1)).groupby(bins).mean().round(3).to_numpy()
    tl["utc_time"] = pd.to_datetime(T_START + tl["minute"] * 60, unit="s").astype(str)
    tl["after_fault"] = (tl["minute"] * 60 >= inj).astype(int)
    tl.to_csv(rep / "lemma_timeline_10min.csv", index=False)
    (rep / "lemma_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    log(f"Report written to {rep}")
    print(report.to_string(index=False))
    print(checks.to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["extract", "finalise", "report"])
    ap.add_argument("--root", default="/content/data/lemma_rca", help="folder holding the unzipped 20220606 scenario")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--report-dir", default=None)
    ap.add_argument("--force", action="store_true", help="redo pieces that are already done")
    ap.add_argument("--max-groups", type=int, default=None,
                    help="quick test: read only this many log folders and trace groups")
    a = ap.parse_args()
    if a.step == "extract":
        run_extract(a)
    elif a.step == "finalise":
        run_finalise(a)
    else:
        if not a.report_dir:
            sys.exit("--report-dir is needed for the report step")
        run_report(a)


if __name__ == "__main__":
    main()
