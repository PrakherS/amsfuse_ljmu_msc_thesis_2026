#!/usr/bin/env python3
"""
AMSFuse - Stage 1: exploratory data analysis (EDA) of RCAEval RE2.

Purpose
    EDA means looking at the data with simple statistics and charts before building any
    model. This script finds the basic facts about the RE2 data that the method of the
    thesis depends on:
      - which cases exist, and which signals (metrics, logs, traces) each system has
      - when each fault was injected, and how long the recording runs before and after
      - how often metrics are sampled, and how many values are missing
      - how many log lines and trace spans there are
      - how clearly each fault type changes each signal
      - how much the log words and metric names of the three systems overlap

    This script does NOT train any model and makes no modelling decisions.
    Every number it writes comes from the downloaded data.

Usage (Colab, Kaggle or a local computer)
    pip install -r requirements.txt
    python eda_rcaeval.py --data-dir data --out-dir eda_out            # download, then analyse
    python eda_rcaeval.py --data-dir data --out-dir eda_out --skip-download
    python eda_rcaeval.py ... --max-cases 6                            # quick test on 6 cases

Output (written to the out-dir folder)
    environment.json, run_log.txt, case_inventory.csv, case_errors.csv,
    schema_samples.json, system_summary.csv, fault_signal_shift.csv,
    window_balance.csv, log_vocab_overlap.csv, metric_name_overlap.csv,
    metric_names.json, log_top_templates.csv, log_raw_samples.json,
    rootcause_metric_rank.csv, figures/*.png

Version 1.2 (19 Nov 2026)
    - Figure 3 now shows the share of metrics that change strongly, and the change in
      p90 latency (the time within which 90% of requests finish). Before, it showed the
      mean of the 5 largest scores, which was dominated by disk metrics that are exactly
      zero before the fault, and the median latency, which hides faults that slow down
      only some requests.

Version 1.1 (19 Nov 2026)
    - Time of trace and log records: a column is now used only if its values fall inside
      the time range of the case. RE2 traces have a column "time" that holds only a clock
      time such as "21:24", so startTimeMillis is used instead. This fixes the missing
      before and after numbers for traces.
    - Metric change now uses a robust score (median and MAD, with a lower limit on the
      scale) instead of the usual z-score (mean and standard deviation). The z-score gave
      huge values for metrics that were flat before the fault.
    - New measures: the rank of the faulty service by metric change, the share of new
      log templates after the fault, trace latency ratios (p50, p90, faulty service),
      and the number of spans before and after the fault.
    - New outputs: metric_names.json, log_top_templates.csv, log_raw_samples.json,
      rootcause_metric_rank.csv, figures/fig_rootcause_metric_rank.png.
"""
import argparse
import json
import os
import platform
import re
import shutil
import sys
import time
import traceback
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

SYSTEMS = {"ob": "Online Boutique", "ss": "Sock Shop", "tt": "Train Ticket"}
FAULTS = {"cpu", "mem", "disk", "delay", "loss", "socket"}      # the six fault types in RE2
CANDIDATE_WINDOWS = [10, 30, 60]        # window lengths in seconds. Only counted here, chosen in Stage 2
LOG_SAMPLE_PER_CASE = 20000             # log lines per case used for the word and template counts
SEED = 42                               # fixed random seed, so the log sample is the same on every run
VERSION = "1.2"

# Possible names of the time column, best first. In RE2 traces the column "time" holds only
# a clock time such as "21:24", so startTimeMillis and startTime must be tried before it
TIME_PRIORITY = ["starttimemillis", "starttime", "start_time", "starttimeunixnano",
                 "start_time_unix_nano", "timestamp", "timestamp_ns", "ts", "@timestamp",
                 "time", "datetime", "date"]
TIME_CANDIDATES = ["time", "timestamp", "ts", "@timestamp", "start_time",
                   "starttime", "start_time_unix_nano", "starttimeunixnano",
                   "timestamp_ns", "datetime", "date"]
# possible names of other columns: log message, log source, span duration, span id,
# parent span id and status code
MSG_CANDIDATES = ["message", "msg", "log", "content", "body", "line", "text"]
SRC_CANDIDATES = ["container_name", "container", "service", "service_name",
                  "servicename", "pod", "pod_name", "app", "source"]
DUR_CANDIDATES = ["duration", "latency", "elapsed", "duration_ns", "duration_us"]
SPAN_CANDIDATES = ["spanid", "span_id"]
PARENT_CANDIDATES = ["parentspanid", "parent_span_id", "parent_id", "parentid"]
STATUS_CANDIDATES = ["statuscode", "status_code", "status", "http.status_code",
                     "http_status_code", "error"]

LOG = []


def log(msg):
    """Print a message with the time and keep it for run_log.txt."""
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.append(line)


# ----------------------------------------------------------------- environment
def environment_info():
    """Record the computer the script ran on (Python, memory, disk, GPU, package
    versions), so the run can be repeated and its timings understood."""
    info = {"python": sys.version, "platform": platform.platform(),
            "cpu_count": os.cpu_count()}
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except Exception:
        info["ram_gb"] = "psutil not installed"
    try:
        du = shutil.disk_usage(".")
        info["disk_free_gb"] = round(du.free / 1e9, 1)
    except Exception:
        pass
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info["gpu"] = p.name
            info["gpu_mem_gb"] = round(p.total_memory / 1e9, 1)
    except Exception:
        info["torch"] = "not installed"
    for pkg in ["pandas", "numpy", "pyarrow", "matplotlib", "huggingface_hub", "RCAEval"]:
        try:
            mod = __import__(pkg)
            info[f"ver_{pkg}"] = getattr(mod, "__version__", "unknown")
        except Exception:
            info[f"ver_{pkg}"] = "not installed"
    return info


# -------------------------------------------------------------------- download
def download_re2(data_dir: Path):
    """Download the RE2 cases and the case index from Hugging Face."""
    from huggingface_hub import snapshot_download
    log("Downloading RE2 suite and case index from Hugging Face "
        "(phamquiluan/RCAEval). This can take a while.")
    snapshot_download(repo_id="phamquiluan/RCAEval", repo_type="dataset",
                      allow_patterns=["re2*", "cases.parquet"],
                      local_dir=str(data_dir))
    log("Download finished.")


# -------------------------------------------------------------- case discovery
def find_case_dirs(data_dir: Path):
    """Find every case folder. A case folder holds a metrics file and its path names one
    of the three RE2 systems (for example RE2-OB)."""
    cases = set()
    for p in data_dir.rglob("metrics.*"):
        if p.suffix.lower() in (".json", ".parquet", ".csv"):
            rel = str(p.parent.relative_to(data_dir)).lower()
            if re.search(r"re2[\-_]?(ob|ss|tt)", rel):
                cases.add(p.parent)
    return sorted(cases)


def parse_case(case_dir: Path, data_dir: Path):
    """Read the system, faulty service, fault type and repeat number from the folder path,
    for example re2-ob/checkoutservice_cpu/1 gives ob, checkoutservice, cpu and 1."""
    rel = str(case_dir.relative_to(data_dir)).lower()
    m = re.search(r"re2[\-_]?(ob|ss|tt)", rel)
    system = m.group(1) if m else "unknown"
    tokens = [t for t in re.split(r"[/\\_]", rel) if t]
    fault_idx = max((i for i, t in enumerate(tokens) if t in FAULTS), default=None)
    fault = tokens[fault_idx] if fault_idx is not None else "unknown"
    digits = [t for t in tokens if t.isdigit()]
    instance = int(digits[-1]) if digits else -1
    service = "unknown"
    if fault_idx is not None:
        for t in reversed(tokens[:fault_idx]):          # the faulty service comes just before the fault type
            if not re.fullmatch(r"re2[\-]?(ob|ss|tt)|re2", t):
                service = t
                break
    return {"case": case_dir.name, "rel_path": rel, "system": system,
            "service": service, "fault": fault, "instance": instance}


# --------------------------------------------------------------------- readers
def _try_rcaeval(kind, case_dir):
    """Try the dataset's own reader (the RCAEval package) first, if it is installed.
    Any problem means 'not available', and the file is then read directly instead."""
    try:
        import RCAEval.utility as U
        fn = getattr(U, f"read_{kind}", None)
        if fn is not None:
            df = fn(str(case_dir))
            if isinstance(df, pd.DataFrame):
                return df
    except Exception:
        pass
    return None


def _read_any(path: Path):
    """Read a parquet, CSV or JSON file into a table. JSON files come in more than one
    shape, so a few ways of reading them are tried."""
    suf = path.suffix.lower()
    if suf == ".parquet":
        return pd.read_parquet(path)
    if suf == ".csv":
        return pd.read_csv(path, low_memory=False)
    if suf == ".json":
        try:
            return pd.read_json(path)
        except ValueError:
            with open(path) as f:
                obj = json.load(f)
            if isinstance(obj, dict):
                try:
                    return pd.DataFrame(obj)
                except ValueError:
                    return pd.json_normalize(obj)
            return pd.json_normalize(obj)
    raise ValueError(f"Unsupported file type: {path}")


def read_signal(case_dir: Path, kind: str):
    """Read one signal of a case. kind is 'metrics', 'logs' or 'traces'.
    Returns the table (or None if the case has no such file) and where it came from."""
    df = _try_rcaeval(kind, case_dir)
    if df is not None:
        return df, "RCAEval.utility"
    for ext in (".parquet", ".csv", ".json"):
        p = case_dir / f"{kind}{ext}"
        if p.exists():
            return _read_any(p), p.name
    return None, "absent"


def read_inject_time(case_dir: Path, case_name: str, index_df):
    """Find the time the fault was injected: from inject_time.txt in the case folder, or
    else from the dataset's index table (cases.parquet). Returns (time, where it came from)."""
    p = case_dir / "inject_time.txt"
    if p.exists():
        txt = p.read_text().strip().split()[0]
        return float(txt), "inject_time.txt"
    if index_df is not None:
        key_cols = [c for c in index_df.columns if c.lower() in ("case", "case_name", "name", "path")]
        inj_cols = [c for c in index_df.columns if "inject" in c.lower()]
        for kc in key_cols:
            hit = index_df[index_df[kc].astype(str).str.lower().str.contains(case_name.lower(), regex=False)]
            if len(hit) and inj_cols:
                return float(to_seconds(hit[inj_cols[0]]).iloc[0]), "cases.parquet"
    return None, "not found"


# ------------------------------------------------------------- column helpers
def pick_col(df, candidates, contains=None):
    """Return the first column whose name (ignoring upper and lower case) is in
    'candidates'. If none is, return the first column whose name contains 'contains'."""
    lower = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c in lower:
            return lower[c]
    if contains:
        for c in df.columns:
            if contains in c.lower():
                return c
    return None


def to_seconds(s: pd.Series) -> pd.Series:
    """Turn a time column into seconds since 1 January 1970 (Unix time).
    Numbers can be in seconds, milliseconds, microseconds or nanoseconds. The unit is
    worked out from the size of the typical value. Text is read as a date and time."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return s.astype("int64") / 1e9
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().mean() > 0.9:
        med = float(num.dropna().abs().median()) if num.notna().any() else 0.0
        if med > 1e17:
            return num / 1e9
        if med > 1e14:
            return num / 1e6
        if med > 1e11:
            return num / 1e3
        return num.astype(float)
    dt = pd.to_datetime(s, errors="coerce", utc=True)
    return dt.astype("int64").where(dt.notna()) / 1e9


# Masking: parts of a log message that change from line to line are replaced by a fixed
# word, so that lines with the same meaning look the same. The order matters: long
# patterns (UUIDs, IP addresses) are replaced before plain numbers.
MASK_PATTERNS = [
    (re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"), "<UUID>"),
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b"), "<IP>"),
    (re.compile(r"\b0x[0-9a-fA-F]+\b|\b[0-9a-fA-F]{12,}\b"), "<HEX>"),
    (re.compile(r"\d+(?:\.\d+)?"), "<NUM>"),   # numbers inside words too, such as 32ms or v2
]


def mask_message(msg: str) -> str:
    """Apply the masking patterns above to one log message and tidy the spaces."""
    out = str(msg)
    for rx, tok in MASK_PATTERNS:
        out = rx.sub(tok, out)
    return re.sub(r"\s+", " ", out).strip()


def tokens_of(masked: str):
    """The words of a masked message (letters only, two or more characters), used to
    compare the log vocabulary of the systems."""
    return {t for t in re.split(r"[^A-Za-z]+", masked.lower()) if len(t) >= 2}


def metric_kind(col: str) -> str:
    """Remove the service name from a metric name, so metric names can be compared
    between systems (for example 'cartservice_cpu' becomes 'cpu')."""
    parts = re.split(r"[_\.]", col.lower())
    return parts[-1] if parts else col.lower()


def pick_time_col(df, lo, hi):
    """Find the right time column and return (column name, times in seconds).
    A column is accepted only if its times fall within one hour of the case's metric
    time range (lo to hi). This skips columns that look like times but are not usable,
    for example a clock string such as "21:24" with no date."""
    lower = {c.lower(): c for c in df.columns}
    cands = [lower[c] for c in TIME_PRIORITY if c in lower]
    cands += [c for c in df.columns if "time" in c.lower() and c not in cands]
    for c in cands:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t = to_seconds(df[c])
        if lo is None or hi is None:
            if t.notna().mean() > 0.9:
                return c, t
            continue
        ok = t.between(lo - 3600, hi + 3600)
        if ok.mean() > 0.9:
            return c, t
    return None, None


def service_of(col: str) -> str:
    """Metric columns are named <service>_<metric>, so the service is the part before the
    last underscore."""
    return col.lower().rsplit("_", 1)[0] if "_" in col else col.lower()


def robust_shift(pre: pd.DataFrame, post: pd.DataFrame) -> pd.Series:
    """How much each metric changes after the fault (a robust score):
        |median after - median before| / scale
    scale = the largest of 1.4826 x MAD before, the standard deviation before,
    5% of |median before| and 0.001. MAD is the median distance from the median.
    Taking the largest stops the scale from being almost 0 for metrics that are flat
    before the fault, which would give huge scores for tiny changes."""
    med_pre, med_post = pre.median(), post.median()
    mad = (pre - med_pre).abs().median() * 1.4826
    scale = pd.concat([mad, pre.std(), 0.05 * med_pre.abs()], axis=1).max(axis=1).clip(lower=1e-3)
    return ((med_post - med_pre).abs() / scale).replace([np.inf, -np.inf], np.nan).dropna()


# ---------------------------------------------------------------- per-case EDA
def analyse_case(case_dir, meta, index_df, schema_store, vocab_store, metric_store, rng):
    """Analyse one case and return one row of numbers for case_inventory.csv.
    It also adds to the shared stores: column samples (schema_store), log words and
    templates (vocab_store) and metric names (metric_store)."""
    rec = dict(meta)
    inject, inj_src = read_inject_time(case_dir, meta["case"], index_df)
    rec["inject_time"] = inject
    rec["inject_source"] = inj_src

    # ---------------- metrics
    mdf, msrc = read_signal(case_dir, "metrics")
    rec["metrics_source"] = msrc
    t_metrics = None
    if mdf is not None and len(mdf):
        tcol = pick_col(mdf, TIME_CANDIDATES, contains="time")
        rec["metrics_time_col"] = tcol
        value_cols = [c for c in mdf.columns if c != tcol]
        num = mdf[value_cols].apply(pd.to_numeric, errors="coerce")
        rec["n_metrics"] = num.shape[1]
        rec["metric_rows"] = len(mdf)
        rec["metric_missing_frac"] = float(num.isna().mean().mean()) if num.size else np.nan
        rec["metric_constant_cols"] = int((num.nunique(dropna=True) <= 1).sum())
        metric_store.setdefault(meta["system"], set()).update(metric_kind(c) for c in value_cols)
        if tcol is not None:
            t_metrics = to_seconds(mdf[tcol])
            rec["t_start"] = float(t_metrics.min())
            rec["t_end"] = float(t_metrics.max())
            rec["duration_s"] = rec["t_end"] - rec["t_start"]
            d = np.diff(np.sort(t_metrics.dropna().values))
            rec["metric_interval_s"] = float(np.median(d)) if len(d) else np.nan
            if inject is not None:
                pre = num[t_metrics < inject]
                post = num[t_metrics >= inject]
                rec["pre_inject_s"] = inject - rec["t_start"]
                rec["post_inject_s"] = rec["t_end"] - inject
                if len(pre) > 2 and len(post) > 0:
                    z = robust_shift(pre, post)
                    if len(z):
                        rec["metric_rz_max"] = float(z.max())
                        rec["metric_rz_top5_mean"] = float(z.nlargest(5).mean())
                        rec["metric_frac_rz_gt3"] = float((z > 3).mean())
                        rec["metric_top_shift_col"] = str(z.idxmax())
                        # is the faulty service the one whose metrics change most? (rank 1 = yes)
                        by_svc = z.groupby(z.index.map(service_of)).max().sort_values(ascending=False)
                        rc = meta["service"].lower()
                        rec["n_metric_services"] = int(len(by_svc))
                        if rc in by_svc.index:
                            rc_z = z[[service_of(c) == rc for c in z.index]]
                            rec["rc_service_rz_max"] = float(by_svc[rc])
                            rec["rc_service_top_metric"] = str(rc_z.idxmax())
                            rec["rc_service_rank"] = int(list(by_svc.index).index(rc) + 1)
        metric_store.setdefault("_full_" + meta["system"], set()).update(c.lower() for c in value_cols)
        if "metrics" not in schema_store:
            schema_store["metrics"] = {"columns_sample": list(mdf.columns[:40]),
                                       "n_columns": int(mdf.shape[1]),
                                       "head": mdf.iloc[:3, :8].astype(str).to_dict("records")}
        del mdf, num

    # ---------------- logs
    ldf, lsrc = read_signal(case_dir, "logs")
    rec["logs_present"] = ldf is not None and len(ldf) > 0
    rec["logs_source"] = lsrc
    if rec["logs_present"]:
        tcol, lt_all = pick_time_col(ldf, rec.get("t_start"), rec.get("t_end"))
        mcol = pick_col(ldf, MSG_CANDIDATES)
        scol = pick_col(ldf, SRC_CANDIDATES)
        rec.update(log_time_col=tcol, log_msg_col=mcol, log_src_col=scol, log_lines=len(ldf))
        if scol:
            rec["log_sources"] = int(ldf[scol].nunique())
        if tcol and inject is not None:
            lt = lt_all
            pre_n, post_n = int((lt < inject).sum()), int((lt >= inject).sum())
            pre_s = max(inject - lt.min(), 1.0)
            post_s = max(lt.max() - inject, 1.0)
            rec["log_rate_pre"] = pre_n / pre_s
            rec["log_rate_post"] = post_n / post_s
            rec["log_rate_ratio"] = rec["log_rate_post"] / rec["log_rate_pre"] if rec["log_rate_pre"] > 0 else np.nan
        if mcol:
            msgs = ldf[mcol].dropna().astype(str)
            if len(msgs) > LOG_SAMPLE_PER_CASE:
                msgs = msgs.sample(LOG_SAMPLE_PER_CASE, random_state=int(rng.integers(1e9)))
            masked = msgs.map(mask_message)
            if tcol and inject is not None:
                ts = lt_all.loc[masked.index]
                pre_t, post_t = masked[ts < inject], masked[ts >= inject]
                if len(pre_t) and len(post_t):
                    rec["log_novel_template_frac_post"] = float((~post_t.isin(set(pre_t))).mean())
            tc = vocab_store.setdefault("_counts_" + meta["system"], Counter())
            tc.update(masked.tolist())
            raw = vocab_store.setdefault("_raw_" + meta["system"], [])
            if len(raw) < 40:
                raw.extend(msgs.head(40 - len(raw)).tolist())
            rec["log_masked_templates_sample"] = int(masked.nunique())
            st = vocab_store.setdefault(meta["system"], {"tokens": set(), "templates": set()})
            st["templates"].update(masked.unique().tolist())
            for m_ in masked.unique():
                st["tokens"].update(tokens_of(m_))
            err = msgs.str.contains(r"error|exception|fail|refused|timeout", case=False, regex=True)
            rec["log_error_like_frac_sample"] = float(err.mean())
        if "logs" not in schema_store:
            schema_store["logs"] = {"columns": list(ldf.columns),
                                    "head": ldf.head(3).astype(str).to_dict("records")}
        del ldf

    # ---------------- traces
    tdf, tsrc = read_signal(case_dir, "traces")
    rec["traces_present"] = tdf is not None and len(tdf) > 0
    rec["traces_source"] = tsrc
    if rec["traces_present"]:
        tcol, tt_all = pick_time_col(tdf, rec.get("t_start"), rec.get("t_end"))
        dcol = pick_col(tdf, DUR_CANDIDATES, contains="duration")
        svc = pick_col(tdf, SRC_CANDIDATES)
        sid = pick_col(tdf, SPAN_CANDIDATES)
        pid = pick_col(tdf, PARENT_CANDIDATES, contains="parent")
        stc = pick_col(tdf, STATUS_CANDIDATES)
        rec.update(trace_time_col=tcol, trace_dur_col=dcol, trace_svc_col=svc,
                   trace_span_col=sid, trace_parent_col=pid, trace_status_col=stc,
                   trace_spans=len(tdf))
        if svc:
            rec["trace_services"] = int(tdf[svc].nunique())
        if svc and sid and pid:
            # the calling service of a span is the service of its parent span
            sm = tdf[[sid, svc]].drop_duplicates(sid).set_index(sid)[svc]
            parent_svc = tdf[pid].map(sm)
            edges = pd.DataFrame({"src": parent_svc, "dst": tdf[svc]}).dropna()
            edges = edges[edges.src != edges.dst].drop_duplicates()
            rec["trace_service_edges"] = int(len(edges))
        if tcol and inject is not None:
            tt = tt_all
            pre_mask, post_mask = tt < inject, tt >= inject
            rec["trace_spans_pre"] = int(pre_mask.sum())
            rec["trace_spans_post"] = int(post_mask.sum())
            if dcol:
                dur = pd.to_numeric(tdf[dcol], errors="coerce")
                if pre_mask.any() and post_mask.any() and dur[pre_mask].median() > 0:
                    rec["trace_latency_ratio_p50"] = float(dur[post_mask].median() / dur[pre_mask].median())
                    rec["trace_latency_ratio_p90"] = float(dur[post_mask].quantile(0.9) / dur[pre_mask].quantile(0.9))
                if svc:
                    rc = meta["service"].lower()
                    on_rc = tdf[svc].astype(str).str.lower() == rc
                    a, b = dur[on_rc & pre_mask], dur[on_rc & post_mask]
                    rec["rc_service_spans"] = int(on_rc.sum())
                    if len(a) and len(b) and a.median() > 0:
                        rec["rc_service_latency_ratio_p50"] = float(b.median() / a.median())
            if stc:
                col = tdf[stc]
                numc = pd.to_numeric(col, errors="coerce")
                if numc.notna().mean() > 0.9:
                    # HTTP codes (500 and up are errors) or gRPC codes (anything above 0 is an error)
                    errflag = numc >= 500 if numc.max() > 100 else numc > 0
                else:
                    errflag = col.astype(str).str.contains("error|fail|unset_error", case=False)
                rec["trace_error_rate_pre"] = float(errflag[pre_mask].mean()) if pre_mask.any() else np.nan
                rec["trace_error_rate_post"] = float(errflag[post_mask].mean()) if post_mask.any() else np.nan
        if "traces" not in schema_store:
            schema_store["traces"] = {"columns": list(tdf.columns),
                                      "head": tdf.head(3).astype(str).to_dict("records")}
        del tdf

    # ---------------- how many windows of each length fit before and after the fault (counted only)
    if t_metrics is not None and inject is not None and "t_start" in rec:
        for w in CANDIDATE_WINDOWS:
            rec[f"win{w}_pre"] = int(max(rec["pre_inject_s"], 0) // w)
            rec[f"win{w}_post"] = int(max(rec["post_inject_s"], 0) // w)
    return rec


# ------------------------------------------------------------------ aggregates
def jaccard(a, b):
    """Jaccard overlap of two sets: shared items divided by all items (0 = none shared, 1 = the same)."""
    return len(a & b) / len(a | b) if (a or b) else np.nan


def overlap_table(store, key=None):
    """Jaccard overlap between every pair of systems, for log words, templates or metric names."""
    names = sorted(k for k in store if not k.startswith("_"))
    rows = []
    for x in names:
        for y in names:
            sx = store[x][key] if key else store[x]
            sy = store[y][key] if key else store[y]
            rows.append({"system_a": x, "system_b": y, "jaccard": jaccard(sx, sy),
                         "size_a": len(sx), "size_b": len(sy), "shared": len(sx & sy)})
    return pd.DataFrame(rows)


def make_figures(inv, out_dir: Path):
    """Draw the four Stage 1 figures from the case table."""
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    inv = inv.copy()
    inv["system_name"] = inv["system"].map(SYSTEMS).fillna(inv["system"])

    # 1. number of cases for each system and fault type
    ct = pd.crosstab(inv["system_name"], inv["fault"])
    fig, ax = plt.subplots(figsize=(7, 3))
    im = ax.imshow(ct.values, cmap="Blues")
    ax.set_xticks(range(ct.shape[1]), ct.columns)
    ax.set_yticks(range(ct.shape[0]), ct.index)
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            ax.text(j, i, int(ct.values[i, j]), ha="center", va="center", fontsize=9)
    ax.set_title("RE2 fault cases per system and fault type")
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_cases_per_system_fault.png", dpi=200)
    plt.close(fig)

    # 2. recording length before and after the fault, per system
    if {"pre_inject_s", "post_inject_s"} <= set(inv.columns):
        fig, ax = plt.subplots(figsize=(7, 3.5))
        groups, labels = [], []
        for s in sorted(inv["system_name"].unique()):
            sub = inv[inv.system_name == s]
            groups += [sub["pre_inject_s"].dropna(), sub["post_inject_s"].dropna()]
            short = {v: k.upper() for k, v in SYSTEMS.items()}.get(s, s)
            labels += [f"{short}\nbefore", f"{short}\nafter"]
        try:
            ax.boxplot(groups, tick_labels=labels)
        except TypeError:          # older matplotlib (before 3.9) uses the name 'labels'
            ax.boxplot(groups, labels=labels)
        ax.set_ylabel("seconds")
        ax.set_xlabel("OB = Online Boutique, SS = Sock Shop, TT = Train Ticket")
        ax.set_title("Recording length before and after fault injection")
        fig.tight_layout()
        fig.savefig(fig_dir / "fig_pre_post_duration.png", dpi=200)
        plt.close(fig)

    # 3. how clearly each fault type changes each signal
    titles = {"metric_frac_rz_gt3": "Metrics: share of metrics that shift strongly (robust score > 3)",
              "log_novel_template_frac_post": "Logs: share of after-fault lines with new templates",
              "trace_latency_ratio_p90": "Traces: p90 latency after / before (log scale)"}
    shift_cols = [c for c in titles if c in inv.columns]
    if shift_cols:
        fig, axes = plt.subplots(1, len(shift_cols), figsize=(4.2 * len(shift_cols), 3.5))
        axes = np.atleast_1d(axes)
        order = [SYSTEMS[k] for k in ("ob", "ss", "tt")]
        colours = {SYSTEMS["ob"]: "#35657F", SYSTEMS["ss"]: "#B4832E", SYSTEMS["tt"]: "#5E7D4F"}
        for ax, c in zip(axes, shift_cols):
            piv = inv.pivot_table(index="fault", columns="system_name", values=c, aggfunc="median")
            piv = piv.reindex(columns=order)          # the same order and colour for each system in every panel
            piv.plot(kind="bar", ax=ax, legend=False,
                     color=[colours[s] for s in piv.columns])
            ax.set_title(titles[c], fontsize=9)
            ax.set_xlabel("")
            ax.tick_params(axis="x", rotation=0)
            if "ratio" in c:
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5)))
                fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
                ax.yaxis.set_major_formatter(fmt)
                ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            if "ratio" in c:
                ax.axhline(1.0, color="grey", lw=0.8, ls="--")
        handles = [plt.Rectangle((0, 0), 1, 1, color=colours[s]) for s in order]
        fig.legend(handles, order, loc="lower center", ncol=3, frameon=False)
        fig.suptitle("Median change after fault injection, by fault type "
                     "(missing bar = signal absent)")
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        fig.savefig(fig_dir / "fig_fault_signal_shift.png", dpi=200)
        plt.close(fig)

    # 4. share of cases where the faulty service has the largest metric change
    if "rc_service_rank" in inv.columns and inv["rc_service_rank"].notna().any():
        ct = (inv.assign(r1=inv["rc_service_rank"] == 1)
                 .pivot_table(index="system_name", columns="fault", values="r1", aggfunc="mean"))
        fig, ax = plt.subplots(figsize=(7, 3))
        im = ax.imshow(ct.values * 100, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks(range(ct.shape[1]), ct.columns)
        ax.set_yticks(range(ct.shape[0]), ct.index)
        for i in range(ct.shape[0]):
            for j in range(ct.shape[1]):
                v = ct.values[i, j]
                ax.text(j, i, "" if np.isnan(v) else f"{v * 100:.0f}%", ha="center", va="center", fontsize=9)
        ax.set_title("Cases where the faulty service shows the largest metric change")
        fig.colorbar(im, ax=ax, fraction=0.03, label="% of cases")
        fig.tight_layout()
        fig.savefig(fig_dir / "fig_rootcause_metric_rank.png", dpi=200)
        plt.close(fig)


# ------------------------------------------------------------------------ main
def main():
    """Download (unless skipped), analyse every case, then write the tables and figures."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default="eda_out")
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--max-cases", type=int, default=0, help="limit for a quick smoke test (0 = all)")
    args = ap.parse_args()

    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(SEED)

    env = environment_info()
    (out_dir / "environment.json").write_text(json.dumps(env, indent=2))
    log(f"eda_rcaeval.py version {VERSION}")
    log(f"Environment: {env.get('gpu', 'no GPU')} | RAM {env.get('ram_gb')} GB | disk free {env.get('disk_free_gb')} GB")

    if not args.skip_download:
        download_re2(data_dir)

    index_df = None
    idx_path = next(iter(data_dir.rglob("cases.parquet")), None)
    if idx_path is not None:
        index_df = pd.read_parquet(idx_path)
        index_df.head(20).to_csv(out_dir / "cases_index_head.csv", index=False)
        log(f"Case index found: {idx_path} ({len(index_df)} rows, columns {list(index_df.columns)})")

    case_dirs = find_case_dirs(data_dir)
    log(f"Found {len(case_dirs)} RE2 case directories.")
    if not case_dirs:
        log("No RE2 cases found. Check --data-dir and the download step.")
        (out_dir / "run_log.txt").write_text("\n".join(LOG))
        sys.exit(1)
    if args.max_cases:
        case_dirs = case_dirs[: args.max_cases]

    schema_store, vocab_store, metric_store = {}, {}, {}
    records, errors = [], []
    for i, cd in enumerate(case_dirs, 1):
        meta = parse_case(cd, data_dir)
        try:
            records.append(analyse_case(cd, meta, index_df, schema_store, vocab_store, metric_store, rng))
        except Exception as e:
            errors.append({**meta, "error": repr(e), "trace": traceback.format_exc(limit=3)})
        if i % 10 == 0 or i == len(case_dirs):
            log(f"  analysed {i}/{len(case_dirs)} cases ({time.time() - t0:.0f}s)")

    inv = pd.DataFrame(records)
    inv.to_csv(out_dir / "case_inventory.csv", index=False)
    pd.DataFrame(errors).to_csv(out_dir / "case_errors.csv", index=False)
    (out_dir / "schema_samples.json").write_text(json.dumps(schema_store, indent=2, default=str))

    # one summary row per system
    agg = {"case": "count", "n_metrics": ["min", "max"], "metric_interval_s": "median",
           "metric_missing_frac": "mean", "duration_s": "median", "pre_inject_s": "median",
           "post_inject_s": "median", "logs_present": "mean", "log_lines": "sum",
           "traces_present": "mean", "trace_spans": "sum", "trace_services": "median"}
    agg = {k: v for k, v in agg.items() if k in inv.columns}
    summary = inv.groupby("system").agg(agg)
    summary.columns = ["_".join(c) if isinstance(c, tuple) else c for c in summary.columns]
    summary.to_csv(out_dir / "system_summary.csv")

    shift_cols = [c for c in ["metric_rz_max", "metric_rz_top5_mean", "metric_frac_rz_gt3",
                              "rc_service_rz_max", "rc_service_rank", "log_rate_ratio",
                              "log_novel_template_frac_post", "log_error_like_frac_sample",
                              "trace_latency_ratio_p50", "trace_latency_ratio_p90",
                              "rc_service_latency_ratio_p50",
                              "trace_error_rate_pre", "trace_error_rate_post"] if c in inv.columns]
    if shift_cols:
        inv.groupby(["system", "fault"])[shift_cols].median().to_csv(out_dir / "fault_signal_shift.csv")

    win_rows = []
    for w in CANDIDATE_WINDOWS:
        pc, qc = f"win{w}_pre", f"win{w}_post"
        if pc in inv.columns:
            for s, sub in inv.groupby("system"):
                pre, post = int(sub[pc].sum()), int(sub[qc].sum())
                win_rows.append({"window_s": w, "system": s, "pre_inject_windows": pre,
                                 "post_inject_windows": post,
                                 "post_fraction_if_all_post_labelled_anomalous":
                                     post / (pre + post) if pre + post else np.nan})
    pd.DataFrame(win_rows).to_csv(out_dir / "window_balance.csv", index=False)

    if vocab_store:
        tok = overlap_table(vocab_store, "tokens")
        tok["unit"] = "token"
        tpl = overlap_table(vocab_store, "templates")
        tpl["unit"] = "masked_template"
        pd.concat([tok, tpl]).to_csv(out_dir / "log_vocab_overlap.csv", index=False)
    if metric_store:
        overlap_table(metric_store).to_csv(out_dir / "metric_name_overlap.csv", index=False)
        kinds = {s_: sorted(v) for s_, v in metric_store.items() if not s_.startswith("_")}
        full = {s_[6:]: sorted(v) for s_, v in metric_store.items() if s_.startswith("_full_")}
        (out_dir / "metric_names.json").write_text(json.dumps(
            {"metric_kinds_per_system": kinds, "all_metric_columns_per_system": full}, indent=1))

    # most frequent masked log templates and raw example lines per system
    rows = []
    for k, cnt in vocab_store.items():
        if k.startswith("_counts_"):
            total = sum(cnt.values())
            for rank, (tpl, n) in enumerate(cnt.most_common(30), 1):
                rows.append({"system": k[8:], "rank": rank, "template": tpl[:300],
                             "count_in_sample": n, "share": n / total if total else np.nan,
                             "distinct_templates_in_sample": len(cnt)})
    if rows:
        pd.DataFrame(rows).to_csv(out_dir / "log_top_templates.csv", index=False)
    raw = {k[5:]: v for k, v in vocab_store.items() if k.startswith("_raw_")}
    if raw:
        (out_dir / "log_raw_samples.json").write_text(json.dumps(raw, indent=1))

    # does the faulty service show the largest metric change? Share of cases, by system and fault
    if "rc_service_rank" in inv.columns:
        rk = inv.assign(rank1=inv["rc_service_rank"] == 1, top3=inv["rc_service_rank"] <= 3)
        rk.groupby(["system", "fault"])[["rank1", "top3"]].mean().to_csv(out_dir / "rootcause_metric_rank.csv")

    make_figures(inv, out_dir)
    log(f"Done: {len(records)} cases analysed, {len(errors)} errors, {time.time() - t0:.0f}s total.")
    (out_dir / "run_log.txt").write_text("\n".join(LOG))


if __name__ == "__main__":
    main()
