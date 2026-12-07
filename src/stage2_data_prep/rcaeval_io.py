"""
AMSFuse - Stage 2: functions that read the RCAEval RE2 files.

These functions do the same work as the readers in Stage 1 (04_code/stage1_eda/eda_rcaeval.py,
version 1.2). There they were tested on all 270 cases. Using the same code here means
that Stage 2 reads the data in exactly the same way as Stage 1 did.
"""
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# The three systems in RCAEval RE2, by their short names
SYSTEMS = {"ob": "Online Boutique", "ss": "Sock Shop", "tt": "Train Ticket"}

# The six fault types injected in RCAEval RE2
FAULTS = {"cpu", "mem", "disk", "delay", "loss", "socket"}

# Possible names of the time column, best first. The files of the three systems do not
# all use the same names, so the readers try each name in turn.
TIME_PRIORITY = ["starttimemillis", "starttime", "start_time", "starttimeunixnano",
                 "start_time_unix_nano", "timestamp", "timestamp_ns", "ts", "@timestamp",
                 "time", "datetime", "date"]

TIME_CANDIDATES = ["time", "timestamp", "ts", "@timestamp", "start_time",
                   "starttime", "start_time_unix_nano", "starttimeunixnano",
                   "timestamp_ns", "datetime", "date"]

# Possible names of other columns: log message, log source, span duration, span id,
# parent span id and status code
MSG_CANDIDATES = ["message", "msg", "log", "content", "body", "line", "text"]

SRC_CANDIDATES = ["container_name", "container", "service", "service_name",
                  "servicename", "pod", "pod_name", "app", "source"]

DUR_CANDIDATES = ["duration", "latency", "elapsed", "duration_ns", "duration_us"]

SPAN_CANDIDATES = ["spanid", "span_id"]

PARENT_CANDIDATES = ["parentspanid", "parent_span_id", "parent_id", "parentid"]

STATUS_CANDIDATES = ["statuscode", "status_code", "status", "http.status_code",
                     "http_status_code", "error"]

# Masking: parts of a log message that change from line to line are replaced by a fixed
# word, so that lines with the same meaning look the same. The order matters: long
# patterns (UUIDs, IP addresses) are replaced before plain numbers.
MASK_PATTERNS = [
    (re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"), "<UUID>"),
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b"), "<IP>"),
    (re.compile(r"\b0x[0-9a-fA-F]+\b|\b[0-9a-fA-F]{12,}\b"), "<HEX>"),
    (re.compile(r"\d+(?:\.\d+)?"), "<NUM>"),   # numbers inside words too, such as 32ms or v2
]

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
        # the faulty service is the last path part before the fault type
        for t in reversed(tokens[:fault_idx]):
            if not re.fullmatch(r"re2[\-]?(ob|ss|tt)|re2", t):
                service = t
                break
    return {"case": case_dir.name, "rel_path": rel, "system": system,
            "service": service, "fault": fault, "instance": instance}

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

def mask_message(msg: str) -> str:
    """Apply the masking patterns above to one log message and tidy the spaces."""
    out = str(msg)
    for rx, tok in MASK_PATTERNS:
        out = rx.sub(tok, out)
    return re.sub(r"\s+", " ", out).strip()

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
