#!/usr/bin/env python3
"""
AMSFuse - Stage 2a: prepare the RCAEval RE2 dataset.

What RCAEval RE2 is
    270 recorded fault cases from three microservice systems: Online Boutique (ob),
    Sock Shop (ss) and Train Ticket (tt). In each case one fault (cpu, mem, disk, delay,
    loss or socket) is put into one service at 720 seconds, and metrics, logs and
    traces are recorded for about 24 minutes. Sock Shop has no traces.

What this script does
    It turns the raw cases into tidy data with one row per second, then cuts the data
    into short windows with labels and makes train, validation and test splits. Every
    step counts what it changed, so the report can show the numbers before and after.

    It runs in three steps. Each step can be run again: work that is already finished
    is skipped, so the step carries on where it stopped (for example after Colab
    disconnects).

  python prep_rcaeval.py cases    --raw-dir /content/data/rcaeval --out-dir <Drive>/processed/rcaeval
      Step 1, one case at a time.
        Metrics: put on a grid of whole seconds, short gaps filled, scaled using the
                 first 300 s of the case.
        Logs:    header removed, changing parts masked, lines counted per second and service.
        Traces:  per second and service, the number of spans, the median (p50) and
                 90th percentile (p90) duration and the errors, plus the calls between services.

  python prep_rcaeval.py finalise --out-dir <Drive>/processed/rcaeval
      Step 2, one system at a time. A fixed list of services and metrics for the
      system, metric tensors [second, service, metric kind], log templates found with
      Drain, windows of 10, 30 and 60 s with labels, and repeated splits by case.

  python prep_rcaeval.py report   --out-dir <Drive>/processed/rcaeval --report-dir <Drive>/reports/stage2
      Step 3. The preparation report (numbers before and after) and the leakage checks.
      Leakage means information about the answer reaching the model in a way that
      would not exist in real use.

Design rules (explained in Chapter 3)
  - No preparation step uses the labels.
  - Scaling uses only the first BASELINE_S seconds (300 s) of each case. These are
    always normal, because faults start at 720 s. Windows inside these 300 s are not
    used for training or testing.
  - Models never see the time. The time-only control in the report shows why: inside
    one case, normal always comes before faulty, so time alone gives the label away.
  - Splits are made by case, never by window, so no case is in two parts of a split.
"""
import argparse
import json
import re
import sys
import time
import traceback
import warnings
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd

import rcaeval_io as io

VERSION = "2.1"
SEED = 42                       # fixed random seed, so the splits are the same on every run
BASELINE_S = 300                # the first 300 s of every case are used for scaling
FFILL_LIMIT_S = 5               # a metric gap of up to 5 s is filled with the last value
# the 8 metric kinds, in the order used by every dataset in this project
KINDS = ["cpu", "mem", "diskio", "socket", "workload", "error", "latency-50", "latency-90"]
IGNORE_SERVICES = {"istio-init"}   # a set-up container that only runs at start, not a service
WINDOWS = [10, 30, 60]          # window lengths in seconds
STRIDE = {10: 5, 30: 10, 60: 20}   # how far each window moves on from the one before
N_SPLITS = 5                    # number of repeated splits per system
SPLIT_FRACTIONS = (0.6, 0.2, 0.2)  # share of cases for train, validation and test

warnings.filterwarnings("ignore", category=UserWarning)   # library notices that do not affect the results
RUNLOG = []


def log(msg):
    """Print a message with the time and keep it for the step's log file."""
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    RUNLOG.append(line)


def canon(name) -> str:
    """Give each service one name in all signals, so metrics, logs and traces match.
    For example 'frontendservice' and 'frontend' both become 'frontend', and
    'ts-auth-service' becomes 'ts-auth'."""
    s = str(name).strip().lower()
    s = re.sub(r"-?service$", "", s)
    return s or "unknown"


# Log line headers. Most log lines start with a header (date, time, level, process id,
# thread) that is the same on every line. The patterns below find that header so it can
# be removed before Drain groups the messages.
LEVELS = r"TRACE|DEBUG|INFO|WARN|WARNING|ERROR|FATAL|CRITICAL"
LEVEL_NORM = {"WARNING": "WARN", "FATAL": "ERROR", "CRITICAL": "ERROR"}
HEADER_PATTERNS = [
    # Spring Boot, used by the Java services of Train Ticket and Sock Shop. The part in
    # square brackets after the level ([app,trace,span,flag]) is optional:
    # 2024-01-23 15:36:51.915  INFO 1 --- [io-16114-exec-8] a.service.AdminTravelServiceImpl : message
    re.compile(r"^\s*\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?\s+(?P<lvl>" + LEVELS + r")\s+"
               r"(?:\[[^\]]*\]\s+)?\d+\s+---\s+\[[^\]]*\]\s+(?P<logger>\S+)\s*:\s?"),
    # a date and time at the start, maybe followed by a level:  [2024-01-18T16:31:20Z] ERROR: message
    re.compile(r"^\s*\[?\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?\]?\s*"
               r"(?:\[?(?P<lvl>" + LEVELS + r")\]?\s*[:\-]?\s*)?"),
    # only a level at the start:  ERROR message
    re.compile(r"^\s*\[?(?P<lvl>" + LEVELS + r")\]?\s*[:\-]?\s+"),
]
GOKIT_TS = re.compile(r"^\s*ts=\S+\s+")                         # Go services of Sock Shop: ts=... caller=...
GOKIT_LEVEL = re.compile(r"\blevel=(?P<lvl>\w+)\s*", re.I)
ACCESS_DATE = re.compile(r"\[\d{2}/\w{3}/\d{4}:\d{2}:\d{2}:\d{2} [+-]\d{4}\]\s*")  # date in web server access lines
# lines of a Java error report (stack trace), such as "    at com.example.Foo(Foo.java:12)"
STACK_LINE = re.compile(r"^\s+at\s|^\s*Caused by:|^\s*\.\.\. \d+ more")


def split_header(msg: str):
    """Remove the header of a log line and return (level, message).
    Without this, every Java line starts with the same words and Drain cannot tell the
    messages apart. The level (INFO, ERROR, ...) is kept as its own field, STACK marks a
    line of a Java error report, and NONE means the line has no level. For Spring Boot
    lines the Java class name is kept in front of the message, because it says which
    part of the service wrote the line."""
    m = str(msg)
    if STACK_LINE.match(m):
        return "STACK", m.strip()
    for k, pat in enumerate(HEADER_PATTERNS):
        r = pat.match(m)
        if r:
            lvl = (r.groupdict().get("lvl") or "NONE").upper()
            body = m[r.end():]
            if k == 0:
                body = r.group("logger").rsplit(".", 1)[-1] + ": " + body
            return LEVEL_NORM.get(lvl, lvl), body.strip()
    if GOKIT_TS.match(m):
        m = GOKIT_TS.sub("", m)
        g = GOKIT_LEVEL.search(m)
        lvl = g.group("lvl").upper() if g else "NONE"
        return LEVEL_NORM.get(lvl, lvl), GOKIT_LEVEL.sub("", m).strip()
    return "NONE", ACCESS_DATE.sub("", m).strip()


# a word of 4 or more characters that mixes letters and digits, such as 4f3a or a1b2c3
ID_TOKEN = re.compile(r"\b(?=[A-Za-z_\-]*\d)(?=[\d_\-]*[A-Za-z])[A-Za-z\d_\-]{4,}\b")


def mask_log(msg: str) -> str:
    """Mask the parts of a log message that change from line to line.
    This is the Stage 1 masking (numbers, IP addresses, UUIDs, long hex strings) plus one
    rule added in Stage 2: short IDs that mix letters and digits (4f3a, a1b2c3) become <ID>.
    Without this rule, Sock Shop gave hundreds of thousands of different messages."""
    return io.mask_message(ID_TOKEN.sub(_id_or_keep, str(msg)))


_KEEP = re.compile(r"^\d+(\.\d+)?[A-Za-z]{1,3}$|^[A-Za-z]+\d{1,2}$")   # kept as words: 12ms, 3s, http2, v1


def _id_or_keep(m):
    """Mask a mixed token only when it looks like an identifier: 3 or more digits, or
    digits making up 30% or more of it (4f3a, a1b2c3d4, 0PUK6V6EV0). Names with a single
    digit such as Travel2ServiceImpl or travel2service are kept."""
    t = m.group(0)
    if _KEEP.match(t):
        return t
    digits = sum(ch.isdigit() for ch in t)
    return "<ID>" if digits >= 3 or digits / len(t) >= 0.3 else t


def robust_scale(x: np.ndarray, base: np.ndarray):
    """Robust scaling: asinh((x - median) / scale), with the median and scale taken from
    the baseline period only (the normal start of the case).
    scale = the largest of 1.4826 x MAD, the standard deviation, 5% of |median| and 0.001.
    MAD is the median distance from the median. Taking the largest of the four stops the
    scale from being almost 0, for example for a metric that is nearly flat at the start.
    Otherwise a tiny change in such a metric would look huge.
    asinh is close to a straight line for small values and grows slowly (like a
    logarithm) for large ones, so one huge spike cannot dominate the data."""
    with warnings.catch_warnings():          # columns with no values in the baseline give NaN, handled below
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(base, axis=0)
        mad = np.nanmedian(np.abs(base - med), axis=0) * 1.4826
        std = np.nanstd(base, axis=0)
        scale = np.nanmax(np.vstack([mad, std, 0.05 * np.abs(med), np.full_like(med, 1e-3)]), axis=0)
    med = np.nan_to_num(med)
    scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
    return np.arcsinh((x - med) / scale), med, scale


# =============================================================== step 1: cases
def prep_metrics(df, rec):
    """Step 1 for the metrics of one case. The raw table has one column per service and
    metric, for example 'cartservice_cpu'. Returns the scaled values on a grid of whole
    seconds, a mask of which values were really measured, and the column names
    ('cart|cpu'). Counts for the report are added to rec."""
    tcol = io.pick_col(df, io.TIME_CANDIDATES, contains="time")
    t = io.to_seconds(df[tcol]).astype(float)
    vals = df.drop(columns=[c for c in df.columns if c == tcol]).apply(pd.to_numeric, errors="coerce")
    vals.columns = [str(c) for c in vals.columns]
    rec["metric_cols_raw"] = int(vals.shape[1])
    keep, names = [], []
    for c in vals.columns:
        if "_" not in c:
            continue
        svc, kind = c.rsplit("_", 1)
        if kind.lower() not in KINDS or svc.lower() in IGNORE_SERVICES:
            continue
        keep.append(c)
        names.append(f"{canon(svc)}|{kind.lower()}")
    rec["metric_cols_ignored"] = int(vals.shape[1] - len(keep))
    vals = vals[keep]
    vals.columns = names
    vals = vals.T.groupby(level=0).mean().T          # two columns may get the same name after renaming: average them
    t0, t1 = int(np.floor(np.nanmin(t))), int(np.floor(np.nanmax(t)))
    sec = (np.floor(t) - t0).astype(int)
    vals["__sec"] = sec
    # one row per whole second. Seconds with no sample become empty rows (NaN)
    grid = vals.groupby("__sec").mean().reindex(range(t1 - t0 + 1))
    rec.update(t0=t0, t_end=t1, n_seconds=int(len(grid)), metric_cols=int(grid.shape[1]),
               metric_rows_raw=int(len(df)))
    miss_before = float(grid.isna().mean().mean())
    observed = grid.notna().to_numpy()               # the mask M: 1 where a value was measured
    grid = grid.ffill(limit=FFILL_LIMIT_S)
    miss_after_ffill = float(grid.isna().mean().mean())
    x = grid.to_numpy(dtype=float)
    base = x[:BASELINE_S]
    scaled, med, scale = robust_scale(x, base)
    filled = np.isfinite(scaled)
    scaled = np.where(filled, scaled, 0.0)           # longer gaps become 0. The mask says they were not measured
    constant = (np.nanstd(x, axis=0) == 0) | ~np.isfinite(np.nanstd(x, axis=0))
    rec.update(metric_missing_before=miss_before, metric_missing_after_ffill=miss_after_ffill,
               metric_zero_filled_frac=float(1 - filled.mean()),
               metric_constant_cols_in_case=int(constant.sum()),
               metric_extreme_frac=float((np.abs(scaled) > 8).mean()))
    return {"values": scaled.astype(np.float16), "observed": observed.astype(np.uint8),
            "columns": list(grid.columns), "constant": constant.tolist(),
            "baseline_median": med.tolist(), "baseline_scale": scale.tolist()}


def prep_logs(df, rec):
    """Step 1 for the logs of one case. Each line gets its second and service, its
    header is removed and its changing parts are masked. Returns a table that counts the
    lines per second, service, level and masked message."""
    tcol, t = io.pick_time_col(df, rec["t0"], rec["t_end"])
    mcol = io.pick_col(df, io.MSG_CANDIDATES)
    scol = io.pick_col(df, io.SRC_CANDIDATES)
    rec["log_lines_raw"] = int(len(df))
    if tcol is None or mcol is None:
        rec["log_status"] = "no usable time or message column"
        return None
    sec = np.floor(t.to_numpy(dtype=float)) - rec["t0"]
    ok = np.isfinite(sec) & (sec >= 0) & (sec < rec["n_seconds"])
    rec["log_lines_outside_range"] = int((~ok).sum())
    msg = df[mcol]
    empty = msg.isna().to_numpy() | (msg.astype(str).str.strip().isin(["", "nan", "None"])).to_numpy()
    rec["log_lines_empty"] = int((ok & empty).sum())
    ok &= ~empty
    raw = msg[ok].astype(str).to_numpy()
    # the same message appears many times, so each different message is masked only once
    uniq, inv = np.unique(raw, return_inverse=True)
    parts = [split_header(u) for u in uniq]
    lvl_u = np.array([p[0] for p in parts], dtype=object)
    masked_u = np.array([mask_log(p[1]) for p in parts], dtype=object)
    d = pd.DataFrame({"sec": sec[ok].astype(np.int32),
                      "svc": df.loc[ok, scol].map(canon).to_numpy() if scol else "unknown",
                      "lvl": lvl_u[inv], "masked": masked_u[inv]})
    agg = d.groupby(["sec", "svc", "lvl", "masked"], sort=False).size().rename("n").reset_index()
    agg["n"] = agg["n"].astype(np.int32)
    lv = d["lvl"].value_counts()
    rec.update(log_lines_kept=int(ok.sum()), log_raw_unique=int(len(uniq)),
               log_masked_unique=int(agg["masked"].nunique()),
               log_rows_aggregated=int(len(agg)), log_services=int(agg["svc"].nunique()),
               log_level_counts={k: int(v) for k, v in lv.items()}, log_status="ok")
    return agg


def is_error(status: pd.Series) -> np.ndarray:
    """Decide for each span whether it failed. A span is an error if its status is a gRPC
    error code (1 to 16), an HTTP code of 400 or more, or a text containing 'error'.
    A missing status (including pandas <NA>) counts as no error."""
    s = pd.to_numeric(status, errors="coerce").astype("float64")
    txt = status.astype(str).str.lower()
    code_err = (((s >= 1) & (s <= 16)) | (s >= 400)).fillna(False).to_numpy(dtype=bool)
    text_err = txt.str.contains("error", na=False).to_numpy(dtype=bool)
    return code_err | text_err


def prep_traces(df, rec):
    """Step 1 for the traces of one case. A span is one step of one request inside one
    service. Returns two tables:
      per second and service: number of spans, p50 and p90 duration, errors
      per second and pair of services: calls from the caller to the called service and
      their mean duration. The caller is found through each span's parent span."""
    tcol, t = io.pick_time_col(df, rec["t0"], rec["t_end"])
    svc_c = io.pick_col(df, ["servicename", "service_name", "service", "process.servicename"], contains="service")
    dcol = io.pick_col(df, io.DUR_CANDIDATES, contains="duration")
    span_c = io.pick_col(df, io.SPAN_CANDIDATES)
    par_c = io.pick_col(df, io.PARENT_CANDIDATES)
    st_c = io.pick_col(df, io.STATUS_CANDIDATES)
    rec["trace_spans_raw"] = int(len(df))
    rec["trace_time_col"] = tcol
    if tcol is None or svc_c is None or dcol is None:
        rec["trace_status"] = "no usable time, service or duration column"
        return None, None
    sec = np.floor(t.to_numpy(dtype=float)) - rec["t0"]
    ok = np.isfinite(sec) & (sec >= 0) & (sec < rec["n_seconds"])
    d = pd.DataFrame({"sec": sec.astype("float"), "svc": df[svc_c].map(canon),
                      "dur": pd.to_numeric(df[dcol], errors="coerce"),
                      "err": is_error(df[st_c]) if st_c else False})
    if span_c and par_c:
        # look up the service of each span's parent span: that is the calling service
        parent_svc = pd.Series(d["svc"].to_numpy(), index=df[span_c].astype(str))
        parent_svc = parent_svc[~parent_svc.index.duplicated()]
        d["src"] = df[par_c].astype(str).map(parent_svc).to_numpy()
    else:
        d["src"] = np.nan
    ok &= d["dur"].notna().to_numpy()
    rec["trace_spans_dropped"] = int((~ok).sum())
    d = d[ok]
    d["sec"] = d["sec"].astype(np.int32)
    g = d.groupby(["sec", "svc"], sort=False)["dur"]
    svc_tab = pd.DataFrame({"n": g.size(), "p50": g.median(), "p90": g.quantile(0.9),
                            "n_err": d.groupby(["sec", "svc"], sort=False)["err"].sum().astype(np.int32)}).reset_index()
    e = d[d["src"].notna() & (d["src"] != d["svc"])]   # calls inside one service are not edges
    ge = e.groupby(["sec", "src", "svc"], sort=False)["dur"]
    edge_tab = pd.DataFrame({"n": ge.size(), "mean_dur": ge.mean()}).reset_index().rename(columns={"svc": "dst"})
    for tab in (svc_tab, edge_tab):
        for c in tab.columns:
            if tab[c].dtype == "float64":             # half the size on disk, enough precision
                tab[c] = tab[c].astype(np.float32)
    rec.update(trace_spans_kept=int(len(d)), trace_services=int(d["svc"].nunique()),
               trace_edges=int(edge_tab[["src", "dst"]].drop_duplicates().shape[0]) if len(edge_tab) else 0,
               trace_spans_with_parent=int(d["src"].notna().sum()), trace_status="ok")
    return svc_tab, edge_tab


def run_cases(args):
    """Step 1: prepare every case (metrics, logs, traces) and save it in its own folder.
    With --redo-logs, only the logs of cases already prepared are done again."""
    raw, out = Path(args.raw_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    idx_p = next(iter(raw.rglob("cases.parquet")), None)
    index_df = pd.read_parquet(idx_p) if idx_p else None
    cases = io.find_case_dirs(raw)
    if args.max_cases:
        cases = cases[: args.max_cases]
    log(f"prep_rcaeval {VERSION}: {len(cases)} case folders found under {raw}")
    done = skipped = failed = 0
    t_start = time.time()
    for k, cdir in enumerate(cases, 1):
        meta = io.parse_case(cdir, raw)
        cdir_out = out / meta["system"] / meta["case"]
        if args.redo_logs and (cdir_out / "meta.json").exists():
            # logs only: used for version 2.1, which changed the log cleaning only
            try:
                rec = json.loads((cdir_out / "meta.json").read_text())
                if rec.get("logs_version") == VERSION and not args.force:
                    skipped += 1
                    continue
                for k_ in [k_ for k_ in rec if k_.startswith("log_")]:
                    rec.pop(k_)                         # remove the old log counts
                ldf, _ = io.read_signal(cdir, "logs")
                agg = prep_logs(ldf, rec) if ldf is not None and len(ldf) else None
                (cdir_out / "logs_tpl.parquet").unlink(missing_ok=True)   # old templates, made again in step 2
                if agg is not None:
                    agg.to_parquet(cdir_out / "logs_masked.parquet", index=False)
                rec["has_logs"] = agg is not None
                rec["flag_no_logs"] = not rec["has_logs"]
                rec["logs_version"] = VERSION
                (cdir_out / "meta.json").write_text(json.dumps(rec, indent=1, default=str))
                done += 1
            except Exception as e:
                failed += 1
                (cdir_out / "error.txt").write_text(traceback.format_exc())
                log(f"  FAILED (logs) {meta['case']}: {e!r}")
            if k % 10 == 0 or k == len(cases):
                log(f"  {k}/{len(cases)} cases, logs only ({time.time() - t_start:.0f}s) done={done} skipped={skipped} failed={failed}")
            continue
        if (cdir_out / "meta.json").exists() and not args.force:
            skipped += 1
            continue
        cdir_out.mkdir(parents=True, exist_ok=True)
        (cdir_out / "error.txt").unlink(missing_ok=True)     # clear an earlier failure before retrying
        rec = OrderedDict(meta)
        rec["fault_service"] = canon(meta["service"])
        try:
            inj, src = io.read_inject_time(cdir, meta["case"], index_df)
            rec["inject_time"], rec["inject_source"] = inj, src
            mdf, _ = io.read_signal(cdir, "metrics")
            if mdf is None or inj is None:
                raise ValueError("metrics or inject time missing")
            m = prep_metrics(mdf, rec)
            rec["inject_sec"] = int(np.floor(inj) - rec["t0"])
            rec["pre_s"], rec["post_s"] = rec["inject_sec"], rec["n_seconds"] - rec["inject_sec"]
            np.savez_compressed(cdir_out / "metrics.npz", values=m["values"], observed=m["observed"])
            (cdir_out / "metrics_columns.json").write_text(json.dumps(
                {"columns": m["columns"], "constant": m["constant"],
                 "baseline_median": m["baseline_median"], "baseline_scale": m["baseline_scale"]}))
            del mdf
            ldf, _ = io.read_signal(cdir, "logs")
            rec["has_logs"] = ldf is not None and len(ldf) > 0
            if rec["has_logs"]:
                agg = prep_logs(ldf, rec)
                if agg is not None:
                    agg.to_parquet(cdir_out / "logs_masked.parquet", index=False)
                    rec["has_logs"] = True
                else:
                    rec["has_logs"] = False
            del ldf
            tdf, _ = io.read_signal(cdir, "traces")
            rec["has_traces"] = tdf is not None and len(tdf) > 0
            if rec["has_traces"]:
                svc_tab, edge_tab = prep_traces(tdf, rec)
                if svc_tab is not None:
                    svc_tab.to_parquet(cdir_out / "traces_svc.parquet", index=False)
                    edge_tab.to_parquet(cdir_out / "traces_edge.parquet", index=False)
                    pre = svc_tab[svc_tab["sec"] < rec["inject_sec"]]["n"].sum()
                    rec["trace_spans_pre"], rec["trace_spans_post"] = int(pre), int(svc_tab["n"].sum() - pre)
                else:
                    rec["has_traces"] = False
            del tdf
            # quality flags: shown in the report and kept for later decisions. No case is dropped here
            rec["flag_short_post"] = bool(rec["post_s"] < 600)
            rec["flag_no_logs"] = not rec["has_logs"]
            rec["flag_sparse_traces_pre"] = bool(rec.get("has_traces") and rec.get("trace_spans_pre", 0)
                                                 < 0.05 * max(rec.get("trace_spans_post", 1), 1))
            rec["prep_version"] = VERSION
            rec["logs_version"] = VERSION
            (cdir_out / "meta.json").write_text(json.dumps(rec, indent=1, default=str))
            done += 1
        except Exception as e:
            failed += 1
            (cdir_out / "error.txt").write_text(traceback.format_exc())
            log(f"  FAILED {meta['case']}: {e!r}")
        if k % 10 == 0 or k == len(cases):
            log(f"  {k}/{len(cases)} cases ({time.time() - t_start:.0f}s) done={done} skipped={skipped} failed={failed}")
    log(f"Step 1 finished: {done} prepared, {skipped} already done, {failed} failed")
    (out / f"step1_log_{time.strftime('%Y%m%d_%H%M%S')}.txt").write_text("\n".join(RUNLOG))


# ============================================================ step 2: finalise
def drain_templates(masked_in_order):
    """Group the masked messages of one system into templates with Drain.
    Drain is a well-known log parser. It builds a small tree from the first words of each
    message and puts messages that are similar enough into the same group (a template).
    Words that differ inside a group become <*>. The messages are given in the order they
    first appear, so the result is the same on every run.
    Returns {masked message: template id} and the template table."""
    from drain3 import TemplateMiner
    from drain3.template_miner_config import TemplateMinerConfig
    cfg = TemplateMinerConfig()
    cfg.drain_sim_th = 0.4          # how similar two messages must be to share a template (0 to 1)
    cfg.drain_depth = 4             # depth of Drain's tree
    cfg.drain_max_children = 100    # most branches per tree node
    cfg.parametrize_numeric_tokens = True
    cfg.profiling_enabled = False
    miner = TemplateMiner(config=cfg)
    cluster_of = {}
    for msg in masked_in_order:
        r = miner.add_log_message(msg)
        cluster_of[msg] = r["cluster_id"]
    clusters = {c.cluster_id: c.get_template() for c in miner.drain.clusters}
    ids = {cid: i for i, cid in enumerate(sorted(clusters))}   # template ids 0, 1, 2, ...
    mapping = {m: ids[c] for m, c in cluster_of.items()}
    table = pd.DataFrame({"tpl_id": list(ids.values()),
                          "template": [clusters[c] for c in ids]})
    return mapping, table


def build_windows(meta, W):
    """Cut one case into windows of W seconds, starting after the 300 s baseline.
    Label 1 if the window ends after the fault starts, else 0. A window that has the
    fault start inside it is marked as a transition window."""
    T, inj, stride = meta["n_seconds"], meta["inject_sec"], STRIDE[W]
    rows = []
    for s in range(BASELINE_S, T - W + 1, stride):
        e = s + W
        transition = s < inj < e
        rows.append((meta["case"], s, e, int(e > inj), int(transition)))
    return rows


def make_splits(cases_by_fault, seed):
    """One split of the cases into train (60%), validation (20%) and test (20%).
    Each fault type is split on its own, so every part holds every fault type."""
    rng = np.random.default_rng(seed)
    parts = {"train": [], "val": [], "test": []}
    for fault, cases in sorted(cases_by_fault.items()):
        c = sorted(cases)
        rng.shuffle(c)
        n = len(c)
        n_tr = int(round(SPLIT_FRACTIONS[0] * n))
        n_va = int(round(SPLIT_FRACTIONS[1] * n))
        parts["train"] += c[:n_tr]
        parts["val"] += c[n_tr:n_tr + n_va]
        parts["test"] += c[n_tr + n_va:]
    return {k: sorted(v) for k, v in parts.items()}


def run_finalise(args):
    """Step 2, for each system: fix the list of services and metrics, build the metric
    tensors, find the log templates, cut the windows and make the splits."""
    out = Path(args.out_dir)
    systems = [p.name for p in sorted(out.iterdir()) if p.is_dir() and p.name in io.SYSTEMS]
    for system in systems:
        sdir = out / system
        if (sdir / "_finalised.json").exists() and not args.force:
            log(f"{system}: already finalised, skipping (use --force to redo)")
            continue
        metas = []
        for m in sorted(sdir.glob("*/meta.json")):
            metas.append(json.loads(m.read_text()))
        log(f"{system}: finalising {len(metas)} cases")
        # ---- one fixed list of services and metric columns for the whole system.
        # A column that never changes in any case carries no information and is dropped
        col_sets, const_all = {}, {}
        for meta in metas:
            info = json.loads((sdir / meta["case"] / "metrics_columns.json").read_text())
            for c, k in zip(info["columns"], info["constant"]):
                const_all[c] = const_all.get(c, True) and bool(k)
                col_sets[c] = col_sets.get(c, 0) + 1
        dropped_const = sorted(c for c, k in const_all.items() if k)
        kept_cols = sorted(c for c in col_sets if c not in dropped_const)
        services = set(c.split("|")[0] for c in kept_cols)
        for meta in metas:
            for f, col in (("logs_masked.parquet", "svc"), ("traces_svc.parquet", "svc")):
                p = sdir / meta["case"] / f
                if p.exists():
                    services |= set(pd.read_parquet(p, columns=[col])[col].unique())
        services = sorted(s for s in services if s not in IGNORE_SERVICES and s != "unknown")
        s_idx, k_idx = {s: i for i, s in enumerate(services)}, {k: i for i, k in enumerate(KINDS)}
        # ---- metric tensors X [seconds, services, kinds] and the mask M (1 = measured)
        for meta in metas:
            cd = sdir / meta["case"]
            info = json.loads((cd / "metrics_columns.json").read_text())
            z = np.load(cd / "metrics.npz")
            T = z["values"].shape[0]
            X = np.zeros((T, len(services), len(KINDS)), dtype=np.float16)
            M = np.zeros((T, len(services), len(KINDS)), dtype=np.uint8)
            for j, c in enumerate(info["columns"]):
                if c in dropped_const:
                    continue
                svc, kind = c.split("|")
                if svc in s_idx:
                    X[:, s_idx[svc], k_idx[kind]] = z["values"][:, j]
                    M[:, s_idx[svc], k_idx[kind]] = z["observed"][:, j]
            np.savez_compressed(cd / "metrics_tensor.npz", X=X, M=M)
        # ---- logs: Drain templates, found once for all cases of the system
        n_unique = n_templates = 0
        log_cases = [m for m in metas if (sdir / m["case"] / "logs_masked.parquet").exists()]
        if log_cases:
            order, seen = [], set()
            for meta in log_cases:
                d = pd.read_parquet(sdir / meta["case"] / "logs_masked.parquet", columns=["sec", "masked"])
                for msg in d.sort_values("sec", kind="stable")["masked"].unique():
                    if msg not in seen:
                        seen.add(msg)
                        order.append(msg)
            n_unique = len(order)
            log(f"{system}: Drain on {n_unique:,} unique masked log messages")
            mapping, table = drain_templates(order)
            del order, seen
            counts = {}
            for meta in log_cases:
                cd = sdir / meta["case"]
                d = pd.read_parquet(cd / "logs_masked.parquet")
                d["tpl_id"] = d["masked"].map(mapping).astype(np.int32)
                d["svc_id"] = d["svc"].map(s_idx).fillna(-1).astype(np.int16)
                if "lvl" not in d.columns:
                    d["lvl"] = "NONE"
                d["lvl"] = d["lvl"].astype(str)
                out_t = d.groupby(["sec", "svc_id", "tpl_id", "lvl"], sort=True)["n"].sum().reset_index()
                out_t.to_parquet(cd / "logs_tpl.parquet", index=False)
                for tid, n in d.groupby("tpl_id")["n"].sum().items():
                    counts[tid] = counts.get(tid, 0) + int(n)
            table["total_count"] = table["tpl_id"].map(counts).fillna(0).astype(np.int64)
            table.to_parquet(sdir / "templates.parquet", index=False)
            n_templates = len(table)
            log(f"{system}: {n_templates:,} templates")
        # ---- traces: add the service numbers from the fixed list
        for meta in metas:
            cd = sdir / meta["case"]
            if (cd / "traces_svc.parquet").exists():
                t = pd.read_parquet(cd / "traces_svc.parquet")
                t["svc_id"] = t["svc"].map(s_idx).fillna(-1).astype(np.int16)
                t.to_parquet(cd / "traces_svc.parquet", index=False)
                e = pd.read_parquet(cd / "traces_edge.parquet")
                e["src_id"] = e["src"].map(s_idx).fillna(-1).astype(np.int16)
                e["dst_id"] = e["dst"].map(s_idx).fillna(-1).astype(np.int16)
                e.to_parquet(cd / "traces_edge.parquet", index=False)
        # ---- windows and labels
        win_counts = {}
        for W in WINDOWS:
            rows = []
            for meta in metas:
                rows += build_windows(meta, W)
            w = pd.DataFrame(rows, columns=["case", "start", "end", "label", "transition"])
            w.to_parquet(sdir / f"windows_{W}s.parquet", index=False)
            win_counts[W] = {"windows": int(len(w)), "label_1": int(w["label"].sum()),
                             "transition": int(w["transition"].sum())}
        # ---- 5 repeated splits by case. Each fault type is split on its own
        by_fault = {}
        for meta in metas:
            by_fault.setdefault(meta["fault"], []).append(meta["case"])
        splits = [make_splits(by_fault, SEED + r) for r in range(N_SPLITS)]
        (sdir / "splits.json").write_text(json.dumps(splits, indent=1))
        layout = {"system": system, "services": services, "kinds": KINDS,
                  "metric_columns_kept": kept_cols, "metric_columns_dropped_constant": dropped_const,
                  "baseline_s": BASELINE_S, "windows": WINDOWS, "stride": STRIDE,
                  "log_unique_masked": n_unique, "log_templates": n_templates,
                  "window_counts": win_counts, "n_cases": len(metas), "prep_version": VERSION}
        (sdir / "layout.json").write_text(json.dumps(layout, indent=1))
        (sdir / "_finalised.json").write_text(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S")}))
        log(f"{system}: {len(services)} services, {len(kept_cols)} metric columns kept, "
            f"{len(dropped_const)} constant dropped, windows(30s)={win_counts[30]}")
    (out / f"step2_log_{time.strftime('%Y%m%d_%H%M%S')}.txt").write_text("\n".join(RUNLOG))


# ============================================================== step 3: report
def auc(y, s):
    """Area under the ROC curve: 1.0 means the score s separates the labels y perfectly,
    0.5 means it is no better than chance."""
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else float("nan")


def run_report(args):
    """Step 3: write the preparation report and the leakage checks.
    The time-only control uses the window start time as if it were an anomaly score.
    A high value shows that time alone gives the label away, which is why models never
    see the time."""
    out, rep = Path(args.out_dir), Path(args.report_dir)
    rep.mkdir(parents=True, exist_ok=True)
    metas = [json.loads(p.read_text()) for p in sorted(out.glob("*/*/meta.json"))]
    inv = pd.DataFrame(metas)
    errors = [str(p.parent.name) for p in out.glob("*/*/error.txt")]
    if inv.empty:
        sys.exit(f"No prepared cases found in {out}. {len(errors)} cases failed: see error.txt in each case folder.")
    inv.to_csv(rep / "prepared_case_inventory.csv", index=False)
    rows = []
    for system, g in inv.groupby("system"):
        lay = json.loads((out / system / "layout.json").read_text())
        rows += [
            (system, "Cases", "prepared", len(g), ""),
            (system, "Metrics", "raw columns (median per case)", g["metric_cols_raw"].median(), ""),
            (system, "Metrics", "columns after ignoring non-metric/istio-init", g["metric_cols"].median(), ""),
            (system, "Metrics", "columns constant in every case (dropped)", len(lay["metric_columns_dropped_constant"]), ""),
            (system, "Metrics", "columns kept for the model (union over all cases)", len(lay["metric_columns_kept"]), "some cases have extra columns"),
            (system, "Metrics", "missing values before filling (mean %)", round(100 * g["metric_missing_before"].mean(), 3), ""),
            (system, "Metrics", "missing after 5 s forward fill (mean %)", round(100 * g["metric_missing_after_ffill"].mean(), 3), ""),
            (system, "Metrics", "values set to 0 with mask (mean %)", round(100 * g["metric_zero_filled_frac"].mean(), 3), ""),
            (system, "Metrics", "scaled values beyond +-8 (mean %)", round(100 * g["metric_extreme_frac"].mean(), 3), "asinh scale"),
            (system, "Layout", "services", len(lay["services"]), ""),
        ]
        if "log_lines_raw" in g:
            rows += [
                (system, "Logs", "raw lines (total)", int(g["log_lines_raw"].fillna(0).sum()), ""),
                (system, "Logs", "empty messages dropped (total)", int(g.get("log_lines_empty", pd.Series(dtype=float)).fillna(0).sum()), ""),
                (system, "Logs", "lines kept (total)", int(g["log_lines_kept"].fillna(0).sum()), ""),
                (system, "Logs", "distinct raw messages (sum over cases)", int(g.get("log_raw_unique", pd.Series(dtype=float)).fillna(0).sum()), ""),
                (system, "Logs", "unique masked messages", lay["log_unique_masked"], ""),
                (system, "Logs", "Drain templates", lay["log_templates"], ""),
                (system, "Logs", "cases without logs", int(g["flag_no_logs"].sum()), ""),
            ]
            if "log_level_counts" in g:
                tot = {}
                for d_ in g["log_level_counts"].dropna():
                    for k_, v_ in (d_ if isinstance(d_, dict) else {}).items():
                        tot[k_] = tot.get(k_, 0) + v_
                n_all = max(sum(tot.values()), 1)
                for k_, v_ in sorted(tot.items(), key=lambda kv: -kv[1]):
                    rows.append((system, "Logs", f"lines with level {k_} (%)", round(100 * v_ / n_all, 3), ""))
        if g["has_traces"].any():
            gt = g[g["has_traces"]]
            rows += [
                (system, "Traces", "raw spans (total)", int(gt["trace_spans_raw"].sum()), ""),
                (system, "Traces", "spans kept (total)", int(gt["trace_spans_kept"].sum()), ""),
                (system, "Traces", "spans with a parent (%)", round(100 * gt["trace_spans_with_parent"].sum() / gt["trace_spans_kept"].sum(), 2), ""),
                (system, "Traces", "service edges (median per case)", gt["trace_edges"].median(), ""),
                (system, "Traces", "cases with sparse traces before the fault", int(gt["flag_sparse_traces_pre"].sum()), ""),
            ]
        for W, c in lay["window_counts"].items():
            rows += [(system, "Windows", f"{W}s windows (label 1 share %)", c["windows"], round(100 * c["label_1"] / c["windows"], 1)),
                     (system, "Windows", f"{W}s transition windows", c["transition"], "")]
        rows.append((system, "Quality", "cases short after the fault (< 600 s)", int(g["flag_short_post"].sum()), ""))
    report = pd.DataFrame(rows, columns=["system", "signal", "item", "value", "note"])
    report.to_csv(rep / "prep_report.csv", index=False)
    # ---- leakage checks: things that would let the model see the answer
    checks = []
    for system in sorted(inv["system"].unique()):
        sdir = out / system
        splits = json.loads((sdir / "splits.json").read_text())
        w = pd.read_parquet(sdir / "windows_30s.parquet")
        for r, sp in enumerate(splits):
            overlap = len(set(sp["train"]) & set(sp["test"])) + len(set(sp["train"]) & set(sp["val"])) + len(set(sp["val"]) & set(sp["test"]))
            test = w[w["case"].isin(sp["test"])]
            checks.append({"system": system, "split": r, "check": "cases shared between train, val, test", "value": overlap, "expected": 0})
            checks.append({"system": system, "split": r, "check": "time-only control AUC (window start, test cases)",
                           "value": round(auc(test["label"], test["start"]), 3),
                           "expected": "close to 1: time must never be a model input"})
        checks.append({"system": system, "split": "-", "check": "windows inside the scaling baseline (first 300 s)",
                       "value": int((w["start"] < BASELINE_S).sum()), "expected": 0})
        g = inv[inv["system"] == system]
        checks.append({"system": system, "split": "-", "check": "cases with fault inside the scaling baseline",
                       "value": int((g["inject_sec"] < BASELINE_S).sum()), "expected": 0})
    pd.DataFrame(checks).to_csv(rep / "leakage_checks.csv", index=False)
    summary = {"prep_version": VERSION, "cases_prepared": int(len(inv)), "cases_failed": errors,
               "report_rows": int(len(report)), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    (rep / "prep_summary.json").write_text(json.dumps(summary, indent=1))
    log(f"Report written to {rep}: {len(inv)} cases, {len(errors)} failed")
    print(report.to_string(index=False))
    print(pd.DataFrame(checks).groupby(["system", "check"])["value"].agg(lambda v: list(v)[:5]).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["cases", "finalise", "report"])
    ap.add_argument("--raw-dir", default="/content/data/rcaeval")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--report-dir", default=None)
    ap.add_argument("--max-cases", type=int, default=0)     # for a quick test: prepare only this many cases
    ap.add_argument("--force", action="store_true", help="redo steps already done")
    ap.add_argument("--redo-logs", action="store_true",
                    help="step 1: re-prepare only the logs of cases already prepared (metrics and traces kept)")
    a = ap.parse_args()
    if a.step == "cases":
        run_cases(a)
    elif a.step == "finalise":
        run_finalise(a)
    else:
        if not a.report_dir:
            sys.exit("--report-dir is required for the report step")
        run_report(a)


if __name__ == "__main__":
    main()
