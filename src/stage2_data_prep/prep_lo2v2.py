#!/usr/bin/env python3
"""
AMSFuse - Stage 2b: prepare the LO2v2 dataset (logs and metrics).

What LO2v2 is
    Logs and metrics from Light-OAuth2, a small system of 7 microservices that handle
    OAuth2 log-ins (client, code, key, refresh-token, service, token, user) plus a MySQL
    database. Each of the 115 runs plays 54 tests in a random order. One test is
    "correct" (normal use of the API). The other 53 are "error" tests, each of which
    adds one kind of wrong API call (for example a wrong password, giving HTTP 401).
    Each test lasts a random 20 to 180 seconds.

    In this project an error test counts as an anomaly (label 1) and the correct test
    as normal (label 0). So, unlike RCAEval, most of each run is labelled anomalous.

What this script produces (the same layout as the RCAEval preparation, so the models
in Stage 3 can read both datasets in the same way)
    For every run, in <out-dir>/<run>/:
      metrics_tensor.npz   X[second, service, kind] scaled values and M = 1 where observed.
                           The kinds are the same 8 as RCAEval. LO2v2 fills cpu, mem and
                           diskio. The other 5 have no matching metric and stay empty (M = 0).
      metrics_extra.npz    extra LO2v2-only metrics: network bytes in and out, network
                           errors, memory allocation failures (same scaling)
      labels.parquet       for every second: which test was running and its label
      logs_masked.parquet  log lines counted per second, service, level and masked message
      meta.json            details and before/after counts for this run
    For the whole dataset, after the "finalise" step:
      templates.parquet    log templates found by Drain (a tool that groups similar log lines)
      logs_tpl.parquet     per run: second, service, template, level, count
      windows_{10,30}s.parquet, splits.json, layout.json

How to run (Google Colab, CPU runtime)
    1. Download two files from Zenodo (4.2 GB in total, the cells in the notebook do this):
         light-oauth2-logs.zip  (2.9 GB)   the 7 OAuth2 service logs, one file per test
         LO2v2-metrics.zip      (1.3 GB)   one CSV per container per run, one row per second
    2. python prep_lo2v2.py runs     --zip-dir /content/lo2v2 --out-dir <Drive>/processed/lo2v2
    3. python prep_lo2v2.py finalise --out-dir <Drive>/processed/lo2v2
    4. python prep_lo2v2.py report   --out-dir <Drive>/processed/lo2v2 --report-dir <Drive>/reports/stage2b
    Each step can be run again: finished runs are skipped (use --force to redo them).

Design choices (explained in Chapter 3)
    - Scaling uses only the first 300 seconds of each run, as for RCAEval. Nothing about
      the labels is used to scale. Windows inside those 300 seconds are not used.
    - Most metrics in the CSV files are running totals (for example, total CPU seconds
      used since the container started). They are turned into per-second rates.
    - Only the 7 OAuth2 services and the database are used. The monitoring containers
      (Prometheus, cAdvisor, node exporter, Jaeger) are left out because they watch the
      system rather than serve users.
    - The report checks that test length and test position no longer give the label away.
      In the first LO2 release they did (normal tests 60 s, error tests 10 s, fixed order).

Source
    Bakhtin, A., Nyyssölä, J., Esposito, M., Mäntylä, M. and Taibi, D. (2026) LO2v2: An
    Updated and Improved Microservice Dataset of Logs and Metrics. Zenodo.
    https://doi.org/10.5281/zenodo.18937117 (data licence CC BY 4.0)
"""
import argparse
import io as pyio
import json
import re
import sys
import time
import traceback
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd

import prep_rcaeval as rc      # Stage 2a: shared scaling, log masking, Drain and splits

VERSION = "1.4"
SEED = rc.SEED                  # 42, the same seed as everywhere else in the project
BASELINE_S = rc.BASELINE_S      # 300 seconds, the same as RCAEval
KINDS = rc.KINDS                # the 8 RCAEval metric kinds, in the same order
EXTRA_KINDS = ["net_rx", "net_tx", "net_err", "mem_fail"]
WINDOWS = [10, 30]              # LO2v2 tests last 20-180 s, so 60 s windows would mix tests
STRIDE = {10: 5, 30: 10}
N_SPLITS = 5

LOGS_ZIP = "light-oauth2-logs.zip"
METRICS_ZIP = "LO2v2-metrics.zip"
SERVICES = ["client", "code", "key", "refresh-token", "service", "token", "user", "mysqldb"]

# Which LO2v2 columns become which metric kind. "rate" means the column is a running
# total, so the change per second is used.
METRIC_MAP = {
    "cpu": (["container_cpu_usage_seconds_total"], "rate"),                       # CPU cores in use
    "mem": (["container_memory_working_set_bytes"], "level"),                     # memory in use
    "diskio": (["container_fs_reads_bytes_total", "container_fs_writes_bytes_total"], "rate"),
    "net_rx": (["container_network_receive_bytes_total"], "rate"),
    "net_tx": (["container_network_transmit_bytes_total"], "rate"),
    "net_err": (["container_network_receive_errors_total", "container_network_transmit_errors_total"], "rate"),
    "mem_fail": (["container_memory_failures_total"], "rate"),
}

# One LO2v2 service log line looks like this:
#   10:54:56.184 [XNIO-1 task-2]  kvYEXZBLSxCX1hjgqzLfOg DEBUG c.n.openapi.ApiNormalisedPath <init> - message
# time, [thread], optional request id, level, logger (Java class), method, " - ", message.
LO2_LINE = re.compile(
    r"^(?P<h>\d{2}):(?P<m>\d{2}):(?P<s>\d{2})[.,](?P<ms>\d{1,3})\s+\[[^\]]*\]\s+(?:\S+\s+)??"
    r"(?P<lvl>TRACE|DEBUG|INFO|WARN|WARNING|ERROR|FATAL)\s+(?P<logger>\S+)\s+(?P<method>\S+)\s+-\s?(?P<msg>.*)$")

# UUIDs (5058cead-e2a4-4c61-99e4-d744451223eb) and long hex or base64-like request ids.
# Replacing these first, in one quick pass, leaves far fewer distinct messages to mask.
QUICK_ID = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
                      r"|\b[0-9a-fA-F]{12,}\b")

RUNLOG = []


def log(msg):
    """Print a message with the time and keep it for the step log file."""
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    RUNLOG.append(line)


def service_name(container: str) -> str:
    """Short service name: 'light-oauth2-oauth2-refresh-token-1' -> 'refresh-token'."""
    s = container.lower()
    s = re.sub(r"\.log$|-metrics\.csv$", "", s)
    s = re.sub(r"^light-oauth2-", "", s)
    s = re.sub(r"^oauth2-", "", s)
    s = re.sub(r"-\d+$", "", s)
    return s


ERROR_CODE = re.compile(r"_[45]\d\d(?:_|$)")


def is_error_test(name: str) -> bool:
    """Every LO2v2 error test has the HTTP error code it triggers in its name, for example
    'invalid_password_401' or 'register_client_400_clientProfile'. The normal test has no
    such code. The report lists the test names that were treated as normal, to check this."""
    return bool(ERROR_CODE.search(str(name)))


def run_start_of(run: str) -> int:
    """The run folder name holds its start time: LO2_run_1738661358 -> 1738661358."""
    return int(run.rsplit("_", 1)[-1])


# ===================================================================== metrics
def read_container_metrics(zf, member):
    """Read one container CSV from inside the metrics zip."""
    with zf.open(member) as f:
        return pd.read_csv(f, low_memory=False)


def to_kind_series(df, cols, how):
    """Build one metric kind from LO2v2 columns. For running totals, use the change per
    second. A negative change means the counter restarted, so that second becomes empty."""
    present = [c for c in cols if c in df.columns]
    if not present:
        return None
    v = df[present].apply(pd.to_numeric, errors="coerce").sum(axis=1, min_count=1)
    if how == "rate":
        dt = df["timestamp"].diff()
        v = v.diff() / dt.where(dt > 0)
        v = v.where(v >= 0)
    return v


def prep_run_metrics(zf, members, rec):
    """Turn the per-container CSVs of one run into per-second, per-service arrays, and
    read the test name at every second (this gives the labels)."""
    tables, labels = {}, None
    for m in members:
        svc = service_name(m.split("/")[-1].split("-", 3)[-1]) if "-light-oauth2-" in m else None
        if svc not in SERVICES:
            continue
        df = read_container_metrics(zf, m)
        df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
        df = df.dropna(subset=["timestamp"]).sort_values("timestamp").drop_duplicates("timestamp")
        tables[svc] = df
        if labels is None or len(df) > len(labels):
            labels = df[["timestamp", "test"]].copy()
    if not tables:
        raise ValueError("no OAuth2 service metric files found for this run")
    t0 = int(min(t["timestamp"].min() for t in tables.values()))
    t1 = int(max(t["timestamp"].max() for t in tables.values()))
    T = t1 - t0 + 1
    rec.update(t0=t0, t_end=t1, n_seconds=T, metric_services=sorted(tables))
    all_kinds = KINDS + EXTRA_KINDS
    raw = np.full((T, len(SERVICES), len(all_kinds)), np.nan)
    for svc, df in tables.items():
        sec = (df["timestamp"].astype(int) - t0).to_numpy()
        for kind, (cols, how) in METRIC_MAP.items():
            v = to_kind_series(df, cols, how)
            if v is not None:
                raw[sec, SERVICES.index(svc), all_kinds.index(kind)] = v.to_numpy(dtype=float)
    observed = np.isfinite(raw)
    used = [all_kinds.index(k) for k in METRIC_MAP]
    rec["metric_missing_before"] = float(1 - observed[:, :, used].mean())
    # where the missing values are: per metric kind, per service, and seconds with no row at all
    rec["metric_missing_by_kind"] = {k: round(float(1 - observed[:, :, all_kinds.index(k)].mean()), 4) for k in METRIC_MAP}
    rec["metric_missing_by_service"] = {s_: round(float(1 - observed[:, i, used].mean()), 4) for i, s_ in enumerate(SERVICES)}
    rows_seen = np.zeros(T, dtype=bool)
    for df in tables.values():
        rows_seen[(df["timestamp"].astype(int) - t0).to_numpy()] = True
    rec["metric_seconds_without_any_row"] = int((~rows_seen).sum())
    # fill short gaps (up to 5 s) with the last value, as for RCAEval
    filled = pd.DataFrame(raw.reshape(T, -1)).ffill(limit=rc.FFILL_LIMIT_S).to_numpy().reshape(raw.shape)
    flat = filled.reshape(T, -1)
    scaled, _, _ = rc.robust_scale(flat, flat[:BASELINE_S])
    scaled = scaled.reshape(raw.shape)
    ok = np.isfinite(scaled)
    scaled = np.where(ok, scaled, 0.0)
    rec["metric_missing_after_fill"] = float(1 - ok[:, :, [all_kinds.index(k) for k in METRIC_MAP]].mean())
    nk = len(KINDS)
    X, M = scaled[:, :, :nk].astype(np.float16), observed[:, :, :nk].astype(np.uint8)
    XE, ME = scaled[:, :, nk:].astype(np.float16), observed[:, :, nk:].astype(np.uint8)
    # labels per second: the test running at that second (from the metric CSV)
    lab = pd.DataFrame({"sec": np.arange(T)})
    labels["sec"] = labels["timestamp"].astype(int) - t0
    lab = lab.merge(labels[["sec", "test"]], on="sec", how="left")
    # LO2v2 collects no metrics in the short pause between two tests (about 11 s each).
    # Those seconds belong to no test: they are marked "gap", with label -1 and test_idx -1,
    # instead of being given the name of a neighbouring test.
    gap = lab["test"].isna()
    lab["test"] = lab["test"].fillna("gap").astype(str)
    lab["label"] = np.where(gap, -1, lab["test"].map(is_error_test).astype(int)).astype(np.int8)
    in_test = lab.loc[~gap, "test"]
    idx = (in_test != in_test.shift()).cumsum() - 1        # a new number each time the test changes
    lab["test_idx"] = -1
    lab.loc[~gap, "test_idx"] = idx.to_numpy()
    lab["test_idx"] = lab["test_idx"].astype(np.int16)
    rec["seconds_in_gaps"] = int(gap.sum())
    return X, M, XE, ME, lab


# ======================================================================== logs
def split_lo2_line(line: str):
    """Split one LO2v2 log line into (time of day in seconds, level, readable body).
    The body keeps the Java class and method, e.g. 'ApiNormalisedPath <init>: path = ...'.
    Lines without a time (exception 'at ...' lines) return None for the time."""
    m = LO2_LINE.match(line)
    if not m:
        if rc.STACK_LINE.match(line):
            return None, "STACK", line.strip()
        return None, "NONE", line.strip()
    tod = int(m["h"]) * 3600 + int(m["m"]) * 60 + int(m["s"]) + int(m["ms"].ljust(3, "0")) / 1000
    lvl = rc.LEVEL_NORM.get(m["lvl"], m["lvl"])
    body = f'{m["logger"].rsplit(".", 1)[-1]} {m["method"]}: {m["msg"]}'
    return tod, lvl, body.strip()


def prep_run_logs(zf, members, rec):
    """Read the service logs of one run (one file per service per test), give every line
    a full timestamp, mask variable parts and count lines per second, service and level.

    The files are read line by line and only the counts are kept, so memory use stays
    small even when one log file is very large (some LO2v2 test logs reach several GB)."""
    from collections import Counter
    start = run_start_of(rec["run"])
    day0 = start - start % 86400           # midnight (UTC) of the run's first day
    counts, levels = Counter(), Counter()
    mask_cache = {}                        # the same message is masked only once
    n_raw = n_no_time = n_outside = n_kept = 0
    biggest = (0, "")
    for m in members:
        svc = service_name(m.split("/")[-1])
        if svc not in SERVICES:
            continue
        size = zf.getinfo(m).file_size
        biggest = max(biggest, (size, m.split("/")[-2] + "/" + m.split("/")[-1]))
        last_t = None
        with zf.open(m) as f:
            for line in pyio.TextIOWrapper(f, encoding="utf-8", errors="replace"):
                line = line.rstrip("\n")
                if not line.strip():
                    continue
                n_raw += 1
                tod, lvl, body = split_lo2_line(line)
                if tod is None:
                    n_no_time += 1
                    t = last_t               # exception lines belong to the line above them
                else:
                    t = day0 + tod
                    if t < start - 3600:     # the run went past midnight
                        t += 86400
                    last_t = t
                if t is None:
                    continue
                sec = int(t) - rec["t0"]
                if sec < 0 or sec >= rec["n_seconds"]:
                    n_outside += 1
                    continue
                pre = QUICK_ID.sub("<ID>", body)
                masked = mask_cache.get(pre)
                if masked is None:
                    masked = rc.mask_log(pre)
                    if len(mask_cache) > 500_000:     # keep the cache from growing without limit
                        mask_cache.clear()
                    mask_cache[pre] = masked
                counts[(sec, svc, lvl, masked)] += 1
                levels[lvl] += 1
                n_kept += 1
    rec.update(log_lines_raw=n_raw, log_lines_without_time=n_no_time, log_lines_outside_run=n_outside,
               log_lines_kept=n_kept, log_largest_file_mb=round(biggest[0] / 1e6, 1),
               log_largest_file=biggest[1])
    if not counts:
        rec["log_status"] = "no service log lines"
        return None
    agg = pd.DataFrame([(k[0], k[1], k[2], k[3], v) for k, v in counts.items()],
                       columns=["sec", "svc", "lvl", "masked", "n"])
    agg["sec"] = agg["sec"].astype(np.int32)
    agg["n"] = agg["n"].astype(np.int32)
    rec.update(log_masked_unique=int(agg["masked"].nunique()),
               log_level_counts=dict(levels), log_status="ok")
    return agg


# ===================================================================== step 1: runs
def run_runs(args):
    zdir, out = Path(args.zip_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mz = zipfile.ZipFile(zdir / METRICS_ZIP)
    lz = zipfile.ZipFile(zdir / LOGS_ZIP)
    metric_members = [i.filename for i in mz.infolist() if i.filename.endswith("-metrics.csv")]
    log_members = [i.filename for i in lz.infolist() if i.filename.endswith(".log")]
    runs = sorted({re.search(r"(LO2_run_\d+)", m).group(1) for m in metric_members})
    if args.max_runs:
        runs = runs[: args.max_runs]
    log(f"prep_lo2v2 {VERSION}: {len(runs)} runs, {len(metric_members)} metric files, {len(log_members)} log files")
    log("  each run takes about a minute; a line is printed after every run")
    by_run_m, by_run_l = {}, {}
    for m in metric_members:
        by_run_m.setdefault(re.search(r"(LO2_run_\d+)", m).group(1), []).append(m)
    for m in log_members:
        r = re.search(r"(LO2_run_\d+)", m)
        if r:
            by_run_l.setdefault(r.group(1), []).append(m)
    done = skipped = failed = 0
    t_start = time.time()
    for k, run in enumerate(runs, 1):
        rdir = out / run
        if (rdir / "meta.json").exists() and not args.force:
            skipped += 1
            continue
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "error.txt").unlink(missing_ok=True)
        rec = OrderedDict(run=run, case=run, system="lo2v2", run_start=run_start_of(run))
        try:
            X, M, XE, ME, lab = prep_run_metrics(mz, by_run_m.get(run, []), rec)
            np.savez_compressed(rdir / "metrics_tensor.npz", X=X, M=M)
            np.savez_compressed(rdir / "metrics_extra.npz", X=XE, M=ME)
            lab.to_parquet(rdir / "labels.parquet", index=False)
            tests = lab[lab["test_idx"] >= 0].groupby("test_idx").agg(test=("test", "first"), start=("sec", "min"),
                                                 end=("sec", "max"), label=("label", "first"))
            tests["length_s"] = tests["end"] - tests["start"] + 1
            tests.to_csv(rdir / "tests.csv")
            rec.update(n_tests=int(len(tests)), n_error_tests=int(tests["label"].sum()),
                       correct_test_position=int(tests.index[tests["label"] == 0][0]) if (tests["label"] == 0).any() else -1,
                       correct_test_length_s=int(tests.loc[tests["label"] == 0, "length_s"].sum()),
                       share_seconds_label_1=float((lab.loc[lab["label"] >= 0, "label"] == 1).mean()))   # gap seconds (label -1) left out
            agg = prep_run_logs(lz, by_run_l.get(run, []), rec)
            rec["has_logs"] = agg is not None
            if agg is not None:
                agg.to_parquet(rdir / "logs_masked.parquet", index=False)
            rec["has_traces"] = False      # LO2v2 traces are almost empty (see the dataset paper)
            rec["prep_version"] = VERSION
            (rdir / "meta.json").write_text(json.dumps(rec, indent=1, default=str))
            done += 1
        except Exception as e:
            failed += 1
            (rdir / "error.txt").write_text(traceback.format_exc())
            log(f"  FAILED {run}: {e!r}")
        if done or failed:
            per_run = (time.time() - t_start) / max(done + failed, 1)
            left = (len(runs) - k) * per_run / 60
        else:
            per_run, left = 0, 0
        try:
            import resource
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024   # MB on Linux
        except Exception:
            peak = float("nan")
        log(f"  {k}/{len(runs)} {run}: done={done} skipped={skipped} failed={failed} "
            f"({per_run:.0f} s per run, about {left:.0f} min left, peak memory {peak:,.0f} MB)")
    log(f"Step 1 finished: {done} prepared, {skipped} already done, {failed} failed")
    (out / f"step1_log_{time.strftime('%Y%m%d_%H%M%S')}.txt").write_text("\n".join(RUNLOG))


# =================================================================== step 2: finalise
MAX_GAP_SHARE = 0.2     # a window may contain at most 20% gap seconds and still count as clean


def build_windows(run, lab, W):
    """Cut a run into windows of W seconds (after the 300 s baseline). A window takes the
    label of the test it covers. A window is marked 'mixed', so it can be left out of
    evaluation like the transition windows in RCAEval, when it covers two tests, or when
    more than 20% of it falls in a gap between tests (where no metrics were collected)."""
    T, rows = len(lab), []
    test_at = lab["test_idx"].to_numpy()
    label_at = lab["label"].to_numpy()
    for s in range(BASELINE_S, T - W + 1, STRIDE[W]):
        e = s + W
        idx, lab_w = test_at[s:e], label_at[s:e]
        in_test = idx >= 0
        if not in_test.any():
            rows.append((run, s, e, -1, 1, -1, 1.0))
            continue
        gap_share = float(1 - in_test.mean())
        mixed = int(idx[in_test].min() != idx[in_test].max() or gap_share > MAX_GAP_SHARE)
        label = int(lab_w[in_test].mean() >= 0.5)
        rows.append((run, s, e, label, mixed, int(np.bincount(idx[in_test]).argmax()), round(gap_share, 3)))
    return rows


def run_finalise(args):
    out = Path(args.out_dir)
    metas = [json.loads(p.read_text()) for p in sorted(out.glob("LO2_run_*/meta.json"))]
    if not metas:
        sys.exit(f"No prepared runs found in {out}")
    log(f"finalising {len(metas)} runs")
    # log templates with Drain, over all runs, in order of first appearance
    order, seen = [], set()
    log_runs = [m for m in metas if (out / m["run"] / "logs_masked.parquet").exists()]
    for meta in log_runs:
        d = pd.read_parquet(out / meta["run"] / "logs_masked.parquet", columns=["sec", "masked"])
        for msg in d.sort_values("sec", kind="stable")["masked"].unique():
            if msg not in seen:
                seen.add(msg)
                order.append(msg)
    log(f"Drain on {len(order):,} unique masked log messages")
    mapping, table = rc.drain_templates(order)
    del order, seen
    counts = {}
    s_idx = {s: i for i, s in enumerate(SERVICES)}
    for meta in log_runs:
        rdir = out / meta["run"]
        d = pd.read_parquet(rdir / "logs_masked.parquet")
        d["tpl_id"] = d["masked"].map(mapping).astype(np.int32)
        d["svc_id"] = d["svc"].map(s_idx).fillna(-1).astype(np.int16)
        t = d.groupby(["sec", "svc_id", "tpl_id", "lvl"], sort=True)["n"].sum().reset_index()
        t.to_parquet(rdir / "logs_tpl.parquet", index=False)
        for tid, n in d.groupby("tpl_id")["n"].sum().items():
            counts[tid] = counts.get(tid, 0) + int(n)
    table["total_count"] = table["tpl_id"].map(counts).fillna(0).astype(np.int64)
    table.to_parquet(out / "templates.parquet", index=False)
    log(f"{len(table):,} templates")
    win_counts = {}
    for W in WINDOWS:
        rows = []
        for meta in metas:
            lab = pd.read_parquet(out / meta["run"] / "labels.parquet")
            rows += build_windows(meta["run"], lab, W)
        w = pd.DataFrame(rows, columns=["case", "start", "end", "label", "mixed", "test_idx", "gap_share"])
        w.to_parquet(out / f"windows_{W}s.parquet", index=False)
        win_counts[W] = {"windows": int(len(w)), "label_1": int((w["label"] == 1).sum()), "mixed": int(w["mixed"].sum()),
                         "clean": int((w["mixed"] == 0).sum()), "clean_label_0": int(((w["mixed"] == 0) & (w["label"] == 0)).sum())}
    splits = [rc.make_splits({"all": [m["run"] for m in metas]}, SEED + r) for r in range(N_SPLITS)]
    (out / "splits.json").write_text(json.dumps(splits, indent=1))
    layout = {"system": "lo2v2", "services": SERVICES, "kinds": KINDS, "extra_kinds": EXTRA_KINDS,
              "kinds_filled": ["cpu", "mem", "diskio"], "metric_map": METRIC_MAP,
              "baseline_s": BASELINE_S, "windows": WINDOWS, "stride": STRIDE,
              "log_templates": int(len(table)), "window_counts": win_counts,
              "n_runs": len(metas), "prep_version": VERSION}
    (out / "layout.json").write_text(json.dumps(layout, indent=1))
    log(f"windows: {win_counts}")
    (out / f"step2_log_{time.strftime('%Y%m%d_%H%M%S')}.txt").write_text("\n".join(RUNLOG))


# ===================================================================== step 3: report
def run_report(args):
    out, rep = Path(args.out_dir), Path(args.report_dir)
    rep.mkdir(parents=True, exist_ok=True)
    metas = [json.loads(p.read_text()) for p in sorted(out.glob("LO2_run_*/meta.json"))]
    errors = sorted(p.parent.name for p in out.glob("LO2_run_*/error.txt"))
    if not metas:
        sys.exit(f"No prepared runs found in {out}. {len(errors)} runs failed: see error.txt in each run folder.")
    inv = pd.DataFrame(metas)
    inv.drop(columns=[c for c in ("log_level_counts", "metric_services", "metric_missing_by_kind",
                                  "metric_missing_by_service") if c in inv]).to_csv(
        rep / "lo2v2_run_inventory.csv", index=False)
    tests = pd.concat([pd.read_csv(out / m["run"] / "tests.csv").assign(run=m["run"]) for m in metas])
    tests.to_csv(rep / "lo2v2_tests.csv", index=False)
    lay = json.loads((out / "layout.json").read_text())
    lv = {}
    for d_ in inv.get("log_level_counts", pd.Series(dtype=object)).dropna():
        for k_, v_ in d_.items():
            lv[k_] = lv.get(k_, 0) + v_
    n_lv = max(sum(lv.values()), 1)
    rows = [
        ("Runs", "prepared", len(inv), ""), ("Runs", "failed", len(errors), ", ".join(errors[:5])),
        ("Tests", "tests per run (median)", inv["n_tests"].median(), "expected 54"),
        ("Tests", "runs without exactly one correct test", int((inv["n_tests"] - inv["n_error_tests"] != 1).sum()), ""),
        ("Tests", "test names treated as normal (label 0)", "; ".join(sorted(tests.loc[tests["label"] == 0, "test"].unique())[:10]), "should be the one correct test"),
        ("Tests", "distinct error test names", tests.loc[tests["label"] == 1, "test"].nunique(), "expected 53"),
        ("Tests", "length of correct tests, median s", tests.loc[tests["label"] == 0, "length_s"].median(), ""),
        ("Tests", "length of error tests, median s", tests.loc[tests["label"] == 1, "length_s"].median(), ""),
        ("Tests", "share of seconds in error tests (%)", round(100 * inv["share_seconds_label_1"].mean(), 2), ""),
        ("Metrics", "missing before filling (%)", round(100 * inv["metric_missing_before"].mean(), 3), "cpu, mem, diskio and extras"),
        ("Metrics", "missing after 5 s fill (%)", round(100 * inv["metric_missing_after_fill"].mean(), 3), ""),
        ("Metrics", "seconds with no metric row at all (median per run)", inv.get("metric_seconds_without_any_row", pd.Series([0])).median(), "the pauses between tests"),
        ("Tests", "seconds in gaps between tests (median per run)", inv.get("seconds_in_gaps", pd.Series([0])).median(), "label -1, not used"),
    ] + [("Metrics", f"missing in kind {k} (%)", round(100 * pd.DataFrame(list(inv["metric_missing_by_kind"]))[k].mean(), 2), "")
         for k in (METRIC_MAP if "metric_missing_by_kind" in inv else [])] + [
        ("Metrics", f"missing in service {s_} (%)", round(100 * pd.DataFrame(list(inv["metric_missing_by_service"]))[s_].mean(), 2), "")
         for s_ in (SERVICES if "metric_missing_by_service" in inv else [])] + [
        ("Logs", "raw lines (total)", int(inv["log_lines_raw"].sum()), ""),
        ("Logs", "lines without a time (exception lines, given the time of the line above)", int(inv["log_lines_without_time"].sum()), ""),
        ("Logs", "lines outside the run's metric time range (dropped)", int(inv.get("log_lines_outside_run", pd.Series([0])).sum()), ""),
        ("Logs", "lines kept (total)", int(inv["log_lines_kept"].sum()), ""),
        ("Logs", "largest single log file (MB)", inv.get("log_largest_file_mb", pd.Series([0])).max(),
         str(inv.loc[inv.get("log_largest_file_mb", pd.Series([0])).idxmax(), "log_largest_file"]) if "log_largest_file" in inv else ""),
        ("Logs", "Drain templates", lay["log_templates"], ""),
    ] + [("Logs", f"lines with level {k} (%)", round(100 * v / n_lv, 3), "") for k, v in sorted(lv.items(), key=lambda kv: -kv[1])]
    for W, c in lay["window_counts"].items():
        rows += [("Windows", f"{W}s windows", c["windows"], f"label 1 share {100 * c['label_1'] / max(c['windows'], 1):.1f}%"),
                 ("Windows", f"{W}s windows covering two tests or a gap (mixed)", c["mixed"], ""),
                 ("Windows", f"{W}s clean windows (not mixed)", c.get("clean", ""), f"of which {c.get('clean_label_0', '')} normal (label 0)")]
    report = pd.DataFrame(rows, columns=["signal", "item", "value", "note"])
    report.to_csv(rep / "lo2v2_prep_report.csv", index=False)
    # leakage checks: can time, position or length alone tell normal from error?
    w = pd.read_parquet(out / "windows_30s.parquet")
    w = w[w["mixed"] == 0]
    checks = []
    for r, sp in enumerate(json.loads((out / "splits.json").read_text())):
        test_w = w[w["case"].isin(sp["test"])]
        overlap = len(set(sp["train"]) & set(sp["test"])) + len(set(sp["train"]) & set(sp["val"])) + len(set(sp["val"]) & set(sp["test"]))
        checks += [{"split": r, "check": "runs shared between train, val, test", "value": overlap, "expected": 0},
                   {"split": r, "check": "time-only control AUC (window start, test runs)",
                    "value": round(rc.auc(test_w["label"], test_w["start"]), 3),
                    "expected": "close to 0.5: time should not give the label away"}]
    tl = tests[["label", "length_s", "test_idx"]].dropna()
    checks += [{"split": "-", "check": "test-length control AUC (test length predicts error test)",
                "value": round(rc.auc(tl["label"], tl["length_s"]), 3), "expected": "close to 0.5"},
               {"split": "-", "check": "test-position control AUC (position in run predicts error test)",
                "value": round(rc.auc(tl["label"], tl["test_idx"]), 3), "expected": "close to 0.5"},
               {"split": "-", "check": "correct tests inside the 300 s baseline (not used for windows)",
                "value": int((tests.loc[tests["label"] == 0, "start"] < BASELINE_S).sum()), "expected": "a few runs"}]
    pd.DataFrame(checks).to_csv(rep / "lo2v2_leakage_checks.csv", index=False)
    (rep / "lo2v2_prep_summary.json").write_text(json.dumps(
        {"prep_version": VERSION, "runs_prepared": int(len(inv)), "runs_failed": errors,
         "time": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
    log(f"Report written to {rep}")
    print(report.to_string(index=False))
    print(pd.DataFrame(checks).groupby("check")["value"].agg(lambda v: list(v)[:5]).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["runs", "finalise", "report"])
    ap.add_argument("--zip-dir", default="/content/lo2v2", help="folder holding the two downloaded LO2v2 zips")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--report-dir", default=None)
    ap.add_argument("--max-runs", type=int, default=0, help="prepare only the first N runs (for a quick test)")
    ap.add_argument("--force", action="store_true", help="redo runs that are already prepared")
    a = ap.parse_args()
    if a.step == "runs":
        run_runs(a)
    elif a.step == "finalise":
        run_finalise(a)
    else:
        if not a.report_dir:
            sys.exit("--report-dir is needed for the report step")
        run_report(a)


if __name__ == "__main__":
    main()
