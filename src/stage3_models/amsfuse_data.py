"""
AMSFuse - Stage 3: read the prepared data (from Stage 2) and give the models one window at a time.

What this file does
    Stage 2 saved each dataset in the same layout (see 05_results/stage2_data_prep/
    AMSFuse_Stage2_Data_Dictionary.md). This file reads one dataset folder, for example
    rcaeval/ob, lo2v2 or lemma, and turns each window into the three inputs the models need:

      metrics  [W, S, 16]   for every second and service: the 8 scaled metric kinds and
                            their 8 mask values (1 = really measured)
      logs     [P, 776]     for every sub-window: the mean DistilBERT vector of its log lines
                            (768 numbers), the log volume (1), the share of each log level (7)
      traces   [P, S, 5]    for every sub-window and service: span count, p50 and p90 duration,
               + [S, S]     error share and "had spans", plus the call graph of the window

    W is the window length in seconds and S the number of services. Each window is cut into
    P sub-windows (6 sub-windows of 5 s for a 30 s window). Each sub-window later becomes one
    "token" per signal: the unit the fusion layer works with.

The rules from the data dictionary that this file applies
    1. The order of services and metric kinds comes from layout.json.
    2. The mask M is passed to the model with every metric value.
    3. Transition windows (RCAEval, LEMMA), mixed windows and label -1 windows (LO2v2) are
       left out.
    4. LO2_run_1739710801 is left out (it is incomplete: 17 tests, no normal test).
    5. No time and no window position is ever given to a model.
    6. The scaling of the new trace and log features uses only the normal start of each case
       (the first 300 s, or the first hour for LEMMA), like the metrics in Stage 2.
    7. The template vectors come from one frozen DistilBERT, so they mean the same thing in
       every dataset. Template numbers are never used across datasets.

How the case data is held in memory
    Everything that does not depend on the window is worked out once per case and kept as
    arrays with one row per second. A window is then a slice of those rows, which is fast.
"""
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

LEVELS = ["TRACE", "DEBUG", "INFO", "WARN", "ERROR", "STACK", "NONE"]
EXCLUDED_CASES = {"LO2_run_1739710801"}          # incomplete LO2v2 run (data dictionary, rule 4)
SUB_WINDOW_S = {10: 2, 30: 5, 60: 10}            # sub-window length for each window length
CLIP = 10.0                                      # scaled values beyond +-10 are cut to 10
LOG_DIM = 768 + 1 + len(LEVELS)                  # mean vector, volume, level shares
TRACE_DIM = 5                                    # count, p50, p90, error share, had spans
EMB_DIM = 768


def log(msg):
    """Print a message with the time, so progress is easy to follow in Colab."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def robust_scale_cols(a, base_rows):
    """Robust scaling of each column, the same rule as Stage 2:
    asinh((x - median) / scale), median and scale from the baseline rows only.
    scale = the largest of 1.4826 x MAD, the standard deviation, 5% of |median| and 0.001.
    Empty values (NaN) stay empty."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)   # columns empty in the baseline
        b = a[base_rows]
        med = np.nanmedian(b, axis=0)
        mad = np.nanmedian(np.abs(b - med), axis=0)
        sd = np.nanstd(b, axis=0)
    scale = np.nanmax(np.stack([1.4826 * mad, sd, 0.05 * np.abs(med), np.full_like(med, 1e-3)]), axis=0)
    med = np.where(np.isfinite(med), med, 0.0)       # a column with no baseline value: centre on 0
    scale = np.where(np.isfinite(scale), scale, 1.0)
    return np.arcsinh((a - med) / scale)


class Dataset:
    """One prepared dataset folder (for example rcaeval/ob) with all its cases in memory.

    folder   path to the dataset folder (holds layout.json and templates_emb.npy)
    W        window length in seconds: 10, 30 or 60
    cases    list of case names to load (None = every case that has windows)
    load     False = read only the windows (fast), for counting
    """

    def __init__(self, folder, W=30, cases=None, verbose=True, load=True):
        self.folder = Path(folder)
        self.W = W
        self.sub = SUB_WINDOW_S[W]
        self.P = W // self.sub
        self.layout = json.loads((self.folder / "layout.json").read_text())
        self.services = self.layout["services"]
        self.kinds = self.layout["kinds"]
        self.S, self.K = len(self.services), len(self.kinds)
        self.baseline_s = int(self.layout["baseline_s"])
        self.name = str(self.layout.get("system", self.folder.name))
        self.all_windows, self.windows, self.left_out = self._load_windows(cases)
        names = sorted(self.windows["case"].unique()) if load else []
        self.emb = self._load_template_vectors() if load else None
        self.cases = {}
        t0 = time.time()
        for i, c in enumerate(names, 1):
            self.cases[c] = self._load_case(c)
            if verbose and (i % 30 == 0 or i == len(names)):
                log(f"{self.folder.name}: {i}/{len(names)} cases loaded ({time.time() - t0:.0f} s)")
        self.has_traces = any(cd["has_traces"] for cd in self.cases.values())
        self.has_logs = any(cd["has_logs"] for cd in self.cases.values())

    # ------------------------------------------------------------------ files
    def _case_dir(self, case):
        return self.folder / case

    def _load_template_vectors(self):
        p = self.folder / "templates_emb.npy"
        if not p.exists():
            raise FileNotFoundError(f"{p} is missing. Run embed_templates.py (Stage 2) first.")
        return np.load(p).astype(np.float32)

    def _load_windows(self, cases):
        """Read the windows file and apply rules 3 and 4. Returns all windows (for the count
        check against layout.json), the windows kept, and a count of what was left out."""
        p = self.folder / f"windows_{self.W}s.parquet"
        if not p.exists():                                   # LEMMA keeps its windows in the case folder
            p = next(self.folder.glob(f"*/windows_{self.W}s.parquet"))
        w = pd.read_parquet(p)
        keep = pd.Series(True, index=w.index)
        left = {}
        if "transition" in w:
            left["transition"] = int((w["transition"] == 1).sum())
            keep &= w["transition"] == 0
        if "mixed" in w:
            left["mixed"] = int(((w["mixed"] == 1) & keep).sum())
            keep &= w["mixed"] == 0
        left["label -1"] = int(((w["label"] < 0) & keep).sum())
        keep &= w["label"] >= 0
        left["excluded case"] = int((w["case"].isin(EXCLUDED_CASES) & keep).sum())
        keep &= ~w["case"].isin(EXCLUDED_CASES)
        if cases is not None:
            keep &= w["case"].isin(set(cases))
        kept = w[keep].reset_index(drop=True)
        cols = ["case", "start", "end", "label"]
        return w, kept[cols].copy(), left

    def _load_case(self, case):
        """Work out the per-second arrays of one case (metrics, logs, traces)."""
        d = self._case_dir(case)
        z = np.load(d / "metrics_tensor.npz")
        X = np.clip(z["X"].astype(np.float32), -CLIP, CLIP)
        M = z["M"].astype(np.float32)
        T = X.shape[0]
        base = slice(0, min(self.baseline_s, T))
        out = {"T": T, "metrics": np.concatenate([X, M], axis=2).astype(np.float16)}   # [T, S, 16]

        # ---- logs: per second, the mean template vector of all lines (all services
        # together), the number of lines, and the lines per level
        lp = d / "logs_tpl.parquet"
        out["has_logs"] = lp.exists()
        vec = np.zeros((T, EMB_DIM), np.float32)
        lev = np.zeros((T, len(LEVELS)), np.float32)
        if lp.exists():
            L = pd.read_parquet(lp, columns=["sec", "tpl_id", "lvl", "n"])
            L = L[(L["sec"] >= 0) & (L["sec"] < T) & (L["tpl_id"] >= 0) & (L["tpl_id"] < len(self.emb))]
            cnt = sparse.coo_matrix((L["n"].to_numpy(np.float32), (L["sec"].to_numpy(), L["tpl_id"].to_numpy())),
                                    shape=(T, len(self.emb))).tocsr()
            vec = np.asarray(cnt @ self.emb, dtype=np.float32)       # [T, 768]: sum of vectors
            li = L["lvl"].map({v: i for i, v in enumerate(LEVELS)}).fillna(LEVELS.index("NONE")).astype(int)
            np.add.at(lev, (L["sec"].to_numpy(), li.to_numpy()), L["n"].to_numpy(np.float32))
        n_lines = lev.sum(axis=1)
        # keep the mean (not the sum) per second, so the numbers fit in float16 (half the memory)
        vec = vec / np.maximum(n_lines, 1.0)[:, None]
        # log volume, scaled against the normal start of the case (rule 6)
        vol = robust_scale_cols(np.log1p(n_lines)[:, None], base)[:, 0]
        out.update(log_vec=vec.astype(np.float16), log_lev=lev, log_n=n_lines,
                   log_vol=np.clip(vol, -CLIP, CLIP).astype(np.float32))

        # ---- traces: per second and service, 5 node features, and the calls between services
        tp, ep = d / "traces_svc.parquet", d / "traces_edge.parquet"
        out["has_traces"] = tp.exists()
        node = np.zeros((T, self.S, TRACE_DIM), np.float32)
        edges = sparse.csr_matrix((T, self.S * self.S), dtype=np.float32)
        if tp.exists():
            t = pd.read_parquet(tp)
            if "svc_id" not in t:
                t["svc_id"] = t["svc"].map({s: i for i, s in enumerate(self.services)})
            t = t[(t["svc_id"] >= 0) & (t["sec"] >= 0) & (t["sec"] < T)].dropna(subset=["svc_id"])
            sec, sid = t["sec"].to_numpy(int), t["svc_id"].to_numpy(int)
            raw = np.full((T, self.S, 3), np.nan, np.float32)
            raw[sec, sid, 0] = np.log1p(t["n"].to_numpy(np.float32))
            raw[sec, sid, 1] = np.log1p(t["p50"].to_numpy(np.float32).clip(min=0))
            raw[sec, sid, 2] = np.log1p(t["p90"].to_numpy(np.float32).clip(min=0))
            had = np.isfinite(raw[:, :, 0])
            # a second with no spans has a count of 0, not "unknown"
            raw[:, :, 0] = np.where(had, raw[:, :, 0], 0.0)
            scaled = robust_scale_cols(raw.reshape(T, -1), base).reshape(T, self.S, 3)
            node[:, :, :3] = np.clip(np.nan_to_num(scaled, nan=0.0), -CLIP, CLIP)
            err = np.zeros((T, self.S), np.float32)
            err[sec, sid] = (t["n_err"].to_numpy(np.float32) / t["n"].to_numpy(np.float32).clip(min=1))
            node[:, :, 3] = err
            node[:, :, 4] = had
            if ep.exists():
                e = pd.read_parquet(ep)
                for c, n in (("src_id", "src"), ("dst_id", "dst")):
                    if c not in e:
                        e[c] = e[n].map({s: i for i, s in enumerate(self.services)})
                e = e[(e["src_id"] >= 0) & (e["dst_id"] >= 0) & (e["sec"] >= 0) & (e["sec"] < T)].dropna(subset=["src_id", "dst_id"])
                col = e["src_id"].to_numpy(int) * self.S + e["dst_id"].to_numpy(int)
                edges = sparse.coo_matrix((e["n"].to_numpy(np.float32), (e["sec"].to_numpy(int), col)),
                                          shape=(T, self.S * self.S)).tocsr()
        out.update(trace_node=node.astype(np.float16), trace_edges=edges)
        return out

    # ------------------------------------------------------------- one window
    def window(self, case, start):
        """Build the inputs of one window. Returns a dict of numpy arrays."""
        cd = self.cases[case]
        W, P, sub, S = self.W, self.P, self.sub, self.S
        s, e = int(start), int(start) + W
        m = cd["metrics"][s:e].astype(np.float32)                      # [W, S, 16]
        # logs: per sub-window, the mean template vector, the volume and the level shares
        n_sec = cd["log_n"][s:e]
        # the mean vector of a sub-window: the per-second means weighted by the lines in each second
        vec = (cd["log_vec"][s:e].astype(np.float32) * n_sec[:, None]).reshape(P, sub, EMB_DIM).sum(1)
        lev = cd["log_lev"][s:e].reshape(P, sub, len(LEVELS)).sum(1)
        n = lev.sum(1, keepdims=True)
        logs = np.concatenate([vec / np.maximum(n, 1.0),
                               cd["log_vol"][s:e].reshape(P, sub).mean(1, keepdims=True),
                               lev / np.maximum(n, 1.0)], axis=1)       # [P, 776]
        # traces: per sub-window node features, and one call graph for the whole window
        node = cd["trace_node"][s:e].astype(np.float32).reshape(P, sub, S, TRACE_DIM).mean(1)   # [P, S, 5]
        adj = np.asarray(cd["trace_edges"][s:e].sum(0)).reshape(S, S)
        return {"metrics": m, "logs": logs.astype(np.float32), "trace_node": node,
                "trace_adj": (adj > 0).astype(np.float32),
                "present": np.array([cd["has_logs"], True, cd["has_traces"]], np.float32)}

    def batch(self, rows):
        """Stack several windows (rows of self.windows) into one batch of numpy arrays."""
        items = [self.window(r.case, r.start) for r in rows.itertuples()]
        out = {k: np.stack([it[k] for it in items]) for k in items[0]}
        out["label"] = rows["label"].to_numpy(np.float32)
        return out

    # ---------------------------------------------------------------- checks
    def check(self):
        """The data dictionary checks, as a table. Raises an error if a count does not match."""
        rows = []
        lay = self.layout.get("window_counts", {})
        expect = lay.get(str(self.W), lay.get(self.W))
        if expect is not None:
            ok = int(expect["windows"]) == len(self.all_windows)
            rows.append(("windows in the file = layout.json", len(self.all_windows), int(expect["windows"]), ok))
            if not ok:
                raise ValueError(f"{self.folder}: {len(self.all_windows)} windows, layout.json says {expect['windows']}")
        for k, v in self.left_out.items():
            rows.append((f"left out: {k}", v, "", True))
        rows.append(("windows kept", len(self.windows), "", True))
        rows.append(("label 1 share of kept windows (%)", round(100 * self.windows["label"].mean(), 1), "", True))
        bad_start = int((self.windows["start"] < self.baseline_s).sum())
        rows.append(("kept windows inside the scaling period", bad_start, 0, bad_start == 0))
        rows.append(("excluded cases still present", int(self.windows["case"].isin(EXCLUDED_CASES).sum()), 0,
                     not self.windows["case"].isin(EXCLUDED_CASES).any()))
        if self.cases:
            b = self.batch(self.windows.sample(min(256, len(self.windows)), random_state=0))
            for k in ("metrics", "logs", "trace_node", "trace_adj"):
                finite = bool(np.isfinite(b[k]).all())
                rows.append((f"{k} shape / all values finite", str(tuple(b[k].shape[1:])), "", finite))
            rows.append(("cases with logs / with traces", f"{sum(c['has_logs'] for c in self.cases.values())} / "
                         f"{sum(c['has_traces'] for c in self.cases.values())} of {len(self.cases)}", "", True))
        return pd.DataFrame(rows, columns=["check", "value", "expected", "ok"])


def load_splits(folder, split):
    """Case lists of one split (0 to 4) from splits.json, with excluded cases removed."""
    sp = json.loads((Path(folder) / "splits.json").read_text())[split]
    return {k: [c for c in sp[k] if c not in EXCLUDED_CASES] for k in ("train", "val", "test")}
