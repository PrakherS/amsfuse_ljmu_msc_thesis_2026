#!/usr/bin/env python3
"""
AMSFuse - Stage 2a: deeper EDA on the prepared RCAEval data.

EDA (exploratory data analysis) means looking at the data with simple statistics and
charts before building models. Stage 1 looked at the raw data. This script looks at the
prepared data from prep_rcaeval.py (after the finalise step). It uses the 30 s windows
and leaves out transition windows, so every window is clearly normal or clearly faulty.

Univariate (one variable at a time)
  - for each metric kind: how the scaled values are spread in normal and in faulty
    windows. It reports the mean, the standard deviation, the skewness (how lopsided
    the spread is), the kurtosis (how heavy the tails are) and the share of outliers,
    meaning values beyond +5 or -5.
  - logs: how much of the log volume the most common templates take (the share of the
    top 10), and how many templates appear only once
  - traces: the p90 duration of each service, normal against faulty
Bivariate (two variables together)
  - correlation between the metric kinds of a service in normal windows
  - which metric kinds react to which fault type on the faulty service
  - new log templates and trace p90 against the label

Usage
    python eda_deep.py --out-dir <Drive>/processed/rcaeval --report-dir <Drive>/reports/stage2
Writes deep_*.csv and figures/deep_*.png in the report folder.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

SYS_NAME = {"ob": "Online Boutique", "ss": "Sock Shop", "tt": "Train Ticket"}
SYS_COLOUR = {"ob": "#35657F", "ss": "#B4832E", "tt": "#5E7D4F"}   # one colour per system in the figures
W = 30                                                              # window length used here (seconds)


def window_means(X, M, wins):
    """For each window, the mean of each service and kind. Only measured values
    (mask M = 1) are averaged. A service and kind with no measured value gives NaN."""
    out = np.full((len(wins), X.shape[1], X.shape[2]), np.nan, dtype=np.float32)
    for i, (s, e) in enumerate(wins):
        x, m = X[s:e].astype(np.float32), M[s:e].astype(bool)
        cnt = m.sum(0)
        out[i] = np.where(cnt > 0, (x * m).sum(0) / np.maximum(cnt, 1), np.nan)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--report-dir", required=True)
    a = ap.parse_args()
    out, rep = Path(a.out_dir), Path(a.report_dir)
    fig_dir = rep / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    uni, resp, corr_all, logs_rows, trace_rows = [], [], {}, [], []
    for sdir in sorted(p for p in out.iterdir() if (p / "_finalised.json").exists()):
        system = sdir.name
        lay = json.loads((sdir / "layout.json").read_text())
        kinds, services = lay["kinds"], lay["services"]
        win = pd.read_parquet(sdir / f"windows_{W}s.parquet")
        win = win[win["transition"] == 0]
        metas = {json.loads(p.read_text())["case"]: json.loads(p.read_text()) for p in sdir.glob("*/meta.json")}
        tpl = pd.read_parquet(sdir / "templates.parquet") if (sdir / "templates.parquet").exists() else None
        normal_vals = {k: [] for k in kinds}
        fault_vals = {k: [] for k in kinds}
        normal_blocks = []
        for case, g in win.groupby("case"):
            meta = metas[case]
            z = np.load(sdir / case / "metrics_tensor.npz")
            wm = window_means(z["X"], z["M"], list(zip(g["start"], g["end"])))
            lab = g["label"].to_numpy()
            for j, k in enumerate(kinds):
                v0, v1 = wm[lab == 0, :, j].ravel(), wm[lab == 1, :, j].ravel()
                normal_vals[k].append(v0[np.isfinite(v0)])
                fault_vals[k].append(v1[np.isfinite(v1)])
            normal_blocks.append(wm[lab == 0])
            # how the faulty service reacts: mean in faulty windows minus mean in normal windows, per kind
            fs = meta["fault_service"]
            if fs in services:
                i = services.index(fs)
                for j, k in enumerate(kinds):
                    a0, a1 = wm[lab == 0, i, j], wm[lab == 1, i, j]
                    if np.isfinite(a0).any() and np.isfinite(a1).any():
                        resp.append({"system": system, "fault": meta["fault"], "kind": k,
                                     "shift": float(np.nanmean(a1) - np.nanmean(a0))})
            # logs: share of lines after the fault whose template was never seen before it.
            # The same share for the 300 s just before the fault is the control: it shows
            # how many new templates appear anyway, with no fault
            lp = sdir / case / "logs_tpl.parquet"
            if lp.exists():
                L = pd.read_parquet(lp)
                inj = meta["inject_sec"]
                seen = set(L.loc[(L["sec"] < inj) & (L["sec"] >= 0), "tpl_id"])
                post = L[L["sec"] >= inj]
                ctrl = L[(L["sec"] >= inj - 300) & (L["sec"] < inj)]
                seen_before_ctrl = set(L.loc[L["sec"] < inj - 300, "tpl_id"])
                lvl_pre = L[L["sec"] < inj].groupby(L.get("lvl", pd.Series("NONE", index=L.index)))["n"].sum() if "lvl" in L else pd.Series(dtype=float)
                lvl_post = post.groupby("lvl")["n"].sum() if "lvl" in post else pd.Series(dtype=float)
                def share(sr, keys=("WARN", "ERROR", "STACK")):     # share of warning and error lines
                    return float(sr[[k for k in keys if k in sr.index]].sum() / max(sr.sum(), 1)) if len(sr) else float("nan")
                logs_rows.append({"system": system, "case": case, "fault": meta["fault"],
                                  "warn_error_stack_share_before": share(lvl_pre),
                                  "warn_error_stack_share_after": share(lvl_post),
                                  "new_template_share_after_fault": float(post.loc[~post["tpl_id"].isin(seen), "n"].sum() / max(post["n"].sum(), 1)),
                                  "new_template_share_control": float(ctrl.loc[~ctrl["tpl_id"].isin(seen_before_ctrl), "n"].sum() / max(ctrl["n"].sum(), 1)),
                                  "lines_per_s_before": float(L.loc[L["sec"] < inj, "n"].sum() / max(inj, 1)),
                                  "lines_per_s_after": float(post["n"].sum() / max(meta["n_seconds"] - inj, 1))})
            # traces: p90 duration of each service after the fault divided by before it
            tp = sdir / case / "traces_svc.parquet"
            if tp.exists():
                Tt = pd.read_parquet(tp)
                inj = meta["inject_sec"]
                for svc, gt in Tt.groupby("svc"):
                    b, f = gt.loc[gt["sec"] < inj, "p90"], gt.loc[gt["sec"] >= inj, "p90"]
                    if len(b) > 5 and len(f) > 5 and b.median() > 0:
                        trace_rows.append({"system": system, "case": case, "fault": meta["fault"],
                                           "service": svc, "is_fault_service": svc == meta["fault_service"],
                                           "p90_ratio": float(f.median() / b.median())})
        for k in kinds:
            v0 = np.concatenate(normal_vals[k]) if normal_vals[k] else np.array([])
            v1 = np.concatenate(fault_vals[k]) if fault_vals[k] else np.array([])
            for label, v in (("normal", v0), ("faulty", v1)):
                if len(v) > 2:
                    s = pd.Series(v)
                    uni.append({"system": system, "kind": k, "windows": label, "n": len(v),
                                "mean": s.mean(), "std": s.std(), "skew": s.skew(), "kurtosis": s.kurt(),
                                "outlier_share_abs_gt5": float((s.abs() > 5).mean())})
        nb = np.concatenate(normal_blocks) if normal_blocks else None
        if nb is not None and len(nb):
            flat = nb.reshape(-1, nb.shape[2])
            dfk = pd.DataFrame(flat, columns=kinds).dropna(axis=1, how="all")
            corr_all[system] = dfk.corr(method="spearman")   # Spearman: based on ranks, so outliers matter less
        if tpl is not None:
            c = tpl["total_count"].sort_values(ascending=False).to_numpy()
            logs_rows.append({"system": system, "case": "_all_", "templates": len(c),
                              "top10_share": float(c[:10].sum() / max(c.sum(), 1)),
                              "templates_seen_once": int((c == 1).sum())})
    U, R = pd.DataFrame(uni), pd.DataFrame(resp)
    Lg, Tr = pd.DataFrame(logs_rows), pd.DataFrame(trace_rows)
    U.round(4).to_csv(rep / "deep_univariate_metrics.csv", index=False)
    if len(R):
        R.groupby(["system", "fault", "kind"])["shift"].mean().unstack("kind").round(3).to_csv(rep / "deep_fault_kind_response.csv")
    for s, c in corr_all.items():
        c.round(3).to_csv(rep / f"deep_kind_correlation_{s}.csv")
    Lg.to_csv(rep / "deep_logs.csv", index=False)
    Tr.to_csv(rep / "deep_traces.csv", index=False)

    # figure 1: for each fault type and metric kind, how much the faulty service changes
    if len(R):
        systems = sorted(R["system"].unique())
        fig, axes = plt.subplots(1, len(systems), figsize=(5.2 * len(systems), 3.6), squeeze=False)
        for ax, s in zip(axes[0], systems):
            h = R[R["system"] == s].groupby(["fault", "kind"])["shift"].mean().unstack("kind")
            h = h.reindex(columns=[k for k in lay["kinds"] if k in h.columns])
            # colour range from the 95th percentile, so one extreme cell does not wash out the rest
            lim = np.nanpercentile(np.abs(h.values), 95) if np.isfinite(h.values).any() else 1
            im = ax.imshow(h.values, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
            ax.set_xticks(range(h.shape[1]), h.columns, rotation=45, ha="right", fontsize=8)
            ax.set_yticks(range(h.shape[0]), h.index, fontsize=8)
            for i in range(h.shape[0]):
                for j in range(h.shape[1]):
                    v = h.values[i, j]
                    if np.isfinite(v):
                        ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7)
            ax.set_title(SYS_NAME.get(s, s), fontsize=10)
            fig.colorbar(im, ax=ax, fraction=0.04)
        fig.suptitle("Change in the faulty service's scaled metrics, faulty minus normal windows", fontsize=10)
        fig.tight_layout()
        fig.savefig(fig_dir / "deep_fault_kind_response.png", dpi=200)
        plt.close(fig)
    # figure 2: correlation between metric kinds (normal windows)
    if corr_all:
        fig, axes = plt.subplots(1, len(corr_all), figsize=(4.6 * len(corr_all), 4), squeeze=False)
        for ax, (s, c) in zip(axes[0], sorted(corr_all.items())):
            im = ax.imshow(c.values, cmap="RdBu_r", vmin=-1, vmax=1)
            ax.set_xticks(range(len(c)), c.columns, rotation=45, ha="right", fontsize=7)
            ax.set_yticks(range(len(c)), c.index, fontsize=7)
            ax.set_title(SYS_NAME.get(s, s), fontsize=10)
        fig.colorbar(im, ax=axes[0].tolist(), fraction=0.02)
        fig.suptitle("Spearman correlation between metric kinds within a service (normal windows)", fontsize=10)
        fig.savefig(fig_dir / "deep_kind_correlation.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
    # figure 3: share of outlying values (beyond +5 or -5) per kind, normal against faulty windows
    if len(U):
        systems = sorted(U["system"].unique())
        fig, axes = plt.subplots(1, len(systems), figsize=(5 * len(systems), 3.2), squeeze=False)
        for ax, s in zip(axes[0], systems):
            u = U[U["system"] == s].pivot(index="kind", columns="windows", values="outlier_share_abs_gt5")
            u = u.reindex([k for k in lay["kinds"] if k in u.index])
            x = np.arange(len(u))
            ax.bar(x - 0.2, 100 * u.get("normal", 0), 0.4, label="normal", color="#9AA5B1")
            ax.bar(x + 0.2, 100 * u.get("faulty", 0), 0.4, label="faulty", color=SYS_COLOUR.get(s, "#555"))
            ax.set_xticks(x, u.index, rotation=45, ha="right", fontsize=8)
            ax.set_ylabel("% of window values with |x| > 5")
            ax.set_title(SYS_NAME.get(s, s), fontsize=10)
        axes[0][0].legend(fontsize=8)
        fig.suptitle("Outlying scaled metric values in normal and faulty windows", fontsize=10)
        fig.tight_layout()
        fig.savefig(fig_dir / "deep_metric_outliers.png", dpi=200)
        plt.close(fig)
    # figure 4: change in trace p90 duration, faulty service against the other services
    if len(Tr):
        systems = sorted(Tr["system"].unique())
        fig, axes = plt.subplots(1, len(systems), figsize=(5 * len(systems), 3.2), squeeze=False)
        for ax, s in zip(axes[0], systems):
            t = Tr[Tr["system"] == s]
            faults = sorted(t["fault"].unique())
            x = np.arange(len(faults))
            for off, flag, col, lab in ((-0.2, True, SYS_COLOUR.get(s, "#555"), "faulty service"), (0.2, False, "#9AA5B1", "other services")):
                ax.bar(x + off, [t[(t["fault"] == f) & (t["is_fault_service"] == flag)]["p90_ratio"].median() for f in faults], 0.4, color=col, label=lab)
            ax.axhline(1, color="grey", lw=0.8, ls="--")
            ax.set_yscale("log")            # ratios: a log scale shows x2 and x0.5 as the same distance from 1
            fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
            ax.yaxis.set_major_formatter(fmt)
            ax.yaxis.set_minor_formatter(fmt)
            ax.set_xticks(x, faults, fontsize=8)
            ax.set_ylabel("median p90 after / before")
            ax.set_title(SYS_NAME.get(s, s), fontsize=10)
        axes[0][0].legend(fontsize=8)
        fig.suptitle("Trace p90 latency change: faulty service against other services", fontsize=10)
        fig.tight_layout()
        fig.savefig(fig_dir / "deep_trace_p90_by_service.png", dpi=200)
        plt.close(fig)
    print(f"Deep EDA written to {rep}")


if __name__ == "__main__":
    main()
