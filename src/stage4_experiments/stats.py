#!/usr/bin/env python3
"""
AMSFuse - Stage 4: collect every run and turn the results into the tables for Chapter 4.

What it reads
    Every finished run under --runs (made by train.py and baselines.py), with its test
    measures and its saved test scores (one score per window), plus the evaluations
    ("eval_..." folders) and few-shot runs ("finetune_..." folders) inside each run.
    Only fusion runs made with train.py version --version (1.3) and the balanced loss are used.

The tables (one CSV each, and all together in stage4_results.md)
    rq1_main          per system and method: mean and standard deviation over the splits of
                      AUPRC, AUROC and F1, and a 95% bootstrap interval for AUPRC
    rq1_vs_amsfuse    every other method against AMSFuse (attention): mean difference in
                      AUPRC, a paired 95% bootstrap interval, the Wilcoxon signed-rank test
                      and its effect size, per system and over all systems
    rq1_friedman      Friedman test: do the four fusion methods differ at all?
    rq2_missing       AUPRC with one or two signals removed at test time, with and without
                      modality dropout in training, and the drop from the full model
    rq3a_transfer     Online Boutique <-> Train Ticket: zero-shot and few-shot (k cases)
    rq3b_transfer     logs and metrics: RCAEval -> LO2v2 (zero-shot, few-shot) and the LEMMA
                      case study with both labels
    placebo           the time-drift check over the splits
    latency           milliseconds per window and the number of parameters of each method

How the statistics work (plain words)
    Bootstrap interval. The test cases are drawn again at random, with replacement, 1,000
    times, and AUPRC is worked out each time. The middle 95% of those values is the
    interval. Cases (not windows) are drawn, because windows of one case are not independent.
    Paired bootstrap. The same drawn cases are used for both methods, so the interval is for
    the difference between them on the same windows.
    Wilcoxon signed-rank test. Compares two methods over the same splits (pairs). With 5
    splits the smallest possible p-value is 0.0625, so the test over all three systems
    together (15 pairs) is the main one. The effect size is the rank-biserial correlation:
    +1 means AMSFuse is better in every pair, -1 worse in every pair, 0 no difference.
    Friedman test. Ranks the four fusion methods in every (system, split) block and tests
    whether any method ranks better or worse than the others overall.
    Ties at AUPRC 1.0 (the ceiling on Online Boutique) give a difference of 0, which the tests
    treat as "no difference".

Usage (CPU is enough, a few minutes)
    python stats.py --runs <Drive>/runs --out <Drive>/reports/stage4
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st
from sklearn.metrics import average_precision_score, roc_auc_score

FUSIONS = ["attention", "concat", "gated", "decision"]
NAMES = {"attention": "AMSFuse (cross-modal attention)", "concat": "Concatenation", "gated": "Gated",
         "decision": "Decision-level", "baseline_iforest": "Isolation Forest (metrics)",
         "baseline_deeplog": "DeepLog (logs)", "baseline_traceanomaly": "TraceAnomaly (traces)"}
SYSTEMS = {"rcaeval_ob": "Online Boutique", "rcaeval_ss": "Sock Shop", "rcaeval_tt": "Train Ticket",
           "lo2v2": "LO2v2", "lemma": "LEMMA-RCA"}
MODEL_RX = re.compile(r"^(?P<fusion>attention|concat|gated|decision)_(?P<sig>[LMT-]+)_md(?P<md>[0-9.]+)(?P<extra>.*)$")


# ------------------------------------------------------------------ reading
def read_runs(runs, version):
    """One row per finished run, with where its files are."""
    rows = []
    for mf in sorted(Path(runs).glob("*/W*/*/split*_seed*/metrics.json")):
        d = mf.parent
        data, W, model = d.parts[-4], d.parts[-3], d.parts[-2]
        split, seed = re.match(r"split(\d+)_seed(\d+)", d.name).groups()
        m = json.loads(mf.read_text())
        cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}
        row = {"data": data, "W": W, "model_dir": model, "split": int(split), "seed": int(seed), "dir": d,
               "test_auprc": m["test"].get("auprc"), "test_auroc": m["test"].get("auroc"), "test_f1": m["test"].get("f1"),
               "latency_ms": m.get("latency_ms_per_window"), "parameters": m.get("n_parameters"),
               "version": cfg.get("version"), "test_scored": m.get("test_scored", True)}
        if model.startswith("baseline_"):
            row.update(method=model, signals="", md=0.0, extra="")
        else:
            g = MODEL_RX.match(model)
            if not g:
                continue
            row.update(method=g["fusion"], signals=g["sig"], md=float(g["md"]), extra=g["extra"])
            if row["version"] != version or "_bal" not in g["extra"]:
                continue                                     # older versions and the plain loss are records only
            if "_es-" in g["extra"] or "_wd" in g["extra"] or "_do" in g["extra"]:
                continue                                     # tuning runs are not results
        rows.append(row)
    return pd.DataFrame(rows)


def read_sub(runs_df, prefix):
    """Evaluations (prefix 'eval_') or few-shot runs (prefix 'finetune_') inside each run."""
    rows = []
    for r in runs_df.itertuples():
        for mf in sorted(Path(r.dir).glob(f"{prefix}*/metrics.json")):
            m = json.loads(mf.read_text())
            t = m.get("test", m)
            sc = mf.parent / ("scores.parquet" if prefix == "eval_" else "test_scores.parquet")
            rows.append({"data": r.data, "method": r.method, "signals": r.signals, "md": r.md, "extra": r.extra,
                         "split": r.split, "tag": mf.parent.name, "auprc": t.get("auprc"), "auroc": t.get("auroc"),
                         "f1": t.get("f1"), "scores": sc})
    return pd.DataFrame(rows)


# --------------------------------------------------------------- statistics
def case_bootstrap(frames, n=1000, seed=0):
    """95% interval of AUPRC, drawing cases again with replacement. frames: list of score
    tables (one per split); cases are drawn inside each split and the splits pooled."""
    rng = np.random.default_rng(seed)
    groups = [[g for _, g in f.groupby("case")] for f in frames]
    vals = []
    for _ in range(n):
        parts = [pd.concat([gs[i] for i in rng.integers(0, len(gs), len(gs))]) for gs in groups if gs]
        d = pd.concat(parts)
        if d["label"].nunique() == 2:
            vals.append(average_precision_score(d["label"], d["score"]))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (np.nan, np.nan)


def paired_bootstrap(pairs, n=1000, seed=0):
    """95% interval of the mean (over splits) AUPRC difference A - B on the same windows.
    pairs: list of (scores of A, scores of B) for the same split."""
    rng = np.random.default_rng(seed)
    prepared = []
    for a, b in pairs:
        m = a.merge(b, on=["case", "start", "end", "label"], suffixes=("_a", "_b"))
        prepared.append([g for _, g in m.groupby("case")])
    vals = []
    for _ in range(n):
        diffs = []
        for gs in prepared:
            d = pd.concat([gs[i] for i in rng.integers(0, len(gs), len(gs))])
            if d["label"].nunique() == 2:
                diffs.append(average_precision_score(d["label"], d["score_a"]) - average_precision_score(d["label"], d["score_b"]))
        if diffs:
            vals.append(np.mean(diffs))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (np.nan, np.nan)


def wilcoxon(a, b):
    """Wilcoxon signed-rank p-value and rank-biserial effect size for paired values a and b."""
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[~np.isnan(d)]
    nz = d[d != 0]
    if len(nz) == 0:
        return 1.0, 0.0, len(d)
    p = float(st.wilcoxon(d, zero_method="wilcox").pvalue) if len(nz) >= 1 else 1.0
    r = st.rankdata(np.abs(nz))
    effect = float((r[nz > 0].sum() - r[nz < 0].sum()) / r.sum())
    return p, effect, len(d)


def ms(x):
    """'mean ± sd (n)' for a list of numbers."""
    x = pd.Series(x).dropna()
    if not len(x):
        return "n/a"
    return f"{x.mean():.4f} ± {x.std(ddof=1):.4f} (n={len(x)})" if len(x) > 1 else f"{x.mean():.4f} (n=1)"


def scores_of(row):
    p = Path(row["dir"]) / "test_scores.parquet"
    return pd.read_parquet(p) if p.exists() else None


# ------------------------------------------------------------------- tables
def rq1(R):
    main, versus, fried_rows = [], [], []
    rc = R[R["data"].str.startswith("rcaeval") & (R["W"] == "W30") & (R["md"] == 0) & ~R["extra"].str.contains("placebo")
           & ((R["signals"] == "L-M-T") | R["method"].str.startswith("baseline_"))]
    for data in sorted(rc["data"].unique()):
        D = rc[rc["data"] == data]
        for method in FUSIONS + ["baseline_iforest", "baseline_deeplog", "baseline_traceanomaly"]:
            g = D[D["method"] == method]
            if not len(g):
                continue
            frames = [f for f in (scores_of(r) for _, r in g.iterrows()) if f is not None]
            lo, hi = case_bootstrap(frames)
            main.append({"system": SYSTEMS.get(data, data), "method": NAMES[method], "splits": len(g),
                         "AUPRC": ms(g["test_auprc"]), "AUPRC 95% CI": f"{lo:.4f} – {hi:.4f}",
                         "AUROC": ms(g["test_auroc"]), "F1": ms(g["test_f1"])})
        ref = D[D["method"] == "attention"].set_index("split")
        for method in FUSIONS[1:] + ["baseline_iforest", "baseline_deeplog", "baseline_traceanomaly"]:
            g = D[D["method"] == method].set_index("split")
            common = sorted(set(ref.index) & set(g.index))
            if not common:
                continue
            pairs = [(scores_of(ref.loc[s]), scores_of(g.loc[s])) for s in common]
            pairs = [p for p in pairs if p[0] is not None and p[1] is not None]
            lo, hi = paired_bootstrap(pairs)
            p, eff, n = wilcoxon(ref.loc[common, "test_auprc"], g.loc[common, "test_auprc"])
            versus.append({"system": SYSTEMS.get(data, data), "AMSFuse vs": NAMES[method], "splits": n,
                           "mean AUPRC difference": round(float((ref.loc[common, "test_auprc"] - g.loc[common, "test_auprc"]).mean()), 4),
                           "paired 95% CI": f"{lo:.4f} – {hi:.4f}", "Wilcoxon p": round(p, 4), "effect size (r)": round(eff, 3)})
    # all systems together (more pairs, so the test can show a difference)
    for method in FUSIONS[1:] + ["baseline_iforest", "baseline_deeplog"]:
        a = rc[rc["method"] == "attention"].set_index(["data", "split"])["test_auprc"]
        b = rc[rc["method"] == method].set_index(["data", "split"])["test_auprc"]
        common = a.index.intersection(b.index)
        if len(common):
            p, eff, n = wilcoxon(a.loc[common], b.loc[common])
            versus.append({"system": "All RCAEval systems", "AMSFuse vs": NAMES[method], "splits": n,
                           "mean AUPRC difference": round(float((a.loc[common] - b.loc[common]).mean()), 4),
                           "paired 95% CI": "", "Wilcoxon p": round(p, 4), "effect size (r)": round(eff, 3)})
    piv = rc[rc["method"].isin(FUSIONS)].pivot_table(index=["data", "split"], columns="method", values="test_auprc").dropna()
    if len(piv) >= 2 and piv.shape[1] == 4:
        if np.allclose(piv.values, piv.values[:, :1]):
            fried_rows.append({"blocks": len(piv), "Friedman chi-square": 0.0, "p": 1.0, "note": "all four methods equal in every block"})
        else:
            f = st.friedmanchisquare(*[piv[c] for c in FUSIONS])
            fried_rows.append({"blocks": len(piv), "Friedman chi-square": round(float(f.statistic), 3), "p": round(float(f.pvalue), 4), "note": ""})
        ranks = piv[FUSIONS].rank(axis=1, ascending=False).mean()
        for m in FUSIONS:
            fried_rows.append({"blocks": "", "Friedman chi-square": "", "p": "", "note": f"mean rank {NAMES[m]}: {ranks[m]:.2f} (1 = best)"})
    return pd.DataFrame(main), pd.DataFrame(versus), pd.DataFrame(fried_rows)


def rq2(R, E):
    out = []
    if E.empty:
        return pd.DataFrame()
    own = E[E.apply(lambda r: r["tag"].startswith(f"eval_{r['data']}_test"), axis=1) & E["data"].str.startswith("rcaeval")
            & E["method"].isin(FUSIONS) & (E["signals"] == "L-M-T") & ~E["extra"].str.contains("placebo")]
    for (data, method, md), g in own.groupby(["data", "method", "md"]):
        full = g[g["tag"] == f"eval_{data}_test"]["auprc"]
        for tag, h in g.groupby("tag"):
            removed = tag.split("_without_")[1].replace("-", " + ") if "_without_" in tag else "nothing (all signals)"
            out.append({"system": SYSTEMS.get(data, data), "method": NAMES[method], "modality dropout": "on (0.2)" if md else "off",
                        "removed at test time": removed, "AUPRC": ms(h["auprc"]),
                        "drop from full": round(float(full.mean() - h["auprc"].mean()), 4) if len(full) else np.nan})
    return pd.DataFrame(out).sort_values(["system", "method", "modality dropout", "removed at test time"]) if out else pd.DataFrame()


def rq3a(E, Fz, R):
    out = []
    pairs = [("rcaeval_ob", "rcaeval_tt"), ("rcaeval_tt", "rcaeval_ob")]
    for src, tgt in pairs:
        for method in FUSIONS:
            z = E[(E["data"] == src) & (E["method"] == method) & (E["signals"] == "L-M-T") & (E["md"] == 0)
                  & (E["tag"] == f"eval_{tgt}_test")] if not E.empty else pd.DataFrame()
            ref = R[(R["data"] == tgt) & (R["method"] == method) & (R["signals"] == "L-M-T") & (R["md"] == 0) & ~R["extra"].str.contains("placebo")]
            row = {"from -> to": f"{SYSTEMS[src]} -> {SYSTEMS[tgt]}", "method": NAMES[method],
                   "zero-shot AUPRC": ms(z["auprc"]) if len(z) else "n/a"}
            for k in (5, 10):
                f = Fz[(Fz["data"] == src) & (Fz["method"] == method) & (Fz["signals"] == "L-M-T") & (Fz["md"] == 0)
                       & (Fz["tag"] == f"finetune_{tgt}_k{k}")] if not Fz.empty else pd.DataFrame()
                row[f"few-shot k={k} AUPRC"] = ms(f["auprc"]) if len(f) else "n/a"
            row["trained on the target (reference)"] = ms(ref["test_auprc"]) if len(ref) else "n/a"
            out.append(row)
    return pd.DataFrame(out)


def rq3b(E, Fz, R):
    out = []
    src = R[(R["signals"] == "L-M") & R["data"].str.startswith("rcaeval")]
    for data in sorted(src["data"].unique()):
        for method in FUSIONS:
            sel = lambda T, tag: T[(T["data"] == data) & (T["method"] == method) & (T["signals"] == "L-M") & (T["tag"] == tag)] if not T.empty else pd.DataFrame()
            row = {"trained on (logs + metrics)": SYSTEMS[data], "method": NAMES[method],
                   "LO2v2 zero-shot AUPRC": ms(sel(E, "eval_lo2v2_test")["auprc"]) if len(sel(E, "eval_lo2v2_test")) else "n/a",
                   "LO2v2 zero-shot AUROC": ms(sel(E, "eval_lo2v2_test")["auroc"]) if len(sel(E, "eval_lo2v2_test")) else "n/a"}
            for k in (5, 10):
                f = sel(Fz, f"finetune_lo2v2_k{k}")
                row[f"LO2v2 few-shot k={k} AUROC"] = ms(f["auroc"]) if len(f) else "n/a"
            for tag, name in (("eval_lemma_all", "LEMMA AUROC (label: load start)"), ("eval_lemma_all_labelfrom124200", "LEMMA AUROC (label: first errors)")):
                f = sel(E, tag)
                row[name] = ms(f["auroc"]) if len(f) else "n/a"
            out.append(row)
    lo = R[(R["data"] == "lo2v2") & R["test_scored"].astype(bool)]
    for method in FUSIONS:
        g = lo[lo["method"] == method]
        if len(g):
            out.append({"trained on (logs + metrics)": "LO2v2 itself (reference)", "method": NAMES[method],
                        "LO2v2 zero-shot AUPRC": ms(g["test_auprc"]), "LO2v2 zero-shot AUROC": ms(g["test_auroc"])})
    return pd.DataFrame(out)


def placebo(R):
    P = R[R["extra"].str.contains("placebo")]
    return pd.DataFrame([{"system": SYSTEMS.get(d, d), "splits": len(g), "test AUROC": ms(g["test_auroc"]),
                          "test AUPRC": ms(g["test_auprc"]), "guessing": "AUROC 0.5, AUPRC 0.5"}
                         for d, g in P.groupby("data")])


def latency(R):
    F = R[R["method"].isin(FUSIONS) & (R["signals"] == "L-M-T") & (R["md"] == 0) & ~R["extra"].str.contains("placebo")]
    return pd.DataFrame([{"method": NAMES[m], "runs": len(g), "ms per window (mean)": round(g["latency_ms"].mean(), 2),
                          "parameters": int(g["parameters"].dropna().iloc[0]) if g["parameters"].notna().any() else None}
                         for m, g in F.groupby("method")])


def md_table(df):
    """A pandas table as a Markdown table (no extra package needed)."""
    if df is None or df.empty:
        return "_No runs found yet._\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r.values) + " |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", default="1.3", help="train.py version whose fusion runs count as results")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    R = read_runs(a.runs, a.version)
    if R.empty:
        raise SystemExit("No finished runs found.")
    E, Fz = read_sub(R, "eval_"), read_sub(R, "finetune_")
    t1, t1v, t1f = rq1(R)
    tables = {"rq1_main": t1, "rq1_vs_amsfuse": t1v, "rq1_friedman": t1f, "rq2_missing": rq2(R, E),
              "rq3a_transfer": rq3a(E, Fz, R), "rq3b_transfer": rq3b(E, Fz, R), "placebo": placebo(R), "latency": latency(R)}
    titles = {"rq1_main": "RQ1 – test results per system and method", "rq1_vs_amsfuse": "RQ1 – AMSFuse against each other method",
              "rq1_friedman": "RQ1 – do the four fusion methods differ? (Friedman test)",
              "rq2_missing": "RQ2 – signals removed at test time", "rq3a_transfer": "RQ3a – transfer between Online Boutique and Train Ticket",
              "rq3b_transfer": "RQ3b – logs and metrics: transfer to LO2v2 and the LEMMA case study",
              "placebo": "Control – placebo check for time drift", "latency": "Inference time and size"}
    md = [f"# AMSFuse – Stage 4 results\n\nMade by stats.py from {len(R)} runs ({len(E)} evaluations, {len(Fz)} few-shot runs). "
          f"All values are on test windows. AUPRC is the main measure. ± is the standard deviation over the splits.\n"]
    for k, df in tables.items():
        df.to_csv(out / f"{k}.csv", index=False)
        md.append(f"\n## {titles[k]}\n\n" + md_table(df))
    (out / "stage4_results.md").write_text("\n".join(md))
    R.drop(columns=["dir"]).to_csv(out / "all_runs.csv", index=False)
    print("\n".join(md))


if __name__ == "__main__":
    main()
