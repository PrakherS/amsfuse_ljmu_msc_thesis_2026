#!/usr/bin/env python3
"""
AMSFuse - Stage 3: why does the model learn nothing on LO2v2? A diagnosis.

What we saw
    On LO2v2 (logs and metrics) the training loss stayed at about 0.088 from the first epoch,
    which is exactly the loss of always answering "98% anomaly" (the share of label 1). The test
    AUROC was 0.53, close to chance. So the model found no difference between the normal test
    ("correct") and the error tests in its inputs.

The question this script answers
    Is there no difference in the data at all, or does our way of summarising the logs hide it?
    Our log input is the MEAN DistilBERT vector of all lines in a sub-window. If an error test
    adds only a few special lines among many ordinary DEBUG lines, the mean hardly moves.

How
    For the windows of LO2v2 split 0 (30 s, clean windows only) it builds four simple inputs and
    fits one simple model to each, a logistic regression with balanced class weights (so the
    rare normal windows count as much as the many error windows):
      A  template shares   share of each of the 135 templates in the window's lines
      B  template present  1 if a template appears in the window at all, else 0
      C  our log input     the mean DistilBERT vector, volume and level shares (as the model sees it)
      D  our metric input  mean and maximum of every scaled metric of every service
    If A or B score well and C does not, the information is in the data but our log summary
    hides it, and the log encoder must change. If all four score near 0.5, the logs and metrics
    of LO2v2 do not tell its tests apart at this window size.

    It also lists the templates whose share differs most between normal and error windows.

Usage
    python diagnose_lo2.py --proc <Drive>/data/processed --out <Drive>/reports/stage3/lo2_diagnosis
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

import amsfuse_data as ad


def window_template_counts(folder, ds, rows):
    """[windows, templates] line counts of each window."""
    n_tpl = len(ds.emb)
    per_case = {}
    for c in rows["case"].unique():
        L = pd.read_parquet(Path(folder) / c / "logs_tpl.parquet", columns=["sec", "tpl_id", "n"])
        T = ds.cases[c]["T"]
        L = L[(L["sec"] >= 0) & (L["sec"] < T)]
        m = sparse.coo_matrix((L["n"].to_numpy(np.float32), (L["sec"].to_numpy(), L["tpl_id"].to_numpy())),
                              shape=(T, n_tpl)).tocsr()
        # running total over seconds, so a window's counts are one subtraction
        per_case[c] = np.vstack([np.zeros((1, n_tpl), np.float32), np.cumsum(m.toarray(), 0)])
    out = np.zeros((len(rows), n_tpl), np.float32)
    for i, r in enumerate(rows.itertuples()):
        cs = per_case[r.case]
        out[i] = cs[r.end] - cs[r.start]
    return out


def model_inputs(ds, rows):
    """Our log input (C) and metric input (D), averaged over each window."""
    C, D = [], []
    for i in range(0, len(rows), 512):
        b = ds.batch(rows.iloc[i:i + 512])
        C.append(b["logs"].mean(1))
        x = b["metrics"][..., :8] * b["metrics"][..., 8:]
        D.append(np.concatenate([x.mean(1), np.abs(x).max(1)], -1).reshape(len(x), -1))
    return np.concatenate(C), np.concatenate(D)


def fit_score(Xtr, ytr, Xte, yte):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0).fit(sc.transform(Xtr), ytr)
    s = clf.predict_proba(sc.transform(Xte))[:, 1]
    return {"auroc": round(roc_auc_score(yte, s), 4), "auprc": round(average_precision_score(yte, s), 4),
            "auprc_if_guessing": round(float(np.mean(yte)), 4)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--proc", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--W", type=int, default=30)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    folder = Path(a.proc) / "lo2v2"
    sp = ad.load_splits(folder, 0)
    ds = ad.Dataset(folder, a.W, cases=sp["train"] + sp["test"])
    tr = ds.windows[ds.windows["case"].isin(set(sp["train"]))].reset_index(drop=True)
    te = ds.windows[ds.windows["case"].isin(set(sp["test"]))].reset_index(drop=True)
    ytr, yte = tr["label"].to_numpy(), te["label"].to_numpy()
    ad.log(f"train windows {len(tr)} ({int((ytr == 0).sum())} normal), test windows {len(te)} ({int((yte == 0).sum())} normal)")

    cnt_tr, cnt_te = window_template_counts(folder, ds, tr), window_template_counts(folder, ds, te)
    share = lambda c: c / np.maximum(c.sum(1, keepdims=True), 1)
    C_tr, D_tr = model_inputs(ds, tr)
    C_te, D_te = model_inputs(ds, te)
    res = {"A template shares": fit_score(share(cnt_tr), ytr, share(cnt_te), yte),
           "B template present": fit_score((cnt_tr > 0).astype(np.float32), ytr, (cnt_te > 0).astype(np.float32), yte),
           "C our log input (mean vector)": fit_score(C_tr, ytr, C_te, yte),
           "D our metric input": fit_score(D_tr, ytr, D_te, yte)}
    table = pd.DataFrame(res).T
    table.to_csv(out / "lo2_diagnosis.csv")
    print(table.to_string())

    # templates whose share differs most between normal and error windows (training windows)
    tpl = pd.read_parquet(folder / "templates.parquet").set_index("tpl_id")["template"]
    s_tr = share(cnt_tr)
    diff = pd.DataFrame({"share_in_normal": s_tr[ytr == 0].mean(0), "share_in_error": s_tr[ytr == 1].mean(0),
                         "present_in_normal": (cnt_tr[ytr == 0] > 0).mean(0), "present_in_error": (cnt_tr[ytr == 1] > 0).mean(0)})
    diff["template"] = [tpl.get(i, "") for i in range(len(diff))]
    diff["gap"] = (diff["present_in_error"] - diff["present_in_normal"]).abs()
    diff = diff.sort_values("gap", ascending=False).round(4)
    diff.head(30).to_csv(out / "lo2_template_differences.csv")
    pd.set_option("display.max_colwidth", 80)
    print("\nTemplates that appear most differently in normal and error windows:")
    print(diff.head(15)[["present_in_normal", "present_in_error", "template"]].to_string())
    (out / "lo2_diagnosis.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
