#!/usr/bin/env python3
"""
AMSFuse - Stage 3: train one model, choose its threshold, and score the test windows.

What one run does (proposal Section 7.8)
    1. Loads one dataset folder and one of its 5 splits (train, val and test cases).
    2. Trains the model with binary cross-entropy and the Adam optimiser. After every
       epoch (one pass over the training windows) it scores the validation windows.
    3. Early stopping: it keeps the epoch with the best validation AUPRC, and stops when
       AUPRC has not improved for --patience epochs.
    4. Chooses the threshold tau on the validation windows (the one with the best F1).
    5. Scores the test windows once and saves the scores, the measures and the timing.

    Every run saves a checkpoint after each epoch to its run folder in Google Drive. If
    Colab disconnects, the same command carries on from the last finished epoch. A run that
    has finished (metrics.json exists) is skipped unless --force is given.

Usage
    python train.py fit --proc <Drive>/data/processed --runs <Drive>/runs \
        --data rcaeval/ob --fusion attention --split 0 --seed 42
    python train.py fit ... --fusion concat           # the late-fusion comparison (RQ1)
    python train.py fit ... --modality-dropout 0.2    # modality dropout on (RQ2)
    python train.py fit ... --signals logs,metrics    # logs and metrics only (RQ3b)
    python train.py evaluate --model-dir <run folder> --proc ... --data rcaeval/tt --cases all
                                                      # score another system (RQ3a, RQ3b)
    python train.py evaluate ... --remove traces      # a signal removed at test time (RQ2)
    python train.py evaluate ... --remove-sets "none;logs;traces"   # several removals, one load
    python train.py evaluate ... --data lemma --cases all --label-from 124200   # LEMMA second label
    python train.py finetune --model-dir <run folder> --proc ... --data rcaeval/tt --k-cases 5
                                                      # few-shot transfer (RQ3)
    python train.py fit ... --placebo-at 510          # placebo check for time drift (RCAEval only)

The balanced loss (added in version 1.2, the default)
    In LO2v2, 98% of the windows are label 1. With the plain loss every window counts the same,
    so always answering "anomaly" was already a low loss and the model learned nothing. With
    --class-weight balanced, each class gets half of the total weight: a window of the rare
    class counts more. The weights come from the training windows only. The same setting is
    used for every dataset, so all models are trained the same way.

Log input standardised (added in version 1.3)
    Before training, the mean and standard deviation of every log input number are measured on
    (up to 4,000) training windows and fixed inside the log encoder. Without this, the model
    could not see the small log differences between LO2v2's normal and error tests.

Runs made by an older version
    VERSION changes only when the default behaviour changes. New options that are off by
    default (such as --early-stop auroc) keep the version.
    A run is skipped only if it finished with the current VERSION. A run made by an older
    version is made again from the start, so all results come from the same code. The older
    results are kept in the archived reports (05_results).

The placebo check (added in version 1.1)
    Inside every RCAEval case, normal always comes before faulty. If an input drifted slowly
    during a recording, a model could learn "late in the recording = faulty" instead of the
    fault itself. The placebo run keeps only the normal windows (before 720 s), pretends that a
    fault starts at --placebo-at seconds, and trains the same model. A test AUPRC close to the
    share of label 1 (AUROC close to 0.5) means the model cannot tell early normal from late
    normal, so there is no drift to learn. A score close to 1.0 would mean drift gives the
    label away.

Measures (proposal Section 7.10)
    AUPRC (area under the precision-recall curve, the main measure) and AUROC do not need a
    threshold. Precision, recall and F1 use the threshold chosen on validation. Inference
    latency is the time to score one window, in milliseconds.
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

import amsfuse_data as ad
import amsfuse_models as am

VERSION = "1.3"
TENSOR_KEYS = ("metrics", "logs", "trace_node", "trace_adj", "present")


def set_seed(seed):
    """Fix every random number generator, so a run can be repeated exactly (as far as the
    GPU allows)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_device(b, device):
    """Move one batch to the GPU (or CPU). The DataLoader may already have made tensors."""
    return {k: torch.as_tensor(b[k]).to(device, non_blocking=True) for k in TENSOR_KEYS}


class Batches(torch.utils.data.Dataset):
    """Hands out ready-made batches, so the DataLoader can build the next batches in
    background worker processes while the GPU trains on the current one."""

    def __init__(self, ds, rows, batch_size, shuffle, seed):
        self.ds, self.rows, self.bs = ds, rows.reset_index(drop=True), batch_size
        order = np.random.default_rng(seed).permutation(len(self.rows)) if shuffle else np.arange(len(self.rows))
        self.idx = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        return self.ds.batch(self.rows.iloc[self.idx[i]])


def loader(ds, rows, batch_size, shuffle, seed, workers):
    return torch.utils.data.DataLoader(Batches(ds, rows, batch_size, shuffle, seed), batch_size=None,
                                       shuffle=False, num_workers=workers, persistent_workers=False)


@torch.no_grad()
def score(model, ds, rows, device, batch_size=256, workers=2, remove=()):
    """Anomaly scores (after the sigmoid, between 0 and 1) for the given windows.
    remove: signals to take away at test time (RQ2)."""
    model.eval()
    out = []
    for b in loader(ds, rows, batch_size, False, 0, workers):
        t = to_device(b, device)
        for s in remove:
            t["present"][:, am.SIGNALS.index(s)] = 0
        out.append(torch.sigmoid(model(t)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def measures(y, s, tau=None):
    """AUPRC and AUROC, and precision, recall and F1 at threshold tau (if given)."""
    res = {"n_windows": int(len(y)), "label_1_share": float(np.mean(y)) if len(y) else None}
    if len(np.unique(y)) < 2:
        res.update(auprc=None, auroc=None)
    else:
        res.update(auprc=float(average_precision_score(y, s)), auroc=float(roc_auc_score(y, s)))
    if tau is not None:
        pred = s >= tau
        tp, fp, fn = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        res.update(threshold=float(tau), precision=p, recall=r, f1=2 * p * r / (p + r) if p + r else 0.0,
                   tp=tp, fp=fp, fn=fn, tn=int((~pred & (y == 0)).sum()))
    return res


def fmt(x):
    """A measure with 4 decimals, or 'n/a' when it does not exist (only one label present)."""
    return "n/a" if x is None else f"{x:.4f}"


def best_f1_threshold(y, s):
    """The threshold with the best F1 on these windows (proposal Equation 7)."""
    if len(np.unique(y)) < 2:
        return 0.5
    p, r, t = precision_recall_curve(y, s)
    f1 = (2 * p * r / np.maximum(p + r, 1e-12))[:-1]
    if not len(t):
        return 0.5
    # several thresholds can share the best F1 (often when validation is easy). Taking the
    # middle one of them is less sensitive to small shifts in the test scores
    best = np.flatnonzero(f1 >= f1.max() - 1e-9)
    return float(np.median(t[best]))


def latency_ms(model, ds, rows, device, n=200):
    """Time to score one window on its own (batch of 1), in milliseconds, averaged over
    n windows after a short warm-up. The data loading time is not included."""
    model.eval()
    rows = rows.head(n)
    if not len(rows):
        return None
    batches = [to_device(ds.batch(rows.iloc[[i]]), device) for i in range(len(rows))]
    with torch.no_grad():
        for b in batches[:10]:
            model(b)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for b in batches:
            model(b)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t0) / len(batches)


def run_name(a):
    sig = "-".join(s[0].upper() for s in a.signals)          # L-M-T
    extra = "_bal" if getattr(a, "class_weight", "none") == "balanced" else ""
    extra += f"_placebo{a.placebo_at}" if getattr(a, "placebo_at", 0) else ""
    # settings that differ from the defaults are written into the folder name
    if getattr(a, "early_stop", "auprc") != "auprc":
        extra += f"_es-{a.early_stop}"
    if getattr(a, "weight_decay", 0.0):
        extra += f"_wd{a.weight_decay:g}"
    if getattr(a, "dropout", 0.1) != 0.1:
        extra += f"_do{a.dropout:g}"
    return (Path(a.data.replace("/", "_")) / f"W{a.W}" / f"{a.fusion}_{sig}_md{a.modality_dropout:g}{extra}"
            / f"split{a.split}_seed{a.seed}")


def fit(a):
    """Train one model (steps 1 to 5 above)."""
    out = Path(a.runs) / run_name(a)
    out.mkdir(parents=True, exist_ok=True)
    old = json.loads((out / "config.json").read_text()).get("version") if (out / "config.json").exists() else None
    fresh = a.force or (old is not None and old != VERSION)
    if (out / "metrics.json").exists() and not fresh:
        ad.log(f"already finished: {out}")
        return
    if old is not None and old != VERSION:
        ad.log(f"this run was made with version {old}, so it is made again with version {VERSION}")
    set_seed(a.seed)
    device = torch.device(a.device if a.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    folder = Path(a.proc) / a.data
    sp = ad.load_splits(folder, a.split)
    ds = ad.Dataset(folder, a.W, cases=sp["train"] + sp["val"] + sp["test"])
    rows = {k: ds.windows[ds.windows["case"].isin(set(v))].reset_index(drop=True) for k, v in sp.items()}
    if a.placebo_at:                                         # placebo check: normal windows only
        for k in rows:
            r = rows[k][rows[k]["label"] == 0]
            r = r[~((r["start"] < a.placebo_at) & (r["end"] > a.placebo_at))]       # no pretend transition windows
            rows[k] = r.assign(label=(r["end"] > a.placebo_at).astype(int)).reset_index(drop=True)
        ad.log(f"PLACEBO: normal windows only, pretend fault at {a.placebo_at} s")
    if a.max_train_windows:                                  # quick sanity run on a subset
        rows["train"] = rows["train"].sample(min(a.max_train_windows, len(rows["train"])), random_state=a.seed)
        rows["val"] = rows["val"].sample(min(a.max_train_windows // 2, len(rows["val"])), random_state=a.seed)
    ad.log(f"windows: train {len(rows['train'])}, val {len(rows['val'])}, test {len(rows['test'])} | device {device}")

    model = am.AMSFuseModel(a.fusion, a.signals, d=a.d, P=ds.P, dropout=a.dropout).to(device)
    if "logs" in model.enc:                                  # standardise the log input (version 1.3)
        sample = rows["train"].sample(min(4000, len(rows["train"])), random_state=a.seed)
        x = np.concatenate([ds.batch(sample.iloc[i:i + 512])["logs"].reshape(-1, ad.LOG_DIM)
                            for i in range(0, len(sample), 512)])
        model.enc["logs"].set_input_stats(x.mean(0), x.std(0))
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    cfg = {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(a).items() if k not in ("func",)}
    cfg.update(version=VERSION, n_parameters=am.count_parameters(model), services=ds.services, P=ds.P,
               has_traces=ds.has_traces, has_logs=ds.has_logs, torch=torch.__version__)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    ad.log(f"model: {a.fusion}, signals {','.join(a.signals)}, {cfg['n_parameters']:,} parameters")

    # ---- carry on from the last checkpoint if there is one
    start, best, best_epoch, history = 0, -np.inf, -1, []
    ck = out / "checkpoint_last.pt"
    if ck.exists() and not fresh:
        state = torch.load(ck, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        start, best, best_epoch, history = state["epoch"] + 1, state["best"], state["best_epoch"], state["history"]
        ad.log(f"carrying on from epoch {start} (best so far {best:.4f} at epoch {best_epoch})")

    gen = torch.Generator(device="cpu").manual_seed(a.seed)
    # weight of each class in the loss: balanced = each class gives half the total weight
    p1 = float(rows["train"]["label"].mean())
    w1, w0 = (0.5 / p1, 0.5 / (1 - p1)) if a.class_weight == "balanced" and 0 < p1 < 1 else (1.0, 1.0)
    ad.log(f"loss weights: label 1 = {w1:.3f}, label 0 = {w0:.3f} (share of label 1 in training: {p1:.3f})")
    y_val = rows["val"]["label"].to_numpy()
    for epoch in range(start, a.epochs):
        if epoch - best_epoch > a.patience and best_epoch >= 0:
            break
        model.train()
        t0, losses = time.time(), []
        for b in loader(ds, rows["train"], a.batch_size, True, a.seed * 1000 + epoch, a.workers):
            t = to_device(b, device)
            t["present"] = am.modality_dropout(t["present"].cpu(), a.modality_dropout, gen).to(device)
            y = torch.as_tensor(b["label"]).to(device)
            w = torch.where(y > 0.5, torch.full_like(y, w1), torch.full_like(y, w0))
            loss = F.binary_cross_entropy_with_logits(model(t), y, weight=w)   # proposal Equation 6, weighted
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)        # stops rare very large steps
            opt.step()
            losses.append(loss.item())
        s_val = score(model, ds, rows["val"], device, workers=a.workers)
        m = measures(y_val, s_val)
        p = np.clip(s_val, 1e-7, 1 - 1e-7)
        val_loss = float(-np.mean(y_val * np.log(p) + (1 - y_val) * np.log(1 - p)))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": val_loss,
                        "val_auprc": m["auprc"], "val_auroc": m["auroc"], "seconds": round(time.time() - t0, 1)})
        # early stopping uses the validation AUPRC. If the validation windows hold only one
        # label (possible in a tiny test run), AUPRC does not exist and the loss is used instead
        crit = m[a.early_stop] if m[a.early_stop] is not None else -val_loss
        improved = crit > best
        if improved:
            best, best_epoch = crit, epoch
            torch.save(model.state_dict(), out / "model_best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch, "best": best,
                    "best_epoch": best_epoch, "history": history}, ck)
        ad.log(f"epoch {epoch:2d}: loss {history[-1]['train_loss']:.4f} | val loss {val_loss:.4f} AUPRC {fmt(m['auprc'])} "
               f"AUROC {fmt(m['auroc'])}{'  (best)' if improved else ''} | {history[-1]['seconds']} s")

    # ---- threshold on validation, then the test windows, scored once
    model.load_state_dict(torch.load(out / "model_best.pt", map_location=device))
    s_val = score(model, ds, rows["val"], device, workers=a.workers)
    tau = best_f1_threshold(y_val, s_val)
    if a.no_test:                                            # tuning on validation only: test stays unseen
        rows["test"] = rows["test"].head(0)
    s_test = score(model, ds, rows["test"], device, workers=a.workers)
    y_test = rows["test"]["label"].to_numpy()
    res = {"run": str(run_name(a)), "best_epoch": best_epoch, "epochs_run": len(history), "test_scored": not a.no_test,
           "val": measures(y_val, s_val, tau), "test": measures(y_test, s_test, tau),
           "latency_ms_per_window": latency_ms(model, ds, rows["test"] if len(rows["test"]) else rows["val"], device),
           "n_parameters": cfg["n_parameters"], "device": str(device)}
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    rows["val"].assign(score=s_val).to_parquet(out / "val_scores.parquet", index=False)
    rows["test"].assign(score=s_test).to_parquet(out / "test_scores.parquet", index=False)
    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    t = res["test"]
    v = res["val"]
    ad.log(f"VALIDATION (best epoch {best_epoch}): AUPRC {fmt(v['auprc'])} AUROC {fmt(v['auroc'])}")
    if a.no_test:
        ad.log("test windows not scored (--no-test)")
    else:
        ad.log(f"TEST: AUPRC {fmt(t['auprc'])} AUROC {fmt(t['auroc'])} F1 {t['f1']:.4f} "
               f"(P {t['precision']:.3f}, R {t['recall']:.3f}) | {res['latency_ms_per_window']:.2f} ms per window")
    ad.log(f"saved in {out}")


def relabel(rows, label_from):
    """A second label (LEMMA case study): label 1 if the window ends after second label_from,
    else 0. Windows that hold that second are left out, like transition windows."""
    r = rows[~((rows["start"] < label_from) & (rows["end"] > label_from))]
    return r.assign(label=(r["end"] > label_from).astype(int)).reset_index(drop=True)


def load_model(md, P, device):
    cfg = json.loads((Path(md) / "config.json").read_text())
    model = am.AMSFuseModel(cfg["fusion"], cfg["signals"], d=cfg["d"], P=P, dropout=cfg["dropout"]).to(device)
    model.load_state_dict(torch.load(Path(md) / "model_best.pt", map_location=device))
    return model, cfg


def evaluate(a):
    """Score windows of any dataset with a trained model (transfer, or signals removed).
    --remove-sets runs several removals in one go, for example "none;logs;traces;logs,traces"."""
    md = Path(a.model_dir)
    cfg = json.loads((md / "config.json").read_text())
    device = torch.device(a.device if a.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    sets = [tuple(x for x in r.split(",") if x and x != "none") for r in a.remove_sets.split(";")] if a.remove_sets else [tuple(a.remove)]
    def tag_of(rem):
        return (f"eval_{a.data.replace('/', '_')}_{a.cases}" + (f"_without_{'-'.join(rem)}" if rem else "")
                + (f"_labelfrom{a.label_from}" if a.label_from else ""))
    todo = [r for r in sets if a.force or not (md / tag_of(r) / "metrics.json").exists()]
    if not todo:
        ad.log(f"already evaluated: {md.name} on {a.data}")
        return
    folder = Path(a.proc) / a.data
    cases = None if a.cases == "all" else ad.load_splits(folder, cfg["split"])[a.cases]
    ds = ad.Dataset(folder, cfg["W"], cases=cases, verbose=False)
    model, _ = load_model(md, ds.P, device)
    tau = json.loads((md / "metrics.json").read_text())["val"]["threshold"]
    rows = relabel(ds.windows, a.label_from) if a.label_from else ds.windows
    for rem in todo:
        for x in rem:
            if x not in am.SIGNALS:
                raise SystemExit(f"unknown signal {x}")
        s = score(model, ds, rows, device, workers=a.workers, remove=rem)
        res = measures(rows["label"].to_numpy(), s, tau)
        res.update(model_version=cfg.get("version"), removed=list(rem), label_from=a.label_from or None)
        tag = tag_of(rem)
        (md / tag).mkdir(exist_ok=True)
        rows.assign(score=s).to_parquet(md / tag / "scores.parquet", index=False)
        (md / tag / "metrics.json").write_text(json.dumps(res, indent=1))
        ad.log(f"{md.parent.name}/{md.name} {tag}: AUPRC {fmt(res['auprc'])} AUROC {fmt(res['auroc'])} F1 {res['f1']:.4f}")


def pick_few_cases(cases, k, seed):
    """k training cases of the target system. For RCAEval the fault types are taken in turn
    (cpu, delay, disk, ...), so 5 cases cover 5 fault types and 10 cases cover all 6."""
    rng = np.random.default_rng(seed)
    by_fault = {}
    for c in cases:
        by_fault.setdefault(next((p for p in c.split("_") if p in ("cpu", "mem", "disk", "delay", "loss", "socket")), "all"), []).append(c)
    for v in by_fault.values():
        rng.shuffle(v)
    picked, keys = [], sorted(by_fault)
    while len(picked) < min(k, len(cases)):
        for f in keys:
            if by_fault[f] and len(picked) < k:
                picked.append(by_fault[f].pop())
    return sorted(picked)


def finetune(a):
    """Few-shot transfer (RQ3): start from a trained model, train it further on k cases of the
    target system, choose the threshold on the target validation cases, score the target test
    cases. The log input statistics are measured again on the k target cases (this uses no
    labels). The k cases come from the target training split with the same split number."""
    src = Path(a.model_dir)
    out = src / f"finetune_{a.data.replace('/', '_')}_k{a.k_cases}"
    if (out / "metrics.json").exists() and not a.force:
        ad.log(f"already finished: {out}")
        return
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device if a.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg = json.loads((src / "config.json").read_text())
    set_seed(cfg["seed"])
    folder = Path(a.proc) / a.data
    sp = ad.load_splits(folder, cfg["split"])
    few = pick_few_cases(sp["train"], a.k_cases, cfg["seed"])
    ds = ad.Dataset(folder, cfg["W"], cases=few + sp["val"] + sp["test"], verbose=False)
    rows = {"train": ds.windows[ds.windows["case"].isin(few)].reset_index(drop=True),
            "val": ds.windows[ds.windows["case"].isin(set(sp["val"]))].reset_index(drop=True),
            "test": ds.windows[ds.windows["case"].isin(set(sp["test"]))].reset_index(drop=True)}
    model, _ = load_model(src, ds.P, device)
    if "logs" in model.enc:
        x = ds.batch(rows["train"])["logs"].reshape(-1, ad.LOG_DIM)
        model.enc["logs"].set_input_stats(x.mean(0), x.std(0))
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    p1 = float(rows["train"]["label"].mean())
    w1, w0 = (0.5 / p1, 0.5 / (1 - p1)) if 0 < p1 < 1 else (1.0, 1.0)
    ad.log(f"few-shot: {len(few)} target cases ({len(rows['train'])} windows), lr {a.lr}, at most {a.epochs} epochs")
    y_val = rows["val"]["label"].to_numpy()
    best, best_epoch, history = -np.inf, -1, []
    for epoch in range(a.epochs):
        if best_epoch >= 0 and epoch - best_epoch > a.patience:
            break
        model.train()
        for b in loader(ds, rows["train"], 64, True, cfg["seed"] * 1000 + epoch, a.workers):
            t = to_device(b, device)
            y = torch.as_tensor(b["label"]).to(device)
            w = torch.where(y > 0.5, torch.full_like(y, w1), torch.full_like(y, w0))
            loss = F.binary_cross_entropy_with_logits(model(t), y, weight=w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        s_val = score(model, ds, rows["val"], device, workers=a.workers)
        m = measures(y_val, s_val)
        pv = np.clip(s_val, 1e-7, 1 - 1e-7)
        # AUPRC as in fit(); the validation loss if validation holds only one label
        crit = m["auprc"] if m["auprc"] is not None else float(np.mean(y_val * np.log(pv) + (1 - y_val) * np.log(1 - pv)))
        history.append({"epoch": epoch, "val_auprc": m["auprc"], "val_auroc": m["auroc"]})
        if crit > best:
            best, best_epoch = crit, epoch
            torch.save(model.state_dict(), out / "model_best.pt")
    model.load_state_dict(torch.load(out / "model_best.pt", map_location=device))
    s_val = score(model, ds, rows["val"], device, workers=a.workers)
    tau = best_f1_threshold(y_val, s_val)
    s_test = score(model, ds, rows["test"], device, workers=a.workers)
    res = {"source": str(src), "target": a.data, "k_cases": len(few), "cases": few, "best_epoch": best_epoch,
           "val": measures(y_val, s_val, tau), "test": measures(rows["test"]["label"].to_numpy(), s_test, tau)}
    rows["test"].assign(score=s_test).to_parquet(out / "test_scores.parquet", index=False)
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    t = res["test"]
    ad.log(f"{src.parent.name}/{src.name} -> {a.data} k={len(few)}: TEST AUPRC {fmt(t['auprc'])} AUROC {fmt(t['auroc'])} F1 {t['f1']:.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--proc", required=True, help="folder with the prepared data (data/processed)")
    f.add_argument("--runs", required=True, help="folder for the run results")
    f.add_argument("--data", required=True, help="dataset folder inside --proc, for example rcaeval/ob")
    f.add_argument("--fusion", default="attention", choices=am.FUSIONS)
    f.add_argument("--signals", default="logs,metrics,traces", type=lambda s: tuple(s.split(",")))
    f.add_argument("--W", type=int, default=30, choices=[10, 30, 60], help="window length in seconds")
    f.add_argument("--split", type=int, default=0)
    f.add_argument("--seed", type=int, default=42)
    f.add_argument("--modality-dropout", type=float, default=0.0, help="0 = off. 0.2 is used for RQ2")
    f.add_argument("--epochs", type=int, default=30, help="most epochs (the same for every model)")
    f.add_argument("--patience", type=int, default=5, help="stop after this many epochs without a better val AUPRC")
    f.add_argument("--batch-size", type=int, default=64)
    f.add_argument("--lr", type=float, default=1e-3)
    f.add_argument("--d", type=int, default=64, help="token size")
    f.add_argument("--dropout", type=float, default=0.1)
    f.add_argument("--max-train-windows", type=int, default=0, help="quick sanity run on a subset (0 = all)")
    f.add_argument("--placebo-at", type=int, default=0, help="placebo check: pretend fault second (0 = off)")
    f.add_argument("--early-stop", default="auprc", choices=["auprc", "auroc"],
                   help="validation measure for early stopping (auprc, as in the proposal, is the default)")
    f.add_argument("--weight-decay", type=float, default=0.0, help="Adam weight decay (regularisation), 0 = off")
    f.add_argument("--no-test", action="store_true", help="tuning run: score validation only, leave test unseen")
    f.add_argument("--class-weight", default="balanced", choices=["balanced", "none"],
                   help="balanced = each class gives half the loss weight (default). none = plain loss (version 1.0)")
    f.add_argument("--workers", type=int, default=2, help="background processes that build batches")
    f.add_argument("--device", default="")
    f.add_argument("--force", action="store_true", help="start again even if the run exists")
    e = sub.add_parser("evaluate")
    e.add_argument("--model-dir", required=True)
    e.add_argument("--proc", required=True)
    e.add_argument("--data", required=True)
    e.add_argument("--cases", default="test", choices=["train", "val", "test", "all"])
    e.add_argument("--remove", default=(), type=lambda s: tuple(x for x in s.split(",") if x))
    e.add_argument("--remove-sets", default="", help='several removals in one go, e.g. "none;logs;traces;logs,traces"')
    e.add_argument("--label-from", type=int, default=0, help="second label: label 1 after this second (LEMMA case study)")
    e.add_argument("--workers", type=int, default=2)
    e.add_argument("--device", default="")
    e.add_argument("--force", action="store_true")
    t = sub.add_parser("finetune")
    t.add_argument("--model-dir", required=True)
    t.add_argument("--proc", required=True)
    t.add_argument("--data", required=True)
    t.add_argument("--k-cases", type=int, default=5)
    t.add_argument("--epochs", type=int, default=10)
    t.add_argument("--patience", type=int, default=3)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--workers", type=int, default=2)
    t.add_argument("--device", default="")
    t.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for s in getattr(a, "signals", ()) + tuple(getattr(a, "remove", ())):
        if s not in am.SIGNALS:
            ap.error(f"unknown signal {s}: use logs, metrics or traces")
    {"fit": fit, "evaluate": evaluate, "finetune": finetune}[a.step](a)


if __name__ == "__main__":
    main()
