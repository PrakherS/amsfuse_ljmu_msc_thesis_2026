#!/usr/bin/env python3
"""
AMSFuse - Stage 3: the three single-signal sanity baselines (proposal Section 7.9).

Why these baselines exist
    They check that using all three signals helps at all. Each one uses one signal only,
    and each one is unsupervised: it learns what normal looks like from the normal training
    windows (label 0) and gives a high score to windows that do not look normal. This is how
    the three methods work in their original papers.

The three methods, and how they were adapted to the prepared data
    iforest       Isolation Forest (Liu, Ting and Zhou, 2008) on metrics. Each window becomes
                  one row of numbers: the mean, maximum and spread of every scaled metric of
                  every service. The forest isolates unusual rows with fewer random splits,
                  so a short path means a high anomaly score. Close to the original.
    deeplog       DeepLog (Du et al., 2017) on logs. An LSTM reads the last 10 log keys
                  (template numbers) and predicts the next one. A key the model did not
                  expect gets a high loss, and a window's score is the mean loss of its keys.
                  Adapted: Stage 2 keeps the log lines counted per second, not their exact
                  order, so the key sequence lists the templates of each second in a fixed
                  order (each template once per second).
    traceanomaly  TraceAnomaly (Liu et al., 2020) on traces. A variational autoencoder (VAE)
                  learns to rebuild the per-service trace features of normal windows, and the
                  score is how badly a window is rebuilt. Simplified: the original builds one
                  vector per call path from raw spans. Here the vector holds the count, p50,
                  p90 and error share of each service from Stage 2.

    These adaptations are stated in Chapter 3. The baselines are sanity checks, so the
    comparison that answers RQ1 is between the four fusion methods, not against these.

Usage
    python baselines.py --proc <Drive>/data/processed --runs <Drive>/runs --data rcaeval/ob --method iforest
    Results go to <runs>/<data>/W30/baseline_<method>/split<split>_seed<seed>/, in the same
    format as train.py, so Stage 4 can read both the same way.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import IsolationForest

import amsfuse_data as ad
from train import best_f1_threshold, measures, set_seed, fmt

METHODS = ("iforest", "deeplog", "traceanomaly")


# ---------------------------------------------------------------- Isolation Forest
def metric_rows(ds, rows):
    """One row of numbers per window: mean, maximum and standard deviation over the window
    of every service's 8 scaled metrics (values that were not measured count as 0)."""
    out = []
    for i in range(0, len(rows), 512):
        m = ds.batch(rows.iloc[i:i + 512])["metrics"]                     # [B, W, S, 16]
        x = m[..., :8] * m[..., 8:]
        out.append(np.concatenate([x.mean(1), np.abs(x).max(1), x.std(1)], -1).reshape(len(x), -1))
    return np.concatenate(out)


def run_iforest(ds, parts, seed, log):
    train_normal = parts["train"][parts["train"]["label"] == 0]
    model = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1).fit(metric_rows(ds, train_normal))
    log(f"Isolation Forest trained on {len(train_normal)} normal windows")
    return {k: -model.score_samples(metric_rows(ds, parts[k])) for k in ("val", "test")}


# ------------------------------------------------------------------------ DeepLog
class DeepLogLSTM(nn.Module):
    """Two LSTM layers over the last h keys, then a guess of the next key (as in the paper)."""

    def __init__(self, n_keys, d=64):
        super().__init__()
        self.emb = nn.Embedding(n_keys + 1, d)          # the extra key n_keys stands for "no key yet"
        self.lstm = nn.LSTM(d, d, num_layers=2, batch_first=True)
        self.out = nn.Linear(d, n_keys)

    def forward(self, hist):                            # hist [B, h]
        h, _ = self.lstm(self.emb(hist))
        return self.out(h[:, -1])


def key_sequence(folder, case):
    """The log keys of one case in order: for each second, the templates seen in that
    second, each once, in template order. Returns (keys, second of each key)."""
    p = Path(folder) / case / "logs_tpl.parquet"
    if not p.exists():
        return np.zeros(0, int), np.zeros(0, int)
    L = pd.read_parquet(p, columns=["sec", "tpl_id"]).drop_duplicates().sort_values(["sec", "tpl_id"])
    return L["tpl_id"].to_numpy(int), L["sec"].to_numpy(int)


def histories(keys, h, pad):
    """For every position, the h keys before it (padded at the start)."""
    k = np.concatenate([np.full(h, pad), keys])
    idx = np.arange(len(keys))[:, None] + np.arange(h)[None]
    return k[idx]


def run_deeplog(ds, parts, seed, log, device, h=10, epochs=5, max_train=300_000):
    n_keys = len(ds.emb)
    seqs = {c: key_sequence(ds.folder, c) for c in ds.cases}
    # training keys: keys that fall in normal seconds of the training cases
    X, Y = [], []
    for c, g in parts["train"].groupby("case"):
        keys, secs = seqs[c]
        if not len(keys):
            continue
        normal = np.zeros(ds.cases[c]["T"] + 1, bool)
        for r in g[g["label"] == 0].itertuples():
            normal[r.start:r.end] = True
        take = normal[np.clip(secs, 0, len(normal) - 1)]
        X.append(histories(keys, h, n_keys)[take])
        Y.append(keys[take])
    X, Y = np.concatenate(X), np.concatenate(Y)
    if len(X) > max_train:                               # keeps the training time small
        pick = np.random.default_rng(seed).choice(len(X), max_train, replace=False)
        X, Y = X[pick], Y[pick]
    log(f"DeepLog: {len(X):,} training keys, {n_keys} different keys")
    model = DeepLogLSTM(n_keys).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    Xt, Yt = torch.as_tensor(X), torch.as_tensor(Y)
    for ep in range(epochs):
        perm = torch.randperm(len(Xt), generator=torch.Generator().manual_seed(seed + ep))
        tot = 0.0
        model.train()
        for i in range(0, len(perm), 1024):
            j = perm[i:i + 1024]
            loss = F.cross_entropy(model(Xt[j].to(device)), Yt[j].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(j)
        log(f"  DeepLog epoch {ep}: loss {tot / len(perm):.4f}")
    # the loss of every key of every case, summed per second. A window's score is the mean
    # loss of the keys inside it (a window with no keys gets the median score)
    model.eval()
    per_sec = {}
    with torch.no_grad():
        for c in pd.concat([parts["val"], parts["test"]])["case"].unique():
            keys, secs = seqs[c]
            T = ds.cases[c]["T"]
            s_sum, s_n = np.zeros(T + 1), np.zeros(T + 1)
            if len(keys):
                H = torch.as_tensor(histories(keys, h, n_keys))
                nll = []
                for i in range(0, len(H), 4096):
                    lp = F.log_softmax(model(H[i:i + 4096].to(device)), -1)
                    nll.append(-lp.gather(1, torch.as_tensor(keys[i:i + 4096], device=device)[:, None]).squeeze(1).cpu().numpy())
                np.add.at(s_sum, np.clip(secs, 0, T), np.concatenate(nll))
                np.add.at(s_n, np.clip(secs, 0, T), 1)
            per_sec[c] = (np.concatenate([[0], np.cumsum(s_sum)]), np.concatenate([[0], np.cumsum(s_n)]))
    out = {}
    for k in ("val", "test"):
        sc = []
        for r in parts[k].itertuples():
            cs, cn = per_sec[r.case]
            n = cn[r.end] - cn[r.start]
            sc.append((cs[r.end] - cs[r.start]) / n if n > 0 else np.nan)
        sc = np.array(sc)
        out[k] = np.where(np.isnan(sc), np.nanmedian(sc) if np.isfinite(sc).any() else 0.0, sc)
    return out


# ------------------------------------------------------------------- TraceAnomaly
class VAE(nn.Module):
    """A small variational autoencoder: squeeze the input into 16 numbers and rebuild it."""

    def __init__(self, n_in, d=128, z=16):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n_in, d), nn.GELU(), nn.Linear(d, 2 * z))
        self.dec = nn.Sequential(nn.Linear(z, d), nn.GELU(), nn.Linear(d, n_in))

    def forward(self, x):
        mu, logvar = self.enc(x).chunk(2, -1)
        zz = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if self.training else mu
        return self.dec(zz), mu, logvar


def trace_rows(ds, rows):
    """One row per window: the 5 trace features of every service, averaged over the window."""
    out = []
    for i in range(0, len(rows), 512):
        n = ds.batch(rows.iloc[i:i + 512])["trace_node"]                  # [B, P, S, 5]
        out.append(n.mean(1).reshape(len(n), -1))
    return np.concatenate(out).astype(np.float32)


def vae_score(model, x, device):
    """Negative evidence lower bound per window: rebuild error plus the KL term."""
    model.eval()
    with torch.no_grad():
        xt = torch.as_tensor(x, device=device)
        rec, mu, logvar = model(xt)
        err = ((rec - xt) ** 2).sum(-1)
        kl = -0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(-1)
        return (err + kl).cpu().numpy()


def run_traceanomaly(ds, parts, seed, log, device, epochs=50):
    if not ds.has_traces:
        raise SystemExit(f"{ds.folder} has no traces, so the trace baseline cannot run here.")
    x = trace_rows(ds, parts["train"][parts["train"]["label"] == 0])
    model = VAE(x.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    xt = torch.as_tensor(x)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xt), generator=torch.Generator().manual_seed(seed + ep))
        for i in range(0, len(perm), 128):
            b = xt[perm[i:i + 128]].to(device)
            rec, mu, logvar = model(b)
            loss = (((rec - b) ** 2).sum(-1) - 0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(-1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    log(f"TraceAnomaly VAE trained on {len(x)} normal windows, final loss {loss.item():.3f}")
    return {k: vae_score(model, trace_rows(ds, parts[k]), device) for k in ("val", "test")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--proc", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--W", type=int, default=30, choices=[10, 30, 60])
    ap.add_argument("--split", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out = Path(a.runs) / a.data.replace("/", "_") / f"W{a.W}" / f"baseline_{a.method}" / f"split{a.split}_seed{a.seed}"
    if (out / "metrics.json").exists() and not a.force:
        ad.log(f"already finished: {out}")
        return
    out.mkdir(parents=True, exist_ok=True)
    set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folder = Path(a.proc) / a.data
    sp = ad.load_splits(folder, a.split)
    ds = ad.Dataset(folder, a.W, cases=sp["train"] + sp["val"] + sp["test"])
    parts = {k: ds.windows[ds.windows["case"].isin(set(v))].reset_index(drop=True) for k, v in sp.items()}
    t0 = time.time()
    if a.method == "iforest":
        s = run_iforest(ds, parts, a.seed, ad.log)
    elif a.method == "deeplog":
        s = run_deeplog(ds, parts, a.seed, ad.log, device)
    else:
        s = run_traceanomaly(ds, parts, a.seed, ad.log, device)
    y_val, y_test = parts["val"]["label"].to_numpy(), parts["test"]["label"].to_numpy()
    tau = best_f1_threshold(y_val, s["val"])
    res = {"run": str(out), "method": a.method, "seconds": round(time.time() - t0, 1),
           "val": measures(y_val, s["val"], tau), "test": measures(y_test, s["test"], tau)}
    parts["val"].assign(score=s["val"]).to_parquet(out / "val_scores.parquet", index=False)
    parts["test"].assign(score=s["test"]).to_parquet(out / "test_scores.parquet", index=False)
    (out / "config.json").write_text(json.dumps(vars(a), indent=1))
    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    t = res["test"]
    ad.log(f"TEST {a.method}: AUPRC {fmt(t['auprc'])} AUROC {fmt(t['auroc'])} F1 {t['f1']:.4f} | saved in {out}")


if __name__ == "__main__":
    main()
