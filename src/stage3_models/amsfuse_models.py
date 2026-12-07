"""
AMSFuse - Stage 3: the encoders, the four fusion methods and the detection head.

The model in one picture
    logs    [P, 776]      -> log encoder    -> P tokens of size d
    metrics [W, S, 16]    -> TCN            -> P tokens of size d
    traces  [P, S, 5]+A   -> GAT            -> P tokens of size d
    (each signal then passes one small transformer layer over its own P tokens, the same in
    every model, so all four fusion methods see equally well prepared tokens)
    tokens of the three signals -> FUSION -> anomaly score (one number per window)

    A token is a short vector that describes one sub-window of one signal. With a 30 s
    window there are P = 6 sub-windows of 5 s, so 6 tokens per signal and 18 in total.

The four fusion methods (one fusion family each, the same encoders and the same training budget)
    attention  AMSFuse. A transformer layer over all 18 tokens, so every token of one signal
               can look at the tokens of the other signals (cross-modal attention,
               Vaswani et al. 2017). This is intermediate (feature-level) fusion.
    concat     Late fusion: the tokens of each signal are averaged into one vector, the
               three vectors are placed side by side and passed to the head. The signals
               never see each other before the head. This is the main RQ1 comparison.
    gated      Each signal's vector is multiplied by a gate (numbers between 0 and 1) that
               is worked out from all three vectors, then the three are added up. Each
               signal has its own gate weights.
    decision   Each signal gets its own small head and its own score. The final score is a
               weighted mean of the scores of the signals that are present (the weights are
               learned).

Why the metric and trace encoders share their weights across services
    The same small network reads every service and the results are pooled (mean and
    maximum over services). So the model does not depend on how many services a system
    has, and a model trained on Online Boutique (12 services) can be run on Train Ticket
    (68 services). This is needed for RQ3a.

Missing signals
    present[b, m] = 0 means signal m is missing for window b: Sock Shop and LO2v2 have no
    traces, modality dropout removes a signal during training (RQ2), and Stage 4 removes
    signals at test time. A missing signal's tokens are set to zero, as in the proposal
    (Section 7.8), and the attention layer is told to ignore them.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

FUSIONS = ("attention", "concat", "gated", "decision")
SIGNALS = ("logs", "metrics", "traces")


class TCNBlock(nn.Module):
    """One block of a Temporal Convolutional Network (Bai, Kolter and Koltun, 2018):
    a dilated 1-D convolution over time, then a residual connection. "Dilated" means the
    convolution skips seconds (1, 2, 4 apart), so a few layers cover the whole window."""

    def __init__(self, ch_in, ch_out, dilation, dropout):
        super().__init__()
        self.conv1 = nn.Conv1d(ch_in, ch_out, 3, padding=dilation, dilation=dilation)
        self.conv2 = nn.Conv1d(ch_out, ch_out, 3, padding=dilation, dilation=dilation)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv1d(ch_in, ch_out, 1) if ch_in != ch_out else nn.Identity()

    def forward(self, x):                       # x [N, ch_in, W]
        h = self.drop(F.gelu(self.conv1(x)))
        h = self.drop(F.gelu(self.conv2(h)))
        return F.gelu(h + self.skip(x))


class MetricEncoder(nn.Module):
    """TCN for metrics. Input [B, W, S, 16] (8 kinds + 8 mask values per service and second).
    Each service is read by the same TCN, then services are pooled, then seconds are averaged
    into P sub-windows. Output [B, P, d]."""

    def __init__(self, d, P, dropout):
        super().__init__()
        self.P = P
        self.tcn = nn.Sequential(TCNBlock(16, d, 1, dropout), TCNBlock(d, d, 2, dropout), TCNBlock(d, d, 4, dropout))
        self.out = nn.Linear(2 * d, d)

    def forward(self, x):
        B, W, S, C = x.shape
        h = self.tcn(x.permute(0, 2, 3, 1).reshape(B * S, C, W))           # [B*S, d, W]
        h = h.reshape(B, S, -1, W)
        # a service counts in the pooling only if at least one of its values was measured
        seen = (x[..., 8:].sum(dim=(1, 3)) > 0).float()                     # [B, S]
        w = seen / seen.sum(1, keepdim=True).clamp(min=1)
        mean = (h * w[:, :, None, None]).sum(1)                             # [B, d, W]
        mx = h.masked_fill(seen[:, :, None, None] == 0, -1e4).max(1).values
        mx = torch.where(seen.sum(1)[:, None, None] > 0, mx, torch.zeros_like(mx))
        h = torch.cat([mean, mx], 1)                                        # [B, 2d, W]
        h = F.adaptive_avg_pool1d(h, self.P).transpose(1, 2)                # [B, P, 2d]
        return self.out(h)


class LogEncoder(nn.Module):
    """Log encoder. DistilBERT itself is frozen and was run once in Stage 2, so
    its 768-number template vectors arrive here already averaged per sub-window. This
    encoder projects them, with the volume and level shares, to size d. Output [B, P, d].

    Each of the 776 input numbers is first standardised with the mean and standard deviation
    of that number over the training windows (version 1.3). Why: the mean template vectors of
    different windows are very alike (most lines are the same few DEBUG messages), so the
    differences that matter are tiny next to the shared part. Standardising each number over
    the training windows makes those differences visible to the network. The statistics are
    fixed before training (set_input_stats) and saved with the model."""

    def __init__(self, d_in, d, dropout):
        super().__init__()
        self.register_buffer("mu", torch.zeros(d_in))
        self.register_buffer("sd", torch.ones(d_in))
        self.net = nn.Sequential(nn.Linear(d_in, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d))

    def set_input_stats(self, mu, sd):
        self.mu.copy_(torch.as_tensor(mu, dtype=torch.float32))
        self.sd.copy_(torch.as_tensor(sd, dtype=torch.float32).clamp(min=1e-4))   # a constant number stays 0

    def forward(self, x):                       # x [B, P, 776]
        z = ((x - self.mu) / self.sd).clamp(-10, 10)
        return self.net(z)


class GATLayer(nn.Module):
    """One graph attention layer (Velickovic et al., 2018), written for small dense graphs.
    Each service (node) gathers information from the services it calls or is called by,
    and learns how much weight to give each of them (the attention weights alpha).
        e_ij   = LeakyReLU(a_src . W h_i + a_dst . W h_j)   for every edge j -> i and i -> i
        alpha  = softmax over the neighbours j of node i
        h_i'   = ELU( sum_j alpha_ij W h_j ), with several heads side by side"""

    def __init__(self, d_in, d_out, heads, dropout):
        super().__init__()
        assert d_out % heads == 0
        self.h, self.dh = heads, d_out // heads
        self.W = nn.Linear(d_in, d_out, bias=False)
        self.a_src = nn.Parameter(torch.randn(heads, self.dh) * 0.1)
        self.a_dst = nn.Parameter(torch.randn(heads, self.dh) * 0.1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, adj):                  # x [N, S, d_in], adj [N, S, S] with 1 = edge (self loops included)
        N, S, _ = x.shape
        h = self.W(x).view(N, S, self.h, self.dh)                           # [N, S, H, dh]
        e = (h * self.a_src).sum(-1)[:, :, None, :] + (h * self.a_dst).sum(-1)[:, None, :, :]   # [N, S, S, H]
        e = F.leaky_relu(e, 0.2).masked_fill(adj[..., None] == 0, -1e4)
        alpha = self.drop(torch.softmax(e, dim=2))                          # over neighbours j
        out = torch.einsum("nijh,njhd->nihd", alpha, h).reshape(N, S, -1)
        return F.elu(out)


class TraceEncoder(nn.Module):
    """GAT for traces. Input: node features [B, P, S, 5] and one call graph [B, S, S] per
    window. Two GAT layers run on the graph of every sub-window, then the services that had
    spans are pooled (mean and maximum). Output [B, P, d]."""

    def __init__(self, d, dropout, heads=4):
        super().__init__()
        self.inp = nn.Linear(5, d)
        self.g1, self.g2 = GATLayer(d, d, heads, dropout), GATLayer(d, d, heads, dropout)
        self.out = nn.Linear(2 * d, d)

    def forward(self, node, adj):
        B, P, S, C = node.shape
        a = ((adj + adj.transpose(1, 2)) > 0).float()                       # calls in both directions carry information
        a = torch.clamp(a + torch.eye(S, device=adj.device), max=1)         # every node also keeps itself
        a = a[:, None].expand(B, P, S, S).reshape(B * P, S, S)
        x = F.gelu(self.inp(node.reshape(B * P, S, C)))
        x = x + self.g1(x, a)
        x = x + self.g2(x, a)
        seen = node.reshape(B * P, S, C)[..., 4]                            # share of seconds with spans
        has = (seen > 0).float()
        mean = (x * has[..., None]).sum(1) / has.sum(1, keepdim=True).clamp(min=1)
        mx = x.masked_fill(has[..., None] == 0, -1e4).max(1).values
        mx = torch.where(has.sum(1, keepdim=True) > 0, mx, torch.zeros_like(mx))
        return self.out(torch.cat([mean, mx], -1)).reshape(B, P, -1)


class TokenMixer(nn.Module):
    """One transformer layer over the P tokens of one signal, with a learned position for
    each sub-window (first, second, ... inside the window, never the time in the case)."""

    def __init__(self, d, P, heads, dropout):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, P, d))
        self.layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True)

    def forward(self, x):
        return self.layer(x + self.pos)


class AMSFuseModel(nn.Module):
    """Encoders + one fusion method + detection head.

    fusion   one of FUSIONS
    signals  which signals the model may use, for example ("logs", "metrics") for RQ3b
    d        token size (64)
    P        tokens per signal (sub-windows per window)
    """

    def __init__(self, fusion="attention", signals=SIGNALS, d=64, P=6, heads=4, dropout=0.1):
        super().__init__()
        assert fusion in FUSIONS, fusion
        self.fusion, self.signals, self.d = fusion, tuple(signals), d
        self.enc = nn.ModuleDict()
        if "logs" in self.signals:
            self.enc["logs"] = LogEncoder(776, d, dropout)
        if "metrics" in self.signals:
            self.enc["metrics"] = MetricEncoder(d, P, dropout)
        if "traces" in self.signals:
            self.enc["traces"] = TraceEncoder(d, dropout)
        self.mix = nn.ModuleDict({s: TokenMixer(d, P, heads, dropout) for s in self.signals})
        n = len(self.signals)
        if fusion == "attention":
            self.kind_emb = nn.Parameter(torch.zeros(n, 1, d))              # tells the layer which signal a token is from
            self.cross = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True)
            self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        elif fusion == "concat":
            self.head = nn.Sequential(nn.LayerNorm(n * d), nn.Linear(n * d, d), nn.GELU(), nn.Linear(d, 1))
        elif fusion == "gated":
            self.gates = nn.ModuleList([nn.Linear(n * d, d) for _ in range(n)])   # separate gate weights per signal
            self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        else:   # decision
            self.heads = nn.ModuleList([nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
                                        for _ in range(n)])
            self.vote = nn.Parameter(torch.zeros(n))

    def tokens(self, batch):
        """Encode each signal into P tokens. Returns a list of [B, P, d] and present [B, n]."""
        toks = []
        for s in self.signals:
            if s == "logs":
                t = self.enc["logs"](batch["logs"])
            elif s == "metrics":
                t = self.enc["metrics"](batch["metrics"])
            else:
                t = self.enc["traces"](batch["trace_node"], batch["trace_adj"])
            toks.append(self.mix[s](t))
        idx = [SIGNALS.index(s) for s in self.signals]
        present = batch["present"][:, idx]                                   # [B, n]
        toks = [t * present[:, i, None, None] for i, t in enumerate(toks)]  # missing signal -> zeros
        return toks, present

    def forward(self, batch):
        """Returns the anomaly score before the sigmoid (a "logit"), shape [B]."""
        toks, present = self.tokens(batch)
        B, P = toks[0].shape[:2]
        if self.fusion == "attention":
            x = torch.cat([t + self.kind_emb[i] for i, t in enumerate(toks)], 1)          # [B, n*P, d]
            ignore = (present == 0).repeat_interleave(P, dim=1)                          # [B, n*P]
            # a window with no signal at all (possible only at test time, when signals are
            # removed and the case also has no logs): let the layer read the zero tokens, so
            # the score is a defined "no information" value instead of NaN
            ignore = ignore & ~ignore.all(1, keepdim=True)
            x = self.cross(x, src_key_padding_mask=ignore)
            keep = (~ignore).float()[..., None]
            z = (x * keep).sum(1) / keep.sum(1).clamp(min=1)
            return self.head(z).squeeze(-1)
        vecs = [t.mean(1) for t in toks]                                    # one vector per signal [B, d]
        if self.fusion == "concat":
            return self.head(torch.cat(vecs, -1)).squeeze(-1)
        if self.fusion == "gated":
            allv = torch.cat(vecs, -1)
            z = sum(torch.sigmoid(g(allv)) * v for g, v in zip(self.gates, vecs))
            return self.head(z).squeeze(-1)
        scores = torch.stack([h(v).squeeze(-1) for h, v in zip(self.heads, vecs)], -1)   # [B, n]
        # learned vote weights, used only over the signals that are present
        w = torch.softmax(self.vote[None].expand_as(present).masked_fill(present == 0, -1e4), -1)
        return (w * scores).sum(-1)


def count_parameters(model):
    """Number of trainable numbers in the model (reported for the equal-budget check)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def modality_dropout(present, p_drop, generator=None):
    """Modality dropout (RQ2): during training, remove each present signal with probability
    p_drop, but always keep at least one signal for every window."""
    if p_drop <= 0:
        return present
    drop = (torch.rand(present.shape, generator=generator, device=present.device) < p_drop) & (present > 0)
    out = present.masked_fill(drop, 0)
    empty = out.sum(1) == 0
    if empty.any():                              # all signals dropped: put the original signals back
        out[empty] = present[empty]
    return out
