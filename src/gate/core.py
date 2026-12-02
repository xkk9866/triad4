"""Fold-parallel functional networks.

Every leave-one-participant-out fold is an independent network; all folds are stored in one set of batched tensors
(leading dimension F) and trained together on the full training batch of each fold.  A fold's loss depends only on its
own parameters and its own training mask, so summing the fold losses and taking one optimiser step is exactly F
independent trainings.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------------------------------- batched layers
INIT_SEED = [0]


def lin_init(p: dict, name: str, nf: int, i: int, o: int, gen: torch.Generator = None, bias=True, scale=1.0):
    """Common random numbers: column j of a layer with fan-in i is drawn from a generator seeded by (seed, i, j), so
    every method's networks of the same shape start from identical weights (the generator argument is unused)."""
    bound = scale / math.sqrt(i)
    cols = []
    for j in range(o):
        g = torch.Generator().manual_seed(1_000_003 * INIT_SEED[0] + 7919 * i + j)
        cols.append(torch.rand(nf, i, generator=g))
    W = torch.stack(cols, 2)
    p[name + ".W"] = ((W * 2 - 1) * bound).to(DEV).requires_grad_()
    if bias:
        p[name + ".b"] = torch.zeros(nf, o, device=DEV, requires_grad=True)


def lin(p: dict, name: str, Z: torch.Tensor) -> torch.Tensor:
    """Z: [F, N, i] -> [F, N, o]."""
    out = torch.einsum("fni,fio->fno", Z, p[name + ".W"])
    b = p.get(name + ".b")
    return out if b is None else out + b[:, None, :]


def trunk_init(p, nf, d, h, gen, layers=2):
    lin_init(p, "t0", nf, d, h, gen)
    for k in range(1, layers):
        lin_init(p, f"t{k}", nf, h, h, gen)
    p["_layers"] = layers


def trunk(p, X, train, drop=0.1):
    Z = X
    for k in range(p["_layers"]):
        Z = F.gelu(lin(p, f"t{k}", Z))
        if train and drop > 0:
            Z = F.dropout(Z, drop, True)
    return Z


# ----------------------------------------------------------------------------------------------- fold data
@dataclass
class FoldData:
    X: torch.Tensor          # [F, N, d] standardised with each fold's training statistics
    tr: torch.Tensor         # [F, N] bool, training sessions of fold f
    te: torch.Tensor         # [F, N] bool, test sessions of fold f
    g: torch.Tensor          # [N] long design intent (0 calm, 1 stressor, -1 none)
    R: torch.Tensor          # [N] float median-split report (nan = tie / missing)
    r: torch.Tensor          # [F, N] float report score standardised with fold training statistics (nan missing)
    rq: torch.Tensor         # [N] float within-participant normal scores of the report (Gaussian copula; nan missing)
    c: torch.Tensor          # [N] long condition index
    K: int
    intent: torch.Tensor     # [K] long design intent of each condition
    present: torch.Tensor    # [F, K] bool condition present in fold training data
    u: torch.Tensor          # [N] long participant index
    U: int
    N: int
    nf: int


def make_folds(X, cond, design, R, r, subj, folds=None):
    """folds: list of boolean test masks (default leave-one-participant-out)."""
    X = np.asarray(X, float)
    subj = np.asarray(subj)
    subjects = list(np.unique(subj))
    if folds is None:
        folds = [subj == s for s in subjects]
    te = np.stack(folds)
    tr = ~te
    nf, N = te.shape
    Xf = np.zeros((nf, N, X.shape[1]), np.float32)
    rf = np.full((nf, N), np.nan, np.float32)
    r = np.asarray(r, float)
    for f in range(nf):
        mu, sd = X[tr[f]].mean(0), X[tr[f]].std(0) + 1e-6
        Xf[f] = np.clip((X - mu) / sd, -8, 8)
        ok = tr[f] & np.isfinite(r)
        rf[f] = (r - r[ok].mean()) / (r[ok].std() + 1e-6)
    conds = list(np.unique(cond))
    c = np.array([conds.index(v) for v in cond])
    K = len(conds)
    design = np.asarray(design).astype(int)
    intent = np.array([int(np.round(np.median(design[c == k]))) for k in range(K)])
    present = np.stack([[bool((tr[f] & (c == k)).any()) for k in range(K)] for f in range(nf)])
    uidx = np.array([subjects.index(v) for v in subj])
    from scipy.stats import norm, rankdata
    rq = np.full(N, np.nan)
    for s_ in subjects:
        m = (subj == s_) & np.isfinite(r)
        if m.sum() >= 2:
            rq[m] = norm.ppf(rankdata(r[m]) / (m.sum() + 1))
    t = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=DEV)
    return FoldData(t(Xf), t(tr, torch.bool), t(te, torch.bool), t(design, torch.long), t(R), t(rf),
                    t(rq), t(c, torch.long), K, t(intent, torch.long), t(present, torch.bool), t(uidx, torch.long),
                    len(subjects), N, nf), conds


def masked_mean(v, m):
    """v, m: [F, N] -> [F] mean of v over m (0 where empty)."""
    m = m.float()
    return (torch.nan_to_num(v) * m).sum(1) / m.sum(1).clamp_min(1.0)


# ----------------------------------------------------------------------------------------------- trainer
def train(method, D: FoldData, seed=0, steps=400, lr=3e-3, wd=1e-2, h=64, lr_label=3e-2):
    INIT_SEED[0] = seed
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    p = method.init(D, h, gen)
    net = lambda k: k.endswith(".W") or k.endswith(".b")
    ok = lambda k, v: isinstance(v, torch.Tensor) and v.requires_grad and not k.startswith(("_", "sop."))
    decay = [v for k, v in p.items() if ok(k, v) and k.endswith(".W")]
    bias = [v for k, v in p.items() if ok(k, v) and k.endswith(".b")]
    label = [v for k, v in p.items() if ok(k, v) and not net(k)]      # label-model parameters (low-dimensional)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": wd}, {"params": bias, "weight_decay": 0.0},
                             {"params": label, "weight_decay": 0.0, "lr": lr_label}], lr=lr)
    extra = method.optimizers(p) if hasattr(method, "optimizers") else []
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        for o in extra:
            o.zero_grad(set_to_none=True)
        loss = method.loss(p, D, step, steps)
        loss.backward()
        opt.step()
        for o in extra:
            o.step()
        if hasattr(method, "after_step"):
            method.after_step(p, D, step, steps)
    with torch.no_grad():
        S = method.score(p, D)                      # [F, N] logits
    out = torch.zeros(D.N, device=DEV)
    for f in range(D.nf):
        out[D.te[f]] = S[f, D.te[f]]
    return out.cpu().numpy(), p
