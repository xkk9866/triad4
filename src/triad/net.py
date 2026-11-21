"""Temporal neural detectors on raw physiological signals, and TRIAD-Net.

Every network reads one fixed-length window of the raw multichannel signal (60 s at 64 Hz) and returns the log-odds
that the window was recorded in the activated state; the log-odds of a session is the mean over its windows.  Windows
have a fixed length on purpose: a model that reads whole sessions can tell conditions apart by their duration.

Three temporal architectures share that interface:
    resnet  one-dimensional residual network (the end-to-end baseline of the affect-recognition literature)
    crnn    convolutional stem followed by a bidirectional GRU over the down-sampled sequence
    tfm     convolutional patch embedding followed by a Transformer encoder

The input of a network is physiology only.  The design condition and the questionnaire never enter it; they define the
target it is trained on.  All neural methods are participant-wise bagged ensembles of K members (member k never sees
the participants of fold k), so that TRIAD-Net, which needs out-of-fold predictions as physiological evidence, and
the baselines differ in nothing but that target.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import _safe_logit


# ============================================================================================ data
class RawData:
    """Raw windows of a set of sessions.  W [n_win, C, L] float32, sess [n_win] session index, n number of sessions."""

    def __init__(self, W, sess, n):
        self.W, self.sess, self.n = W, np.asarray(sess), int(n)

    def subset(self, m):
        idx = np.where(m)[0]
        remap = -np.ones(self.n, dtype=int)
        remap[idx] = np.arange(len(idx))
        keep = remap[self.sess] >= 0
        return RawData(self.W[keep], remap[self.sess[keep]], len(idx))

    def __len__(self):
        return self.n


# ============================================================================================ networks
class _ResBlock(nn.Module):
    def __init__(self, cin, cout, k, stride):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, k, stride=stride, padding=k // 2, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, k, padding=k // 2, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        self.sc = None if (cin == cout and stride == 1) else nn.Sequential(nn.Conv1d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm1d(cout))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(y + (x if self.sc is None else self.sc(x)))


class RawNet(nn.Module):
    """Window encoder -> window log-odds.  arch in {"resnet", "crnn", "tfm"}."""

    def __init__(self, n_ch, arch="resnet", width=32, p_h=0.3):
        super().__init__()
        self.arch = arch
        self.stem = nn.Sequential(nn.Conv1d(n_ch, width, 15, stride=2, padding=7, bias=False), nn.BatchNorm1d(width), nn.ReLU(), nn.MaxPool1d(2))
        if arch == "resnet":
            chans = [width, width, 2 * width, 2 * width, 4 * width]
            self.body = nn.Sequential(*[_ResBlock(chans[i], chans[i + 1], 9, 2) for i in range(4)])
            h = 4 * width
        elif arch == "crnn":
            self.body = nn.Sequential(_ResBlock(width, width, 9, 2), _ResBlock(width, 2 * width, 9, 2), _ResBlock(2 * width, 2 * width, 9, 2))
            self.rnn = nn.GRU(2 * width, 2 * width, batch_first=True, bidirectional=True)
            h = 4 * width
        elif arch == "tfm":
            self.body = nn.Sequential(_ResBlock(width, 2 * width, 9, 2), nn.Conv1d(2 * width, 4 * width, 8, stride=8), nn.BatchNorm1d(4 * width), nn.ReLU())
            layer = nn.TransformerEncoderLayer(4 * width, 4, 8 * width, dropout=0.1, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            h = 4 * width
        else:
            raise ValueError(arch)
        self.drop = nn.Dropout(p_h)
        self.out = nn.Linear(h, 1)

    @staticmethod
    def _pe(T, H, dev):
        pos = torch.arange(T, device=dev).float()[:, None]
        div = torch.exp(torch.arange(0, H, 2, device=dev).float() * (-math.log(10000.0) / H))
        pe = torch.zeros(T, H, device=dev)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        return pe

    def forward(self, w):
        """w [B, C, L] -> window log-odds [B] (the embedding is kept in self._h for a second head)."""
        self._h = self.embed(w)
        return self.out(self.drop(self._h)).squeeze(-1)

    def embed(self, w):
        h = self.body(self.stem(w))
        if self.arch == "resnet":
            h = h.mean(-1)
        elif self.arch == "crnn":
            o, _ = self.rnn(h.transpose(1, 2))
            h = o.mean(1)
        else:
            t = h.transpose(1, 2)
            t = self.enc(t + self._pe(t.shape[1], t.shape[2], t.device)[None])
            h = t.mean(1)
        return h


class TwoHeadNet(RawNet):
    """One temporal encoder with a state head (log-odds of the latent state) and a condition head (which condition a
    window resembles): the two factors of TRIAD's instrument-marginalised detector.  The condition head follows the
    intent tree of triad.itriad.ConditionHead: no stated intent vs. stated, stressor vs. calm, condition within intent."""

    def __init__(self, n_ch, n_cond, arch="resnet", width=32, p_h=0.3, groups=None):
        super().__init__(n_ch, arch, width, p_h)
        self.out_c = nn.Linear(4 * width, n_cond)
        self.out_g = nn.Linear(4 * width, 1)   # stressor vs. calm among stated intents
        self.out_n = nn.Linear(4 * width, 1)   # no stated intent vs. stated
        g = torch.zeros(n_cond, dtype=torch.long) if groups is None else torch.as_tensor(groups, dtype=torch.long)
        self.register_buffer("grp", g)

    def cond_logits(self):
        return self.out_c(self.drop(self._h.float()))

    def head_logits(self):
        h = self.drop(self._h.float())
        return self.out_c(h), self.out_g(h).squeeze(-1), self.out_n(h).squeeze(-1)

    def tree_proba(self):
        zc, zg, zn = (t.float() for t in self.head_logits())
        has_none = bool((self.grp < 0).any())
        has_stated = bool((self.grp >= 0).any())
        p_none = torch.sigmoid(zn) if (has_none and has_stated) else torch.full_like(zg, 1.0 if has_none else 0.0)
        two = bool((self.grp == 0).any() and (self.grp == 1).any())
        p_s = torch.sigmoid(zg) if two else torch.full_like(zg, 1.0 if bool((self.grp == 1).any()) else 0.0)
        out = torch.zeros_like(zc)
        for g, pg in ((-1, p_none), (0, (1 - p_none) * (1 - p_s)), (1, (1 - p_none) * p_s)):
            m = self.grp == g
            if m.any():
                out[:, m] = pg[:, None] * torch.softmax(zc[:, m], -1)
        return out


# ============================================================================================ training
def _folds(subj, K, seed=0):
    """Participant-wise fold id of every session (deterministic given the seed)."""
    subs = np.unique(subj)
    perm = np.random.default_rng(seed).permutation(len(subs))
    fid = {s: int(k % K) for k, s in enumerate(subs[perm])}
    return np.array([fid[s] for s in subj])


class Ensemble:
    """K participant-wise bagged window networks trained on soft session targets broadcast to the session's windows.

    `step(target, n_epochs)` runs n_epochs of every member on its own participants; `oof()` returns the out-of-fold
    session log-odds; `predict(data)` the ensemble-mean session log-odds on new sessions.
    """

    def __init__(self, data: RawData, subj, arch="resnet", K=3, lr=1e-3, wd=1e-2, epochs=30, batch=64, seed=0, device="cpu", amp=True,
                 n_cond=0, groups=None):
        self.data, self.arch, self.K, self.dev = data, arch, K, device
        self.epochs, self.batch = epochs, batch
        self.amp = amp and str(device).startswith("cuda")
        self.fold = _folds(np.asarray(subj), K, seed)
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.W = torch.as_tensor(data.W, device=device)
        self.ws = np.asarray(data.sess)
        self.n = len(data)
        self.nets = [(TwoHeadNet(data.W.shape[1], n_cond, arch, groups=groups) if n_cond else RawNet(data.W.shape[1], arch)).to(device)
                     for _ in range(K)]
        self.opts = [torch.optim.AdamW(n.parameters(), lr=lr, weight_decay=wd) for n in self.nets]
        self.scheds = [torch.optim.lr_scheduler.OneCycleLR(o, max_lr=lr, total_steps=None, epochs=epochs,
                                                           steps_per_epoch=max(1, math.ceil((self.fold[self.ws] != k).sum() / batch)),
                                                           pct_start=0.15) for k, o in enumerate(self.opts)]
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.win_idx = [np.where(self.fold[self.ws] != k)[0] for k in range(K)]  # training windows of member k
        self.sess_count = np.bincount(self.ws, minlength=self.n).clip(min=1)

    def _aug(self, w):
        return w * (1 + 0.1 * torch.randn(w.shape[0], w.shape[1], 1, device=w.device)) + 0.05 * torch.randn_like(w)

    extra_opts = None  # optional per-member optimisers for parameters outside the network (crowd layer)

    def step(self, target=None, n_epochs=None, loss_fn=None):
        """target [n_sessions] soft labels in [0, 1] (NaN = session not used); or loss_fn(net, z, window_idx)."""
        n_epochs = n_epochs or self.epochs
        use = np.ones(self.n, bool) if target is None else np.isfinite(target)
        yw = None if target is None else torch.as_tensor(np.nan_to_num(target, nan=0.5)[self.ws], dtype=torch.float32, device=self.dev)
        for _ in range(n_epochs):
            for k, net in enumerate(self.nets):
                idx = self.win_idx[k]
                idx = idx[use[self.ws[idx]]]
                if len(idx) < 8:
                    continue
                net.train()
                perm = self.rng.permutation(idx)
                for i in range(0, len(perm), self.batch):
                    b = perm[i:i + self.batch]
                    if len(b) < 4:
                        continue
                    bt = torch.as_tensor(b, device=self.dev)
                    with torch.autocast("cuda", enabled=self.amp):
                        z = net(self._aug(self.W[bt]))
                    z = z.float()
                    loss = loss_fn(net, z, bt) if loss_fn is not None else F.binary_cross_entropy_with_logits(z, yw[bt])
                    self.opts[k].zero_grad(set_to_none=True)
                    if self.extra_opts is not None:
                        self.extra_opts[k].zero_grad(set_to_none=True)
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.opts[k])
                    if self.extra_opts is not None:
                        self.scaler.unscale_(self.extra_opts[k])
                    nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                    self.scaler.step(self.opts[k])
                    if self.extra_opts is not None:
                        self.scaler.step(self.extra_opts[k])
                    self.scaler.update()
                    try:
                        self.scheds[k].step()
                    except ValueError:  # more steps than scheduled (targets changed the number of usable windows)
                        pass

    @torch.no_grad()
    def _window_logits(self, net, W, size=256):
        net.eval()
        out = []
        for i in range(0, len(W), size):
            with torch.autocast("cuda", enabled=self.amp):
                out.append(net(W[i:i + size]).float())
        return torch.cat(out) if out else torch.zeros(0, device=self.dev)

    @torch.no_grad()
    def _window_both(self, net, W, size=256):
        net.eval()
        zs, ps = [], []
        for i in range(0, len(W), size):
            with torch.autocast("cuda", enabled=self.amp):
                z = net(W[i:i + size]).float()
                pc = net.tree_proba()
            zs.append(z)
            ps.append(pc)
        return torch.cat(zs).cpu().numpy(), torch.cat(ps).cpu().numpy()

    @torch.no_grad()
    def predict_both(self, data: RawData):
        """Ensemble-mean window state log-odds and condition probabilities."""
        W = torch.as_tensor(data.W, device=self.dev)
        out = [self._window_both(net, W) for net in self.nets]
        return np.mean([o[0] for o in out], 0), np.mean([o[1] for o in out], 0)

    @torch.no_grad()
    def oof(self):
        """Out-of-fold session log-odds: a session is scored by the member that never saw its participant."""
        z = np.zeros(len(self.ws))
        for k, net in enumerate(self.nets):
            m = np.where(self.fold[self.ws] == k)[0]
            if len(m):
                z[m] = self._window_logits(net, self.W[torch.as_tensor(m, device=self.dev)]).cpu().numpy()
        return np.bincount(self.ws, weights=z, minlength=self.n) / self.sess_count

    @torch.no_grad()
    def predict(self, data: RawData, return_windows=False):
        W = torch.as_tensor(data.W, device=self.dev)
        z = np.mean([self._window_logits(net, W).cpu().numpy() for net in self.nets], 0)
        d = np.bincount(data.sess, weights=z, minlength=data.n) / np.bincount(data.sess, minlength=data.n).clip(min=1)
        return (d, z) if return_windows else d


# ============================================================================================ methods
class _NeuralBase:
    def __init__(self, arch="resnet", K=3, epochs=30, device="cpu", seed=0, **kw):
        self.arch, self.K, self.epochs, self.device, self.seed, self.kw = arch, K, epochs, device, seed, kw

    def _ens(self, data, subj, seed=None):
        return Ensemble(data, subj, arch=self.arch, K=self.K, epochs=self.epochs, device=self.device,
                        seed=self.seed if seed is None else seed, **self.kw)

    def predict_logit(self, data, return_windows=False):
        return self.ens_.predict(data, return_windows)


def _labels(design, R):
    d = np.asarray(design, float).copy()
    d[d < 0] = np.nan
    return d, np.asarray(R, float)


class NetSupervised(_NeuralBase):
    """target in {"design", "report", "filter"}: B1 / B2 / B6 with a temporal network."""

    def __init__(self, target="design", **kw):
        super().__init__(**kw)
        self.target = target

    def fit(self, data, cond, design, Q, R, subj, X=None):
        d, r = _labels(design, R)
        y = d if self.target == "design" else (r if self.target == "report" else np.where(np.isfinite(d) & np.isfinite(r) & (d == r), d, np.nan))
        self.ens_ = self._ens(data, subj)
        self.ens_.step(y)
        return self


class NetTwoHead(_NeuralBase):
    """B4: a design-trained and a report-trained network; the prediction averages the two log-odds."""

    def fit(self, data, cond, design, Q, R, subj, X=None):
        d, r = _labels(design, R)
        self.a_, self.b_ = self._ens(data, subj), self._ens(data, subj, seed=self.seed + 1)
        self.a_.step(d)
        self.b_.step(r)
        return self

    def predict_logit(self, data, return_windows=False):
        return 0.5 * (self.a_.predict(data) + self.b_.predict(data))


class NetCrowd(_NeuralBase):
    """B8 with a network: the crowd layer of Rodrigues & Pereira (2018).  The network gives P(S | x); the design label
    and the binarised report are two annotators with learnable sensitivity and specificity; network and annotator
    parameters are trained jointly by the marginal likelihood of the two labels."""

    def fit(self, data, cond, design, Q, R, subj, X=None):
        d, r = _labels(design, R)
        dev = self.device
        self.ens_ = ens = self._ens(data, subj)
        lab = np.stack([d, r], 1)[ens.ws]
        L = torch.as_tensor(np.nan_to_num(lab, nan=0.0), dtype=torch.float32, device=dev)
        Mk = torch.as_tensor(np.isfinite(lab), device=dev)
        crowd = [nn.Parameter(torch.full((2, 2), 1.5, device=dev)) for _ in ens.nets]  # logit sens./spec. per annotator
        for net, c in zip(ens.nets, crowd):
            net.crowd = c
        ens.extra_opts = [torch.optim.Adam([c], lr=1e-2) for c in crowd]

        def loss_fn(net, z, bt):
            sens, spec = torch.sigmoid(net.crowd[:, 0]), torch.sigmoid(net.crowd[:, 1])
            l, m = L[bt], Mk[bt]
            zero = torch.zeros_like(l)
            lp1 = torch.where(m, torch.log(torch.where(l > 0.5, sens, 1 - sens).clamp(min=1e-6)), zero).sum(1)
            lp0 = torch.where(m, torch.log(torch.where(l > 0.5, 1 - spec, spec).clamp(min=1e-6)), zero).sum(1)
            return -torch.logaddexp(F.logsigmoid(z) + lp1, F.logsigmoid(-z) + lp0).mean()

        ens.step(None, loss_fn=loss_fn)
        return self


class NetPosterior(_NeuralBase):
    """A temporal network trained on a posterior computed without it: Dawid-Skene (B7), or TRIAD with the
    feature-based detector as evidence (the two-stage use of TRIAD)."""

    def __init__(self, source="triad", **kw):
        super().__init__(**kw)
        self.source = source

    def fit(self, data, cond, design, Q, R, subj, X=None):
        if self.source == "ds":
            from .baselines import DawidSkene
            m = DawidSkene(None)
            m._fit_final = lambda *a, **k: None
            m.fit(None, cond, design, Q, R, subj)
            g = m.mu_
        else:
            from .model import TRIAD, _ScaledLR
            m = TRIAD(_ScaledLR() if self.source == "triad" else None, tau=1.0 if self.source == "triad" else 0.0).fit(X, cond, design, Q, R, subj)
            g = m.gamma_
            self.triad_ = m
        self.gamma_ = g
        self.ens_ = self._ens(data, subj)
        self.ens_.step(g)
        return self


class TriadNet(_NeuralBase):
    """TRIAD with a temporal network as its physiological view (the estimator of the paper, end to end on raw signals).

    The network ensemble *is* the physiological view: K participant-disjoint members are trained on the current
    posterior; every `refresh` epochs their out-of-fold session log-odds (a member scores only participants it never
    trained on: cross-fitting) are calibrated against the posterior by a one-dimensional logistic link (Challenge 2),
    enter the E-step as the physiological likelihood ratio, and the M-step updates efficacies and report parameters in
    closed form.  A refresh is accepted only while the posterior's expected disagreement with the reports stays within
    delta of its best value (the report-validity constraint); the first rejected refresh restores the last feasible
    posterior, which the members then finish training on.  The deployed detector is the ensemble itself.
    """

    def __init__(self, a=20.0, refresh=5, use_x=True, tau=1.0, delta=0.005, anchor=True, **kw):
        super().__init__(**kw)
        self.a, self.refresh, self.use_x, self.tau, self.delta, self.anchor = a, refresh, use_x, tau, delta, anchor

    def fit(self, data, cond, design, Q, R, subj, X=None):
        from sklearn.linear_model import LogisticRegression
        from .model import TRIAD, fit_soft
        cond, design, subj = np.asarray(cond), np.asarray(design), np.asarray(subj)
        Q = np.asarray(Q, float)
        Q = Q[:, None] if Q.ndim == 1 else Q
        # design-and-report EM (closed forms) -> gamma*, the reference posterior
        em = TRIAD(None, tau=0.0, pi_prior=self.a).fit(np.zeros((len(cond), 1)), cond, design, Q, R, subj)
        sidx = em.sidx_
        gamma = em.gamma_.copy()
        self.gamma_cq_ = gamma.copy()
        Ra = np.asarray(R, float) if R is not None else TRIAD._binarise(Q[:, 0], sidx)
        ens = self._ens(data, subj)
        best = TRIAD._flip_rate(gamma, Ra) if np.isfinite(Ra).any() else None
        frozen = not self.use_x
        self.history_, done = [], 0
        while done < self.epochs:
            n_ep = min(self.refresh, self.epochs - done)
            ens.step(gamma, n_epochs=n_ep)
            done += n_ep
            if frozen or done >= self.epochs:
                continue
            d = ens.oof()
            cal = fit_soft(LogisticRegression(C=1.0), d[:, None], gamma)
            xterm = _safe_logit(cal.predict_proba(d[:, None])[:, 1]) - _safe_logit(gamma.mean())
            em.pi_ = em._m_pi(gamma, cond)
            em.alpha_, em.beta_, em.sigma_ = em._m_q(gamma, Q, sidx)
            lg = _safe_logit(np.array([em.pi_[c] for c in cond])) + em._q_loglr(Q, sidx) + self.tau * xterm
            new = 1.0 / (1.0 + np.exp(-lg))
            eps = TRIAD._flip_rate(new, Ra) if best is not None else None
            ok = (not self.anchor) or best is None or eps <= best + self.delta
            self.history_.append(dict(epoch=done, eps_R=eps, accepted=bool(ok), slope=float(cal.coef_[0, 0])))
            if ok:
                gamma = new
                best = min(best, eps) if best is not None else None
            else:
                frozen = True  # keep the last feasible posterior; the members finish training on it
        self.ens_, self.gamma_ = ens, gamma
        self.conds_ = list(np.unique(cond))
        self.pi_ = {c: float(gamma[cond == c].mean()) for c in self.conds_}
        self.eta_ = float(np.mean([h["slope"] for h in self.history_])) if self.history_ else 0.0
        self.beta_ = float(np.ravel(em.beta_)[0]) if em.beta_ is not None else np.nan
        self.sigma_ = float(np.ravel(em.sigma_)[0]) if em.sigma_ is not None else np.nan
        self.eps_C_ = TRIAD._flip_rate(gamma, np.where(design >= 0, design, np.nan))
        self.n_x_used_ = int(sum(h["accepted"] for h in self.history_))
        return self

    def report_flip_rate(self, R):
        from .model import TRIAD
        return TRIAD._flip_rate(self.gamma_, np.asarray(R, dtype=float))


class TriadMarginalNet(_NeuralBase):
    """TRIAD with a temporal detector.  The latent-state model (report-constrained EM on the session features) gives the
    posterior and the efficacies; one temporal network per bagged member reads the raw window and has a state head,
    trained on the posterior, and a condition head, trained on the condition.  The deployed detector is the
    instrument-marginalised predictive  P(S=1|w) = sum_c p(c|w) sigmoid(logit pi_c + eta (f(w) - m_c)),  with eta
    calibrated on the reports from the out-of-fold state scores (triad.itriad)."""

    def __init__(self, calibrate=True, marginal=True, **kw):
        super().__init__(**kw)
        self.calibrate, self.marginal = calibrate, marginal

    def fit(self, data, cond, design, Q, R, subj, X=None):
        import torch.nn.functional as F
        from .itriad import InstrumentTriad, LinearPhysiology
        cond, subj = np.asarray(cond), np.asarray(subj)
        Q = np.asarray(Q, float)
        Q = Q[:, None] if Q.ndim == 1 else Q
        lat = InstrumentTriad(phys=lambda: LinearPhysiology(0.1), eta0=0.0, random_state=self.seed)
        lat.fit(X, cond, design, Q, R, subj)
        self.lat_ = lat
        g = lat.gamma_
        self.conds_ = list(np.unique(cond))
        cid = np.array([self.conds_.index(c) for c in cond])
        design = np.asarray(design)
        cgroups = [int(np.round(np.mean(design[cond == c]))) for c in self.conds_]
        sgrp = np.array([cgroups[k] for k in cid])
        ens = Ensemble(data, subj, arch=self.arch, K=self.K, epochs=self.epochs, device=self.device, seed=self.seed,
                       n_cond=len(self.conds_), groups=cgroups, **self.kw)
        dev = self.device
        yw = torch.as_tensor(g[ens.ws], dtype=torch.float32, device=dev)
        cw = torch.as_tensor(cid[ens.ws], dtype=torch.long, device=dev)
        gw = torch.as_tensor(sgrp[ens.ws], dtype=torch.long, device=dev)
        has_none, two = bool((sgrp < 0).any() and (sgrp >= 0).any()), bool((sgrp == 0).any() and (sgrp == 1).any())

        def loss_fn(net, z, bt):
            zc, zg, zn = net.head_logits()
            loss = F.binary_cross_entropy_with_logits(z, yw[bt]) + F.cross_entropy(zc, cw[bt])
            gb = gw[bt]
            if two:
                st = gb >= 0
                if st.any():
                    loss = loss + F.binary_cross_entropy_with_logits(zg[st], (gb[st] == 1).float())
            if has_none:
                loss = loss + F.binary_cross_entropy_with_logits(zn, (gb < 0).float())
            return loss

        ens.step(None, loss_fn=loss_fn)
        self.ens_ = ens
        # calibration of the within-condition term on the reports (out-of-fold state scores, centred by condition)
        f_oof = ens.oof()
        e = np.zeros(len(g))
        for c in self.conds_:
            m = cond == c
            e[m] = f_oof[m] - f_oof[m].mean()
        ell = _safe_logit(np.array([lat.pi_[c] for c in cond]))
        self.eta_ = lat.report_eta(ell, e, Q, lat.em_.sidx_) if self.calibrate else 1.0
        zw, _ = ens.predict_both(data)
        f_tr = np.bincount(ens.ws, weights=zw, minlength=ens.n) / ens.sess_count
        self.m_ = np.array([f_tr[cond == c].mean() for c in self.conds_])
        self.ell_ = _safe_logit(np.array([lat.pi_[c] for c in self.conds_]))
        self.pi_, self.gamma_, self.eps_C_ = lat.pi_, g, lat.eps_C_
        self.beta_ = float(np.ravel(lat.beta_)[0])
        self.sigma_ = float(np.ravel(lat.sigma_)[0])
        return self

    def report_flip_rate(self, R):
        from .model import TRIAD
        return TRIAD._flip_rate(self.gamma_, np.asarray(R, dtype=float))

    def predict_logit(self, data, return_windows=False):
        zw, P = self.ens_.predict_both(data)
        if self.marginal:
            p = (P * (1.0 / (1.0 + np.exp(-(self.ell_[None, :] + self.eta_ * (zw[:, None] - self.m_[None, :])))))).sum(1)
            lw = _safe_logit(p)
        else:
            lw = zw
        d = np.bincount(data.sess, weights=lw, minlength=data.n) / np.bincount(data.sess, minlength=data.n).clip(min=1)
        return (d, lw) if return_windows else d
