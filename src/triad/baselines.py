"""Published baselines for learning a stress detector from design conditions and/or self-reports.

All baselines expose  fit(X, cond, design, Q, R, subj)  and  predict_logit(X)  so that the evaluation harness can
treat them like TRIAD.  R is the per-participant median-split self-report (NaN for ties); Q the raw scores.

ConditionOnly       classifier on design labels (condition-only training, Schmidt et al. 2018)
ReportOnly          classifier on the binarised self-report (report-only training, Bussolan et al. 2025)
NoiseRobustMLP      MLP on R with GCE / SCE / forward-correction / co-teaching / ANL-CE (Ye et al. 2023) /
                    CE_eps+MAE (Wang et al. 2024) / JAL-CE (Wang et al. 2025) losses (torch)
Raykar              learning-from-crowds EM (Raykar et al. 2010) with classifier prior and two annotators
ConfidentLearning   confident learning on the design label (Northcutt et al. 2021)
SimiFeat            training-free detection of corrupted design labels by feature-space voting (Zhu et al. 2022)
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler

from .model import _predict_logit, _safe_logit, expand, fit_soft, pool


class _Base:
    """Common plumbing: hard-label fit on sessions or (if X_win/win_sess given) on windows with broadcast labels;
    prediction pools window log-odds back to sessions."""

    def __init__(self, clf):
        self.clf = clf

    def _fit_hard(self, X, y, mask=None, X_win=None, win_sess=None):
        m = np.ones(len(y), bool) if mask is None else mask
        m &= np.isfinite(y)
        if X_win is not None:
            X, y, m = X_win, expand(y, win_sess), expand(m, win_sess)
        if len(np.unique(y[m])) < 2:  # degenerate training set: constant score
            self.clf_ = None
            return self
        self.clf_ = clone(self.clf).fit(X[m], y[m].astype(int))
        return self

    def predict_logit_windows(self, X_win):
        if self.clf_ is None:
            return np.zeros(len(X_win))
        return _predict_logit(self.clf_, X_win)

    def predict_logit(self, X, X_win=None, win_sess=None):
        if X_win is not None:
            return pool(self.predict_logit_windows(X_win), np.asarray(win_sess), len(X))
        if self.clf_ is None:
            return np.zeros(len(X))
        return _predict_logit(self.clf_, X)


class ConditionOnly(_Base):
    def fit(self, X, cond, design, Q, R, subj, X_win=None, win_sess=None):
        d = np.asarray(design, float)
        d[d < 0] = np.nan
        return self._fit_hard(X, d, None, X_win, win_sess)


class ReportOnly(_Base):
    def fit(self, X, cond, design, Q, R, subj, X_win=None, win_sess=None):
        return self._fit_hard(X, np.asarray(R, float), None, X_win, win_sess)


class _SoftBase:
    """Soft-label classifier plumbing shared by the crowd-style EM baselines."""

    def _fit_final(self, X, mu, X_win=None, win_sess=None):
        if X_win is not None:
            self.clf_ = fit_soft(self.clf, X_win, expand(mu, win_sess))
        else:
            self.clf_ = fit_soft(self.clf, X, mu)

    def predict_logit_windows(self, X_win):
        return _predict_logit(self.clf_, X_win)

    def predict_logit(self, X, X_win=None, win_sess=None):
        if X_win is not None:
            return pool(_predict_logit(self.clf_, X_win), np.asarray(win_sess), len(X))
        return _predict_logit(self.clf_, X)


# --------------------------------------------------------------------------- crowd-style EM baselines
class Raykar(_SoftBase):
    """Learning from crowds (Raykar et al., JMLR 2010): classifier prior + annotator sensitivity/specificity EM."""

    def __init__(self, clf, n_iter=10):
        self.clf, self.n_iter = clf, n_iter

    def fit(self, X, cond, design, Q, R, subj, X_win=None, win_sess=None):
        d = np.asarray(design, float)
        d[d < 0] = np.nan
        r = np.asarray(R, float)
        L = np.stack([d, r], 1)
        mu = np.nanmean(L, 1)
        mu = np.where(np.isfinite(mu), mu, 0.5)
        for _ in range(self.n_iter):
            sens = np.zeros(2)
            spec = np.zeros(2)
            for j in range(2):
                ok = np.isfinite(L[:, j])
                sens[j] = np.clip((mu[ok] * L[ok, j]).sum() / max(mu[ok].sum(), 1e-6), 1e-3, 1 - 1e-3)
                spec[j] = np.clip(((1 - mu[ok]) * (1 - L[ok, j])).sum() / max((1 - mu[ok]).sum(), 1e-6), 1e-3, 1 - 1e-3)
            if X_win is not None:
                clf = fit_soft(self.clf, X_win, expand(mu, win_sess))
                lg = pool(_predict_logit(clf, X_win), np.asarray(win_sess), len(mu))
            else:
                clf = fit_soft(self.clf, X, mu)
                lg = _predict_logit(clf, X)
            for j in range(2):
                ok = np.isfinite(L[:, j])
                lg[ok] += np.where(L[ok, j] == 1, np.log(sens[j] / (1 - spec[j])), np.log((1 - sens[j]) / spec[j]))
            new = expit(lg)
            conv = np.abs(new - mu).mean() < 1e-4
            mu = new
            if conv:
                break
        self.mu_, self.sens_, self.spec_ = mu, sens, spec
        self._fit_final(X, mu, X_win, win_sess)
        return self


# --------------------------------------------------------------------------- torch noise-robust MLPs
class NoiseRobustMLP:
    """MLP trained on binarised self-report with a label-noise-robust objective.

    loss in {"gce", "sce", "forward", "coteach", "anl", "eps", "jal"}.  For "forward", the flip matrix is estimated from
    the design/report disagreement rate on the training set (a natural, label-free-for-S estimate).  "anl", "eps" and
    "jal" are the robust losses of Ye et al. (NeurIPS 2023), Wang et al. (NeurIPS 2024) and Wang et al. (ICCV 2025);
    see _robust_loss.
    """

    def __init__(self, loss="gce", hidden=64, epochs=200, lr=1e-3, wd=1e-3, q=0.7, seed=0, device=None):
        self.loss, self.hidden, self.epochs, self.lr, self.wd, self.q, self.seed = loss, hidden, epochs, lr, wd, q, seed
        self.device = device

    def _net(self, d):
        import torch.nn as nn
        return nn.Sequential(nn.Linear(d, self.hidden), nn.ReLU(), nn.Dropout(0.2), nn.Linear(self.hidden, self.hidden),
                             nn.ReLU(), nn.Linear(self.hidden, 1))

    def fit(self, X, cond, design, Q, R, subj, X_win=None, win_sess=None):
        import torch
        import torch.nn.functional as F
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        torch.set_num_threads(1)
        dev = self.device or "cpu"
        r = np.asarray(R, float)
        d = np.asarray(design, float)
        d[d < 0] = np.nan
        if X_win is not None:
            X, r, d = X_win, expand(r, win_sess), expand(d, win_sess)
        self.scaler_ = StandardScaler().fit(X)
        Xs = self.scaler_.transform(X)
        ok = np.isfinite(r)
        Xt = torch.tensor(Xs[ok], dtype=torch.float32, device=dev)
        rt = torch.tensor(np.nan_to_num(r[ok], nan=0.5), dtype=torch.float32, device=dev)
        # forward-correction flip matrix from C/R disagreement
        both = np.isfinite(r) & np.isfinite(d)
        eps = float(np.clip((r[both] != d[both]).mean() / 2, 0.01, 0.45)) if both.any() else 0.1
        self.eps_ = eps
        nets = [self._net(Xs.shape[1]).to(dev)]
        if self.loss == "coteach":
            nets.append(self._net(Xs.shape[1]).to(dev))
        opts = [torch.optim.Adam(n.parameters(), lr=self.lr, weight_decay=self.wd) for n in nets]
        n = len(Xt)
        bs = min(64, n)
        forget = 0.0
        for ep in range(self.epochs):
            perm = torch.randperm(n, device=dev)
            if self.loss == "coteach":
                forget = min(2 * eps, 2 * eps * ep / max(1, self.epochs // 4))
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                xb, yb = Xt[idx], rt[idx]
                if self.loss == "coteach":
                    losses = []
                    for net in nets:
                        z = net(xb).squeeze(1)
                        losses.append(F.binary_cross_entropy_with_logits(z, yb, reduction="none"))
                    k = int(round((1 - forget) * len(idx)))
                    sel = [torch.argsort(l_)[:k] for l_ in losses]
                    for j, (net, opt) in enumerate(zip(nets, opts)):
                        other = sel[1 - j]
                        z = net(xb[other]).squeeze(1)
                        l = F.binary_cross_entropy_with_logits(z, yb[other])
                        opt.zero_grad(); l.backward(); opt.step()
                    continue
                z = nets[0](xb).squeeze(1)
                p = torch.sigmoid(z).clamp(1e-4, 1 - 1e-4)
                py = torch.where(yb > 0.5, p, 1 - p)
                if self.loss == "gce":
                    l = ((1 - py ** self.q) / self.q).mean()
                elif self.loss == "sce":
                    # symmetric CE (Wang et al. 2019): CE + reverse CE with log(0) clipped to A = -4
                    l = (-torch.log(py) + 4.0 * (1 - py)).mean()
                elif self.loss == "forward":
                    p_noisy = (1 - eps) * p + eps * (1 - p)
                    py_n = torch.where(yb > 0.5, p_noisy, 1 - p_noisy)
                    l = -torch.log(py_n.clamp(1e-6)).mean()
                elif self.loss in ("anl", "eps", "jal"):
                    l = _robust_loss(self.loss, z, yb)
                    if self.loss == "anl":  # ANL's L1 term on the network weights (delta = 1e-6)
                        l = l + 1e-6 * sum(w.abs().sum() for w in nets[0].parameters())
                else:
                    raise ValueError(self.loss)
                opts[0].zero_grad(); l.backward(); opts[0].step()
        self.nets_ = [n.eval() for n in nets]
        self.dev_ = dev
        return self

    def predict_logit_windows(self, X_win):
        import torch
        Xs = torch.tensor(self.scaler_.transform(X_win), dtype=torch.float32, device=self.dev_)
        with torch.no_grad():
            return np.mean([n(Xs).squeeze(1).cpu().numpy() for n in self.nets_], 0)

    def predict_logit(self, X, X_win=None, win_sess=None):
        if X_win is not None:
            return pool(self.predict_logit_windows(X_win), np.asarray(win_sess), len(X))
        return self.predict_logit_windows(X)


# --------------------------------------------------------------------------- confident learning
def _oof_session_logits(clf, X, y, subj, mask, X_win=None, win_sess=None, n_splits=5):
    """Out-of-fold (participant-grouped) logits for every session, from classifiers trained on the labelled sessions."""
    from sklearn.model_selection import GroupKFold
    subj = np.asarray(subj)
    out = np.zeros(len(y))
    g = np.unique(subj)
    k = min(n_splits, len(g))
    for tr, te in GroupKFold(k).split(np.zeros(len(y)), groups=subj):
        trm = np.zeros(len(y), bool)
        trm[tr] = True
        b = _Base(clf)
        if X_win is not None:
            b._fit_hard(X, np.where(trm, y, np.nan), mask & trm, X_win, win_sess)
            lg = b.predict_logit(X, X_win, win_sess)
        else:
            b._fit_hard(X, np.where(trm, y, np.nan), mask & trm)
            lg = b.predict_logit(X)
        out[te] = lg[te]
    return out


class ConfidentLearning(_Base):
    """Confident learning (Northcutt, Jiang and Chuang, JAIR 2021) applied to the design label.

    Out-of-fold predicted probabilities (5 participant-grouped folds) give per-class thresholds t_j, the mean
    self-confidence of the sessions labelled j; a session labelled i is a label issue when it falls in an off-diagonal
    cell of the confident joint, i.e. the class j != i with p_j >= t_j has the larger probability.  The classifier is
    retrained on the remaining sessions (cleanlab's filter_by='confident_learning')."""

    def fit(self, X, cond, design, Q, R, subj, X_win=None, win_sess=None):
        d = np.asarray(design, float)
        d[d < 0] = np.nan
        lab = np.isfinite(d)
        p1 = expit(_oof_session_logits(self.clf, X, d, subj, lab.copy(), X_win, win_sess))
        P = np.stack([1 - p1, p1], 1)
        t = np.array([P[lab & (d == j), j].mean() for j in (0, 1)])
        issue = np.zeros(len(d), bool)
        for i in np.where(lab)[0]:
            above = [j for j in (0, 1) if P[i, j] >= t[j]]
            if above:
                j = max(above, key=lambda k: P[i, k])
                issue[i] = j != int(d[i])
        self.issue_ = issue
        keep = lab & ~issue
        for j in (0, 1):  # never prune a class away entirely
            if not (keep & (d == j)).any():
                keep |= lab & (d == j)
        return self._fit_hard(X, d, keep, X_win, win_sess)


def _robust_loss(kind, z, y, p_min=1e-7):
    """Binary (K = 2) versions of three robust losses; z logits, y labels in {0, 1}.

    anl  ANL-CE (Ye et al., NeurIPS 2023): alpha NCE + beta NNCE, NNCE = 1 - (A + log p_y) / sum_k (A + log p_k),
         A = -log p_min, alpha = beta = 1 (the paper's MNIST setting); the L1 term (delta = 1e-6) is added by the caller.
    eps  CE_eps + MAE (Wang et al., NeurIPS 2024): epsilon-softmax (p_t <- (p_t + m) / (m + 1) for the arg-max class t,
         the others divided by m + 1), m = 1e4, alpha = 0.5, beta = 1 (the paper's real-world-noise CIFAR-N setting).
    jal  JAL-CE (Wang et al., ICCV 2025): alpha NCE + beta AMSE, AMSE = ||a e_y - p||^2 / K, a = 30, alpha = beta = 1
         (the paper's CIFAR-10 setting).
    NCE = (-log p_y) / sum_k (-log p_k) (Ma et al., ICML 2020)."""
    import torch
    p1 = torch.sigmoid(z)
    P = torch.stack([1 - p1, p1], 1)
    Pc = P.clamp(p_min, 1.0)
    Y = torch.stack([1 - y, y], 1)
    logP = torch.log(Pc)
    logpy = (logP * Y).sum(1)
    nce = logpy / logP.sum(1)
    if kind == "anl":
        A = -float(np.log(p_min))
        nnce = 1 - (A + logpy) / (A + logP).sum(1)
        return (nce + nnce).mean()
    if kind == "eps":
        m, alpha, beta = 1e4, 0.5, 1.0
        onehot = torch.zeros_like(P).scatter_(1, P.argmax(1, keepdim=True), 1.0)
        Pe = (Pc + m * onehot) / (m + 1)
        ce_eps = -(torch.log(Pe) * Y).sum(1)
        mae = (P - Y).abs().sum(1)
        return (alpha * ce_eps + beta * mae).mean()
    if kind == "jal":
        a, alpha, beta = 30.0, 1.0, 1.0
        amse = ((a * Y - P) ** 2).mean(1)
        return (alpha * nce + beta * amse).mean()
    raise ValueError(kind)


class SimiFeat(_Base):
    """SimiFeat-V (Zhu, Dong and Liu, ICML 2022) applied to the design label: training-free detection of corrupted labels
    by the majority vote of each session's k = 10 nearest neighbours (cosine similarity of the standardised features),
    repeated over M = 21 rounds; a session is flagged when its label disagrees with the vote in more than half of the
    rounds, and the classifier is retrained on the sessions not flagged.  Each round perturbs the features with Gaussian
    jitter of 0.1 SD, the counterpart for window features of the paper's random data augmentation."""

    k, rounds, jitter = 10, 21, 0.1

    def fit(self, X, cond, design, Q, R, subj, X_win=None, win_sess=None):
        d = np.asarray(design, float).copy()
        d[d < 0] = np.nan
        lab = np.isfinite(d)
        idx = np.where(lab)[0]
        Z = StandardScaler().fit_transform(np.asarray(X, float))[idx]
        y = d[idx]
        rng = np.random.default_rng(0)
        wrong = np.zeros(len(idx))
        k = min(self.k, len(idx) - 1)
        for _ in range(self.rounds):
            Zr = Z + self.jitter * rng.standard_normal(Z.shape)
            Zr /= np.linalg.norm(Zr, axis=1, keepdims=True) + 1e-12
            S = Zr @ Zr.T
            np.fill_diagonal(S, -np.inf)
            nn = np.argpartition(-S, k, axis=1)[:, :k]
            frac = y[nn].mean(1)
            vote = np.where(frac > 0.5, 1.0, np.where(frac < 0.5, 0.0, rng.integers(0, 2, len(idx)).astype(float)))
            wrong += vote != y
        flag = np.zeros(len(d), bool)
        flag[idx] = wrong > self.rounds / 2
        keep = lab & ~flag
        for j in (0, 1):  # never remove a class entirely
            if not (keep & (d == j)).any():
                keep |= lab & (d == j)
        self.flag_ = flag
        return self._fit_hard(X, d, keep, X_win, win_sess)


# ============================================================ report-only under the original MultiPhysio-HRC labels
class OriginalReport:
    """Report-only training with the label definitions of the MultiPhysio-HRC study (Bussolan et al., Robotics 2025):
    'reg' regresses the primary score min-max normalised within each training participant; 'three' classifies low /
    medium / high at the participant's mean -/+ half a standard deviation, scored by the expected class.  Same features,
    classifier families and LOSO splits as report-only training."""

    def __init__(self, clf, mode="reg", family="lr", seed=0, C=0.1):
        self.clf, self.mode, self.family, self.seed, self.C = clf, mode, family, seed, C

    def _reg(self):
        from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        if self.family in (None, "lr"):
            return make_pipeline(StandardScaler(), Ridge(alpha=1.0 / (2 * self.C)))
        if self.family == "rf":
            return RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=self.seed, n_jobs=1)
        if self.family == "hgb":
            return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, random_state=self.seed)
        raise ValueError(self.family)

    def fit(self, X, cond, design, Q, R, subj, X_win=None, win_sess=None):
        X, subj = np.asarray(X, float), np.asarray(subj)
        Q = np.asarray(Q, float)
        q = (Q[:, 0] if Q.ndim > 1 else Q).copy()
        y = np.full(len(q), np.nan)
        for s in np.unique(subj):
            m = (subj == s) & np.isfinite(q)
            if not m.any():
                continue
            v = q[m]
            if self.mode == "reg":
                rng = v.max() - v.min()
                y[m] = (v - v.min()) / rng if rng > 0 else 0.5
            else:
                mu, sd = v.mean(), v.std()
                y[m] = np.where(v < mu - sd / 2, 0, np.where(v > mu + sd / 2, 2, 1))
        ok = np.isfinite(y)
        if self.mode == "reg":
            self.m_ = self._reg().fit(X[ok], y[ok])
        else:
            self.m_ = clone(self.clf).fit(X[ok], y[ok].astype(int))
        return self

    def predict_logit(self, X, X_win=None, win_sess=None):
        X = np.asarray(X, float)
        if self.mode == "reg":
            return np.asarray(self.m_.predict(X), float)
        P = self.m_.predict_proba(X)
        return np.asarray(P @ np.asarray(self.m_.classes_, float), float)
