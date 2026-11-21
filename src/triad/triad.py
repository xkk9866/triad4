"""TRIAD: report-conditional triangulation of design condition, self-report and physiology.

The estimator alternates two operations until the posterior stops moving:

  (1) the detector is fitted, participant-wise cross-fitted, to the current posterior of the *other* participants, and
      its out-of-fold log-odds d_ij become the physiological evidence of session ij;
  (2) the report-conditional likelihood (latent.ReportLikelihood) is maximised over the condition intercepts b_c, the
      report parameters (beta, sigma, mu, tau) and the evidence weight eta, and the posterior of every session is
      recomputed with the state and the person baseline integrated out.

Nothing in the loop is a threshold: how much physiology may move the posterior is the fitted eta, and there is no
sweep to reject.  With a neural detector the same two operations are taken as gradient steps (triad.net.TriadNet).
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit
from sklearn.model_selection import GroupKFold

from .latent import ReportLikelihood
from .model import _ScaledLR, _predict_logit, _safe_logit, attenuation, fit_soft, pool

P_STRESS, P_CALM = 0.85, 0.15  # prior mean efficacy of a designed stressor / a designed calm condition


def design_prior(design, cond):
    """Prior mean efficacy per condition from the design intent (1 stressor, 0 calm, -1 none -> NaN = flat prior)."""
    conds = list(np.unique(cond))
    p0 = np.full(len(conds), np.nan)
    for k, c in enumerate(conds):
        d = np.asarray(design)[np.asarray(cond) == c]
        if (d >= 0).all():
            m = float(np.mean(d == 1))
            p0[k] = P_CALM + (P_STRESS - P_CALM) * m
    return conds, p0


def crossfit_logodds(clf, X, gamma, groups, cond=None, n_folds=5, win_sess=None, n_sess=None, cross_fit=True, loco=True):
    """Out-of-sample physiological evidence of every session: the log-likelihood ratio  logit f(x) - logit(prior).

    Double cross-fitting.  Session ij is scored by a detector that was fitted without participant i (grouped K-fold)
    and, if `loco`, without any session of condition c_ij.  The first exclusion keeps a detector from confirming the
    labels of the people it was trained on; the second keeps it from handing back, as if it were evidence, the average
    posterior of a condition it has learned to recognise.  What remains is what physiology says about a session judged
    only by what the state looks like in other people doing other tasks.  The prior subtracted is the mean posterior
    of the sessions the detector was fitted on, so a detector that has seen a single class is silent (ratio 0).
    X are session features, or window features with `win_sess` mapping windows to sessions (pooled back by the mean).
    """
    gamma = np.asarray(gamma, dtype=float)
    groups = np.asarray(groups)
    n = len(gamma)
    if win_sess is None:
        ws = np.arange(n)
    else:
        ws = np.asarray(win_sess)
    gw = gamma[ws]
    if not cross_fit:
        lg = _predict_logit(fit_soft(clf, X, gw), X)
        out = pool(lg, ws, n) - _safe_logit(gamma.mean())
        return np.where(np.isfinite(out), out, 0.0)
    subs = np.unique(groups)
    gkf = GroupKFold(n_splits=min(n_folds, len(subs)))
    fold = np.zeros(n, dtype=int)
    for f, (_, te) in enumerate(gkf.split(np.zeros(n), None, groups)):
        fold[te] = f
    cgrp = np.asarray(cond) if (loco and cond is not None) else np.zeros(n, dtype=int)
    out = np.zeros(n)
    for c in np.unique(cgrp):
        for f in np.unique(fold):
            te = (fold == f) & (cgrp == c)
            tr = (fold != f) & ((cgrp != c) if (loco and cond is not None and len(np.unique(cgrp)) > 1) else True)
            if not te.any() or tr.sum() < 4:
                continue
            m = fit_soft(clf, X[tr[ws]], gw[tr[ws]])
            lg = _predict_logit(m, X[te[ws]])
            idx = np.where(te)[0]
            pos = np.searchsorted(idx, ws[te[ws]])
            sess_lg = pool(lg, pos, len(idx))
            out[idx] = np.where(np.isfinite(sess_lg), sess_lg - _safe_logit(gamma[tr].mean()), 0.0)
    return out


class Triad:
    """Parameters
    ----------
    clf : deployment classifier prototype (sklearn, accepts sample_weight); None = no detector is trained.
    x_model : detector used for the physiological evidence inside the loop ("auto" = standardised logistic
        regression; None = same family as clf).
    a : strength of the design-intent prior on the manipulation efficacy, in pseudo-sessions.
    use_x / use_c / use_q : ablation switches for the three views.
    learn_eta : learn the evidence weight from the reports (True) or fix it at eta0.
    """

    def __init__(self, clf=None, x_model="auto", n_folds=5, a=20.0, max_sweeps=12, tol=2e-3, use_x=True, use_c=True,
                 use_q=True, learn_eta=True, eta0=1.0, cross_fit=True, loco=False, subject_baseline=True, deploy="soft",
                 grid=96, random_state=0, verbose=False, exact_two_visits=True):
        self.clf, self.n_folds, self.a, self.loco = clf, n_folds, a, loco
        self.x_model = _ScaledLR() if x_model == "auto" else x_model
        self.max_sweeps, self.tol = max_sweeps, tol
        self.use_x, self.use_c, self.use_q = use_x, use_c, use_q
        self.learn_eta, self.eta0, self.cross_fit = learn_eta, eta0, cross_fit
        self.subject_baseline, self.deploy, self.grid = subject_baseline, deploy, grid
        self.random_state, self.verbose = random_state, verbose
        self.exact_two_visits = exact_two_visits

    # ------------------------------------------------------------------ fit
    def fit(self, X, cond, design, Q, R=None, subj=None, X_win=None, win_sess=None):
        if subj is None:
            subj, R = R, None
        X = np.asarray(X, dtype=float)
        cond, design, subj = np.asarray(cond), np.asarray(design), np.asarray(subj)
        Q = np.asarray(Q, dtype=float)
        q = Q[:, 0] if Q.ndim == 2 else Q
        if not self.use_q:
            q = np.full(len(q), np.nan)
        n = len(cond)
        conds, p0 = design_prior(design, cond)
        cidx = np.array([conds.index(c) for c in cond])
        subs = list(np.unique(subj))
        sidx = np.array([subs.index(s) for s in subj])
        self.conds_, self.p0_ = conds, p0
        if not np.isfinite(q).any():  # no report at all: the model reduces to the design prior
            self.rl_ = None
            gamma = np.where(np.isfinite(p0[cidx]), p0[cidx], 0.5)
            self.eta_, self.beta_, self.sigma_ = 0.0, np.nan, np.nan
            self.pi_ = {c: float(gamma[cidx == k].mean()) for k, c in enumerate(conds)}
            self.n_x_used_, self.history_ = 0, []
        else:
            rl = ReportLikelihood(p0, a=self.a, grid=self.grid, learn_eta=self.learn_eta, eta0=self.eta0,
                                  shared_baseline=not self.subject_baseline, use_cond=self.use_c,
                                  exact_two_visits=self.exact_two_visits)
            rl.fit(cidx, q, sidx, d=None)
            gamma = rl.posterior(None)["gamma"]
            self.gamma_cq_ = gamma.copy()
            self.history_ = [dict(sweep=0, eta=0.0, loglik=rl.loglik_, delta=np.nan)]
            d = None
            n_x = 0
            clf_x = self.x_model if self.x_model is not None else self.clf
            if self.use_x and clf_x is not None:
                for it in range(self.max_sweeps):
                    if X_win is not None:
                        d = crossfit_logodds(clf_x, np.asarray(X_win, float), gamma, subj, cond, self.n_folds,
                                             win_sess=np.asarray(win_sess), n_sess=n, cross_fit=self.cross_fit, loco=self.loco)
                    else:
                        d = crossfit_logodds(clf_x, X, gamma, subj, cond, self.n_folds, cross_fit=self.cross_fit, loco=self.loco)
                    rl.fit(cidx, q, sidx, d=d)
                    new = rl.posterior(d)["gamma"]
                    delta = float(np.abs(new - gamma).mean())
                    gamma = new
                    n_x += 1
                    self.history_.append(dict(sweep=it + 1, eta=rl.eta_, loglik=rl.loglik_, delta=delta))
                    if self.verbose:
                        print(f"  sweep {it + 1:2d} eta={rl.eta_:.3f} loglik={rl.loglik_:.2f} delta={delta:.5f}")
                    if delta < self.tol:
                        break
            self.rl_, self.d_ = rl, d
            self.eta_ = rl.eta_ if d is not None else 0.0
            self.beta_, self.sigma_ = rl.beta_, rl.sigma_
            self.n_x_used_ = n_x
            post = rl.posterior(d)
            self.rho_ = post["rho"]
            self.alpha_ = post["alpha"]
            self.pi_ = {c: float(gamma[cidx == k].mean()) for k, c in enumerate(conds)}
        self.gamma_ = gamma
        self.n_iter_ = len(self.history_)
        self.cond_, self.design_, self.sidx_ = cond, design, sidx
        # deployed detector: the posterior projected on functions of physiology alone
        if self.clf is not None:
            g_dep = gamma if self.deploy == "soft" else (gamma > 0.5).astype(float)
            if X_win is not None:
                self.clf_ = fit_soft(self.clf, np.asarray(X_win, float), g_dep[np.asarray(win_sess)])
            else:
                self.clf_ = fit_soft(self.clf, X, g_dep)
        else:
            self.clf_ = None
        self.eps_C_ = self._flip_rate(gamma, np.where(design >= 0, design, np.nan))
        return self

    # ------------------------------------------------------------------ by-products
    @staticmethod
    def _flip_rate(gamma, lab):
        lab = np.asarray(lab, dtype=float)
        ok = np.isfinite(lab)
        if ok.sum() == 0:
            return np.nan
        g, l = gamma[ok], lab[ok]
        return float((g * (l == 0) + (1 - g) * (l == 1)).mean())

    def report_flip_rate(self, R):
        return self._flip_rate(self.gamma_, np.asarray(R, dtype=float))

    def label_noise(self, lab):
        return self.label_noise_from(self.gamma_, lab)

    @staticmethod
    def label_noise_from(gamma, lab):
        lab = np.asarray(lab, dtype=float)
        ok = np.isfinite(lab)
        g, l = gamma[ok], lab[ok]
        p, r1 = float(g.mean()), float(l.mean())
        e1 = float((g * (l == 0)).sum() / max(g.sum(), 1e-9))
        e0 = float(((1 - g) * (l == 1)).sum() / max((1 - g).sum(), 1e-9))
        kappa = attenuation(p, e0, e1)
        return dict(p=p, r1=r1, e0=e0, e1=e1, eps=float((g * (l == 0) + (1 - g) * (l == 1)).mean()), kappa=kappa,
                    ceiling=0.5 + 0.5 * kappa, n=int(ok.sum()))

    def physiology_implied_efficacy(self):
        """Efficacy each condition would have if physiology were a valid measurement on its own (exclusion restriction):
        the mixture proportion pi solving  mean_j sigma(logit pi + d_j) = pi  within the condition.  The gap between
        this and the report-fitted efficacy is a per-condition diagnostic of a direct effect of the condition on one
        of the two measurements (task-specific physiology, or a demand characteristic in the report)."""
        if getattr(self, "d_", None) is None:
            return {}
        out = {}
        for c in self.conds_:
            dj = self.d_[self.cond_ == c]
            lo, hi = 1e-4, 1 - 1e-4
            f = lambda p: float(expit(_safe_logit(p) + dj).mean() - p)
            if f(lo) <= 0:
                out[c] = lo
                continue
            if f(hi) >= 0:
                out[c] = hi
                continue
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
            out[c] = 0.5 * (lo + hi)
        return out

    # ------------------------------------------------------------------ prediction
    def predict_proba(self, X):
        return self.clf_.predict_proba(np.asarray(X, dtype=float))[:, 1]

    def predict_logit(self, X, X_win=None, win_sess=None):
        if X_win is None:
            return _predict_logit(self.clf_, np.asarray(X, dtype=float))
        return pool(_predict_logit(self.clf_, np.asarray(X_win, dtype=float)), np.asarray(win_sess), len(X))

    def predict_logit_windows(self, X_win):
        return _predict_logit(self.clf_, np.asarray(X_win, dtype=float))
