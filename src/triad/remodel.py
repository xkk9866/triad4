"""TRIAD with the participant baseline integrated out (random-effects report view, exact E-step).

The report model of TRIAD is q_ij = alpha_i + beta s_ij + e_ij.  Plugging in a point estimate of alpha_i (fixed
effects) works when every participant answers many questionnaires, but with few reports per participant alpha_i
absorbs them, beta is driven toward zero and the report view stops carrying evidence (an incidental-parameter
problem).  Here alpha_i ~ N(0, tau^2) is integrated out:

    q_i | s_i ~ N(mu + beta s_i, sigma^2 I + tau^2 11^T).

Writing r_j = q_ij - mu and c = tau^2 / (sigma^2 + n_i tau^2), the log-likelihood of participant i is

    (1/sigma^2) sum_j (beta r_j - beta^2/2) s_j  +  (c / 2 sigma^2) (R_i - beta K_i)^2  + const,

with R_i = sum_j r_j and K_i = sum_j s_j.  The sessions of a participant are coupled only through the count K_i of
sessions in the active state, so the exact joint posterior over (s_i1, ..., s_in) is obtained by a dynamic programme
over K (elementary symmetric polynomials of the unary odds), O(n^2) per participant and O(n^3) for all pairwise
moments.  The M-step is exact EM over (s, alpha): alpha_i | s_i is Gaussian, so all expected sufficient statistics
are closed form.  Everything else (efficacy prior, cross-fitted physiological view, report-anchored stopping,
deployment on the posterior) is unchanged from TRIAD.
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit, logsumexp

from .model import TRIAD, _safe_logit, fit_soft


def _log_esp(lw):
    """log elementary symmetric polynomials e_0..e_n of exp(lw) (log-space DP)."""
    n = len(lw)
    E = np.full(n + 1, -np.inf)
    E[0] = 0.0
    for t in range(n):
        new = E.copy()
        new[1:t + 2] = np.logaddexp(E[1:t + 2], E[0:t + 1] + lw[t])
        E = new
    return E


def person_posterior(h, g):
    """Exact posterior of independent binary states with unary log-odds h, coupled through g(K), K = sum s.

    p(s) ∝ exp(sum_j h_j s_j + g(sum_j s_j)).  Returns (P(s_j = 1), E[K], E[K^2], E[s_j K]).
    """
    n = len(h)
    lE = _log_esp(h)
    lpK = lE + g
    lZ = logsumexp(lpK)
    pK = np.exp(lpK - lZ)
    k = np.arange(n + 1)
    EK, EK2 = float(pK @ k), float(pK @ k ** 2)
    m1 = np.zeros(n)
    msK = np.zeros(n)
    for j in range(n):
        lEj = _log_esp(np.delete(h, j))            # e_0..e_{n-1} of the others
        lj = h[j] + lEj + g[1:]                     # P(s_j=1, K=k) for k = 1..n (unnormalised)
        pj = np.exp(lj - lZ)
        m1[j] = pj.sum()
        msK[j] = pj @ k[1:]
    return m1, EK, EK2, msK


class TRIADRE(TRIAD):
    """TRIAD whose report view integrates the participant baseline out (one questionnaire column)."""

    # ------------------------------------------------------------------ report view
    def _init_re(self, gamma, q, sidx):
        a, b, s = self._m_q(gamma, q[:, None], sidx)
        ok = np.isfinite(q)
        has = np.unique(sidx[ok])
        self.mu_ = float(np.mean(a[has, 0]))
        self.beta_re_ = float(b[0])
        self.s2_ = float(s[0] ** 2)
        self.t2_ = float(max(np.var(a[has, 0]), 0.05 * self.s2_))

    def _e_step(self, u, q, sidx):
        """Exact posterior given unary log-odds u (efficacy prior + tempered physiology); returns gamma and moments."""
        gamma = expit(u).astype(float)
        mom = []
        b, s2, t2, mu = self.beta_re_, self.s2_, self.t2_, self.mu_
        for i in np.unique(sidx):
            idx = np.where((sidx == i) & np.isfinite(q))[0]
            if len(idx) == 0:
                continue
            r = q[idx] - mu
            n = len(idx)
            c = t2 / (s2 + n * t2)
            R = r.sum()
            h = u[idx] + (b * r - 0.5 * b * b) / s2
            K = np.arange(n + 1)
            gK = (c / (2 * s2)) * (R - b * K) ** 2
            m1, EK, EK2, msK = person_posterior(h, gK)
            gamma[idx] = m1
            mom.append((idx, r, c, R, m1, EK, EK2, msK))
        return gamma, mom

    def _m_re(self, q, mom):
        """Exact EM update of (mu, beta, sigma^2, tau^2) from the posterior moments of (s, alpha)."""
        b, s2 = self.beta_re_, self.s2_
        rows = []
        Ea2 = []
        for idx, r, c, R, m1, EK, EK2, msK in mom:
            # alpha | s ~ N(c (R - b K), c s2); moments under the current posterior
            Ea = c * (R - b * EK)
            Eaa = c * s2 + c * c * (R * R - 2 * R * b * EK + b * b * EK2)
            Eas = c * (R * m1 - b * msK)
            rows.append((q[idx], m1, np.full(len(idx), Ea), np.full(len(idx), Eaa), Eas))
            Ea2.append(Eaa)
        qq = np.concatenate([x[0] for x in rows]); g = np.concatenate([x[1] for x in rows])
        Ea = np.concatenate([x[2] for x in rows]); Eaa = np.concatenate([x[3] for x in rows])
        Eas = np.concatenate([x[4] for x in rows])
        # normal equations for (mu, beta): E sum (q - mu - alpha - beta s)^2 -> min
        A = np.array([[len(qq), g.sum()], [g.sum(), g.sum()]])
        y = np.array([(qq - Ea).sum(), (qq * g - Eas).sum()])
        mu, beta = np.linalg.solve(A + 1e-9 * np.eye(2), y)
        rr = qq - mu
        s2n = np.mean(rr ** 2 + Eaa + beta ** 2 * g - 2 * rr * Ea - 2 * beta * rr * g + 2 * beta * Eas)
        self.mu_, self.beta_re_ = float(mu), float(beta)
        self.s2_ = float(max(s2n, 1e-6))
        self.t2_ = float(max(np.mean(Ea2), 1e-6))

    # ------------------------------------------------------------------ fit
    def fit(self, X, cond, design, Q, R=None, subj=None, X_win=None, win_sess=None):
        if subj is None:
            subj, R = R, None
        self._Xw = None if X_win is None else np.asarray(X_win, dtype=float)
        self._ws = None if win_sess is None else np.asarray(win_sess)
        X = np.asarray(X, dtype=float); cond = np.asarray(cond); design = np.asarray(design)
        Q = np.asarray(Q, dtype=float)
        q = Q if Q.ndim == 1 else Q[:, 0]
        subj = np.asarray(subj)
        self.subj_index_ = {s: i for i, s in enumerate(np.unique(subj))}
        sidx = np.array([self.subj_index_[s] for s in subj])
        self.n_subj_ = len(self.subj_index_)
        gamma = np.where(design == 1, 0.85, np.where(design == 0, 0.15, 0.5)).astype(float)
        if self.pi_init:
            gamma = np.array([self.pi_init.get(c, g) for c, g in zip(cond, gamma)])
        self.p0_ = {c: float(gamma[cond == c].mean()) for c in np.unique(cond)}
        self.group_ = {c: int(np.round(np.mean(design[cond == c]))) for c in np.unique(cond)}
        Ranchor = np.asarray(R, dtype=float) if R is not None else self._binarise(q, sidx)
        if not np.isfinite(Ranchor).any():
            Ranchor = None
        self._Ranchor = Ranchor
        use_x = self.clf is not None and self.tau > 0
        has_q = np.isfinite(q).sum() >= 5
        self.pi_ = self._m_pi(gamma, cond)
        if has_q:
            self._init_re(gamma, q, sidx)
        self.history_, self.n_x_used_ = [], 0
        it, n_x, with_x, best = 0, 0, False, None
        xterm = np.zeros(len(q))
        while True:
            if not with_x and it >= self.n_iter_cq:
                with_x = use_x
                if not with_x:
                    break
            if with_x and n_x >= self.n_iter_x:
                break
            if with_x:
                xterm = self._x_loglr(X, gamma, subj)
            u = _safe_logit(np.array([self.pi_[c] for c in cond])) + (self.tau * xterm if with_x else 0.0)
            if has_q:
                new_gamma, mom = self._e_step(u, q, sidx)
            else:
                new_gamma, mom = expit(u), []
            delta = np.abs(new_gamma - gamma).mean()
            gamma = new_gamma
            self.pi_ = self._m_pi(gamma, cond)
            if has_q:
                self._m_re(q, mom)
            self.history_.append((with_x, delta))
            it += 1
            if with_x:
                n_x += 1
                if self.anchor is True and Ranchor is not None:
                    eps_now = self._flip_rate(gamma, Ranchor)
                    if best is None or eps_now <= best[0] + self.anchor_tol:
                        best = (min(eps_now, best[0]) if best else eps_now, self._snap(gamma))
                    else:
                        gamma = self._unsnap(best[1])
                        break
            if delta < self.tol:
                if with_x or not use_x:
                    break
                with_x = True
        self.n_iter_, self.n_x_used_ = it, n_x
        self.gamma_, self.cond_, self.design_, self.sidx_ = gamma, cond, design, sidx
        self.beta_, self.sigma_ = np.array([getattr(self, "beta_re_", 0.0)]), np.array([np.sqrt(getattr(self, "s2_", 1.0))])
        if self.clf is not None:
            g_dep = gamma if self.deploy == "soft" else (gamma > 0.5).astype(float)
            self.clf_ = fit_soft(self.clf, self._Xw, g_dep[self._ws]) if self._Xw is not None else fit_soft(self.clf, X, g_dep)
        else:
            self.clf_ = None
        self._Xw = self._ws = None
        self.eps_C_ = self._flip_rate(gamma, np.where(design >= 0, design, np.nan))
        return self

    def _snap(self, gamma):
        return dict(gamma=gamma.copy(), pi=dict(self.pi_), re=(self.mu_, self.beta_re_, self.s2_, self.t2_)
                    if hasattr(self, "mu_") else None)

    def _unsnap(self, sn):
        self.pi_ = dict(sn["pi"])
        if sn["re"] is not None:
            self.mu_, self.beta_re_, self.s2_, self.t2_ = sn["re"]
        return sn["gamma"].copy()
