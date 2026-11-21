"""Report-conditional latent-state likelihood shared by every TRIAD variant.

For participant i and session j the model is

    s_ij | c_ij, x_ij   ~ Bernoulli(rho_ij),   logit rho_ij = b_{c_ij} + eta * d_ij          (state prior)
    q_ij | s_ij, alpha_i ~ N(alpha_i + beta * s_ij, sigma^2)                                 (report)
    alpha_i             ~ N(mu, tau^2)                                                       (person baseline)

where d_ij is the *out-of-sample* log-odds that a physiological detector assigns to session ij (absent, d = 0).
The condition enters only through the intercept b_c (an instrument: it moves the prior of the state), physiology only
through the slope eta (a measurement whose weight is learned), and the report is the only quantity that is scored.
Both latent quantities are integrated out exactly -- the binary state by a two-term sum, the person baseline by
quadrature on a per-participant grid -- so the fit maximises the marginal likelihood

    L(b, eta, beta, sigma, mu, tau) = sum_i log  int N(alpha; mu, tau^2) prod_j [ rho_ij f1_ij(alpha) + (1 - rho_ij) f0_ij(alpha) ] d alpha
                                      + sum_c log Beta(pi_c ; a p0_c, a (1 - p0_c)),        pi_c = mean_{j in c} rho_ij.

Three properties follow from the form of rho (Propositions 4.5-4.6 of the paper):
  * eta is identified by the report: it is 1 when d is the calibrated log-likelihood ratio of a valid measurement and 0
    when d is independent of the report given the condition, so physiology is heard exactly as loudly as it predicts
    what participants say;
  * a condition-specific additive shift of d (movement, posture, a task-specific response) is absorbed by b_c and leaves
    the posterior unchanged;
  * the efficacy pi_c of a condition is fitted to the reports of that condition; physiology can only redistribute
    posterior mass between sessions *within* a condition.
"""
from __future__ import annotations

import numpy as np
from .two_visit import TwoVisitLikelihood
import torch

_DT = torch.float64


def _t(x):
    return torch.as_tensor(np.asarray(x), dtype=_DT)


class ReportLikelihood:
    """Marginal likelihood of person-anchored reports under a design- and physiology-informed state prior.

    Parameters
    ----------
    p0 : array [K]  prior mean of the manipulation efficacy of each condition (design intent); NaN = no intent (flat).
    a  : prior strength in pseudo-sessions (0 disables the prior).
    grid : number of quadrature points for the person baseline.
    learn_eta : if False the physiological slope is fixed at `eta0` (0 = design-and-report model, 1 = full fusion).
    """

    def __init__(self, p0, a=20.0, grid=96, learn_eta=True, eta0=0.0, shared_baseline=False, use_cond=True,
                 max_iter=300, tol=1e-9, exact_two_visits=True):
        self.p0 = np.asarray(p0, dtype=float)
        self.a, self.grid, self.learn_eta, self.eta0 = float(a), int(grid), learn_eta, float(eta0)
        self.shared_baseline, self.use_cond = shared_baseline, use_cond
        self.max_iter, self.tol = max_iter, tol
        self.theta_ = None
        self.exact_two_visits = exact_two_visits
        self._two_visit = None

    # ------------------------------------------------------------------ data-dependent constants
    def _prepare(self, cond, q, subj):
        cond, subj = np.asarray(cond, dtype=int), np.asarray(subj, dtype=int)
        q = np.asarray(q, dtype=float)
        ok = np.isfinite(q)
        n_subj = int(subj.max()) + 1
        K = len(self.p0)
        # pooled within-person spread of the report: sets the quadrature margins and the initial scales
        dev = []
        qmin, qmax = np.full(n_subj, np.nan), np.full(n_subj, np.nan)
        for s in range(n_subj):
            m = (subj == s) & ok
            if m.any():
                qmin[s], qmax[s] = q[m].min(), q[m].max()
                dev.append(q[m] - q[m].mean())
        dev = np.concatenate(dev) if dev else np.zeros(1)
        s_w = float(max(dev.std(), 1e-3 * (np.nanstd(q[ok]) + 1e-9), 1e-6))
        gmu = float(np.nanmean(q[ok]))
        pm = np.array([q[(subj == s) & ok].mean() if ((subj == s) & ok).any() else gmu for s in range(n_subj)])
        s_b = float(max(pm.std(), 0.25 * s_w))
        # per-participant grid for alpha_i: wide enough to hold both mixture components of every session
        lo = np.where(np.isfinite(qmin), qmin, gmu) - 4.0 * s_w
        hi = np.where(np.isfinite(qmax), qmax, gmu) + 3.0 * s_w
        u = np.linspace(0.0, 1.0, self.grid)
        A = lo[:, None] + (hi - lo)[:, None] * u[None, :]  # [n_subj, G]
        w = np.full(self.grid, 1.0)
        w[0] = w[-1] = 0.5  # trapezoid
        logw = np.log(w)[None, :] + np.log((hi - lo) / (self.grid - 1))[:, None]
        self._c = dict(cond=torch.as_tensor(cond), subj=torch.as_tensor(subj), q=_t(np.where(ok, q, 0.0)),
                       ok=torch.as_tensor(ok), A=_t(A), logw=_t(logw), n_subj=n_subj, K=K, s_w=s_w, s_b=s_b, gmu=gmu)
        # one-hot condition membership for the per-condition average of rho (the efficacy)
        M = np.zeros((K, len(cond)))
        M[cond, np.arange(len(cond))] = 1.0
        cnt = M.sum(1, keepdims=True)
        self._c["M"] = _t(M / np.maximum(cnt, 1.0))
        self._c["has"] = torch.as_tensor(cnt[:, 0] > 0)
        self._c["p0"] = _t(np.where(np.isfinite(self.p0), self.p0, 0.5))
        self._c["intent"] = torch.as_tensor(np.isfinite(self.p0))

    def _init_theta(self):
        c = self._c
        p0 = np.clip(np.where(np.isfinite(self.p0), self.p0, 0.5), 0.02, 0.98)
        th = dict(b=_t(np.log(p0 / (1 - p0))), eta_raw=_t(-1.0), log_beta=_t(np.log(c["s_w"])),
                  log_sigma=_t(np.log(c["s_w"])), mu=_t(c["gmu"] - 0.5 * c["s_w"]), log_tau=_t(np.log(c["s_b"])))
        return {k: v.clone().requires_grad_(True) for k, v in th.items()}

    # ------------------------------------------------------------------ likelihood
    def _eta(self, th):
        if not self.learn_eta:
            return _t(self.eta0)
        return torch.sigmoid(th["eta_raw"])

    def _rho_logit(self, th, d):
        c = self._c
        b = th["b"][c["cond"]] if self.use_cond else th["b"].mean().expand(len(c["cond"]))
        return b if d is None else b + self._eta(th) * d

    def _session_terms(self, th, d):
        """log f1, log f0 on the grid [n, G] and log rho, log(1 - rho) [n]."""
        c = self._c
        beta, sigma = th["log_beta"].exp(), th["log_sigma"].exp()
        rl = self._rho_logit(th, d)
        lr, l1r = torch.nn.functional.logsigmoid(rl), torch.nn.functional.logsigmoid(-rl)
        A = c["A"][c["subj"]]  # [n, G]
        if self.shared_baseline:
            A = th["mu"].expand_as(A)
        z0 = (c["q"][:, None] - A) / sigma
        z1 = z0 - beta / sigma
        const = -sigma.log() - 0.5 * np.log(2 * np.pi)
        lf0, lf1 = -0.5 * z0 ** 2 + const, -0.5 * z1 ** 2 + const
        return lf1, lf0, lr, l1r, rl

    def _loglik(self, th, d):
        c = self._c
        lf1, lf0, lr, l1r, rl = self._session_terms(th, d)
        ll = torch.logaddexp(lr[:, None] + lf1, l1r[:, None] + lf0)  # [n, G]
        ll = torch.where(c["ok"][:, None], ll, torch.zeros_like(ll))
        S = torch.zeros((c["n_subj"], self.grid), dtype=_DT).index_add_(0, c["subj"], ll)
        if self.shared_baseline:
            per = S[:, 0]
        else:
            tau = th["log_tau"].exp()
            lp = -0.5 * ((c["A"] - th["mu"]) / tau) ** 2 - tau.log() - 0.5 * np.log(2 * np.pi)
            per = torch.logsumexp(S + lp + c["logw"], dim=1)
        pi = c["M"] @ torch.sigmoid(rl)
        prior = torch.zeros((), dtype=_DT)
        if self.a > 0 and self.use_cond:
            # the experimenter's intent counts as `a` pseudo-sessions whose state is 1 with probability p0_c; it is a
            # prior on the instrument (the efficacy before any physiological evidence), so evidence that agrees with
            # the reports can overrule it at no cost
            lb = self.a * (c["p0"] * torch.nn.functional.logsigmoid(th["b"]) + (1 - c["p0"]) * torch.nn.functional.logsigmoid(-th["b"]))
            prior = lb[c["has"] & c["intent"]].sum()
        return per.sum(), prior, pi

    # ------------------------------------------------------------------ fit / posterior
    def fit(self, cond, q, subj, d=None, warm=True):
        """cond [n] int in 0..K-1, q [n] (NaN = no report), subj [n] int in 0..N-1, d [n] physiological log-odds or None."""
        if self.exact_two_visits and self.use_cond and not self.shared_baseline:
            pairs = TwoVisitLikelihood.row_pairs(subj, q)
            if pairs is not None:
                previous = self._two_visit
                model = TwoVisitLikelihood(pairs, cond, q, self.p0, self.a, self.eta0, self.learn_eta)
                initial = model.initial()
                if warm and previous is not None:
                    initial = previous.theta.copy()
                    ratio = previous.scale/model.scale
                    initial[-5] = (initial[-5]*previous.scale + previous.origin-model.origin)/model.scale
                    initial[-4] *= ratio
                    initial[-3] += np.log(ratio)
                    initial[-2] *= ratio**2
                self.loglik_, self.logprior_ = model.fit(d, initial, self.max_iter, self.tol)
                self._two_visit = model
                self.b_ = model.theta[:-5].copy()
                mu,beta,log_sigma,person_variance,eta = model.theta[-5:]
                self.mu_ = float(mu*model.scale+model.origin)
                self.beta_ = float(beta*model.scale)
                self.sigma_ = float(np.exp(log_sigma)*model.scale)
                self.tau_ = float(np.sqrt(person_variance)*model.scale)
                self.eta_ = float(eta) if d is not None else 0.
                rho = model.posterior(d,False)['rho']
                index = np.asarray(cond,dtype=int)
                count = np.bincount(index,minlength=len(self.p0))
                self.pi_ = np.bincount(index,weights=rho,minlength=len(count))/np.maximum(1,count)
                # Preserve the conventional optimizer-state representation in original report units.
                tiny = np.finfo(float).tiny
                safe_eta = np.clip(eta,1e-15,1-1e-15)
                self.theta_ = dict(b=_t(self.b_),eta_raw=_t(np.log(safe_eta/(1-safe_eta))),
                                   log_beta=_t(np.log(max(self.beta_,tiny))),log_sigma=_t(np.log(self.sigma_)),
                                   mu=_t(self.mu_),log_tau=_t(np.log(max(self.tau_,tiny))))
                return self
        if self._two_visit is not None:
            self._two_visit, self.theta_ = None, None
        self._prepare(cond, q, subj)
        th = self._init_theta() if (self.theta_ is None or not warm) else {k: v.clone().requires_grad_(True) for k, v in self.theta_.items()}
        dd = None if d is None else _t(d)
        names = ["b", "log_beta", "log_sigma", "mu", "log_tau"] + (["eta_raw"] if (self.learn_eta and dd is not None) else [])
        params = [th[k] for k in names]
        opt = torch.optim.LBFGS(params, lr=1.0, max_iter=self.max_iter, tolerance_grad=1e-7, tolerance_change=self.tol,
                                history_size=30, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            ll, prior, _ = self._loglik(th, dd)
            loss = -(ll + prior)
            loss.backward()
            return loss

        opt.step(closure)
        self.theta_ = {k: v.detach().clone() for k, v in th.items()}
        with torch.no_grad():
            ll, prior, pi = self._loglik(self.theta_, dd)
        self.loglik_, self.logprior_ = float(ll), float(prior)
        self.pi_ = pi.numpy().copy()
        self.eta_ = float(self._eta(self.theta_)) if dd is not None else 0.0
        self.beta_, self.sigma_ = float(self.theta_["log_beta"].exp()), float(self.theta_["log_sigma"].exp())
        self.mu_, self.tau_ = float(self.theta_["mu"]), float(self.theta_["log_tau"].exp())
        self.b_ = self.theta_["b"].numpy().copy()
        return self

    @torch.no_grad()
    def posterior(self, d=None, use_report=True):
        """gamma_ij = P(s_ij = 1 | all reports of participant i, conditions, physiology), the person baseline integrated out.

        Returns dict(gamma, rho, alpha) with rho the prior of the state given condition (and physiology) and alpha the
        posterior mean of each participant's baseline."""
        if self._two_visit is not None:
            return self._two_visit.posterior(d,use_report)
        c, th = self._c, self.theta_
        dd = None if d is None else _t(d)
        lf1, lf0, lr, l1r, rl = self._session_terms(th, dd)
        rho = torch.sigmoid(rl)
        if not use_report:
            return dict(gamma=rho.numpy(), rho=rho.numpy(), alpha=None)
        l1, l0 = lr[:, None] + lf1, l1r[:, None] + lf0
        ll = torch.logaddexp(l1, l0)
        okm = c["ok"][:, None]
        ll = torch.where(okm, ll, torch.zeros_like(ll))
        S = torch.zeros((c["n_subj"], self.grid), dtype=_DT).index_add_(0, c["subj"], ll)
        if self.shared_baseline:
            logpost = torch.zeros_like(S)
            wpost = torch.full_like(S, 1.0 / self.grid)
        else:
            tau = th["log_tau"].exp()
            lp = -0.5 * ((c["A"] - th["mu"]) / tau) ** 2 - tau.log()
            logpost = S + lp + c["logw"]
            wpost = torch.softmax(logpost, dim=1)  # [n_subj, G] posterior of alpha_i on the grid
        g_grid = torch.where(okm, torch.exp(l1 - torch.logaddexp(l1, l0)), rho[:, None].expand_as(l1))
        gamma = (wpost[c["subj"]] * g_grid).sum(1)
        alpha = (wpost * c["A"]).sum(1)
        return dict(gamma=gamma.numpy(), rho=rho.numpy(), alpha=alpha.numpy())

    @torch.no_grad()
    def report_loglik(self, d=None):
        """Marginal log-likelihood of the reports (without the efficacy prior) at the fitted parameters."""
        if self._two_visit is not None:
            return self._two_visit.data_loglik(d)
        ll, _, _ = self._loglik(self.theta_, None if d is None else _t(d))
        return float(ll)
