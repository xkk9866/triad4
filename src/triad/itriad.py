"""TRIAD with an instrument-marginalised, report-calibrated detector (the estimator of the revised paper).

Posterior.  The latent-state posterior is the report-constrained EM of the first submission (triad.model.TRIAD):
the condition is an instrument with efficacy pi_c, the report a person-anchored measurement, physiology a cross-fitted
view whose sweeps are accepted under the report-validity constraint.

Detector.  The first submission deployed a single classifier fitted to that posterior.  A single physiological score
has to map every condition to its efficacy through one direction of the feature space, and it cannot tell physiology
that differs between tasks (movement, posture, speech) from physiology that differs between states within a task.
The revised detector is the posterior predictive of a model in which physiology may depend on the condition directly,

    x | c, S ~ p(x | c, S),            P(S=1 | x) = sum_c p(c | x) P(S=1 | x, c),

and is parameterised by two heads that read the same physiological input,

    P(S=1 | x, c) = sigmoid( logit pi_c + eta * (f(x) - m_c) ),

with a condition head p(c | x), a state head f fitted to the posterior, the training mean m_c of f in condition c and
the efficacy pi_c estimated by the latent model.  Physiology says which condition a recording resembles; the
triangulated efficacy says how often that condition produced the state; the state head says where the recording lies
within its condition.

Calibration.  The weight eta of the within-condition term is not a tuning constant.  It maximises the marginal
likelihood of the reports given the condition and the cross-fitted, within-condition-centred state score,

    eta_hat = argmax_eta  sum_ij log[ rho_ij N(q_ij; alpha_i + beta, sigma^2) + (1 - rho_ij) N(q_ij; alpha_i, sigma^2) ],
    rho_ij  = sigmoid(logit pi_c + eta * e_ij),     e_ij = f_oof(x_ij) - mean_{c_ij}(f_oof),

with the report parameters of the latent model.  If the report and physiology are conditionally independent given the
state within a condition (A2), a calibrated log-likelihood ratio has population optimum eta = 1, and a score that is
independent of the state and the report within conditions has optimum eta = 0.  eta_hat is also a diagnostic: it says
how much of what the wearable measures within a task the participants' reports corroborate.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from .model import TRIAD, _ScaledLR, _predict_logit, _safe_logit, fit_soft, pool


# ============================================================================ physiological heads
class ConditionHead:
    """p(c | x) factorised through the design intent: p(c | x) = p(g_c | x) p(c | x, g_c).

    The intent head p(g | x) is the condition-only classifier of the baselines, fitted to the same sessions: the
    standardised L2 logistic regression with the same C, or the baseline's own classifier when intent_model is given
    (tree families); the within-intent head is a multinomial logistic regression over the conditions sharing an intent.  When every condition of an intent has the same efficacy, the instrument-
    marginalised detector is a monotone function of the intent head, i.e. it ranks sessions exactly as condition-only
    training does; conditions of different efficacy within an intent are separated by the within-intent head.
    nested=False gives a single multinomial over all conditions (ablation)."""

    def __init__(self, C=0.1, nested=True, intent_model=None):
        self.C, self.nested, self.intent_model = C, nested, intent_model

    def fit(self, X, cond, group):
        cond, group = np.asarray(cond), np.asarray(group)
        self.sc_ = StandardScaler().fit(X)
        Z = self.sc_.transform(X)
        self.classes_ = list(np.unique(cond))
        if not self.nested:
            self.flat_ = LogisticRegression(C=self.C, max_iter=5000).fit(Z, cond)
            return self
        self.groups_ = list(np.unique(group))
        stated = group >= 0
        # intent tree: (i) a condition without stated intent vs. one with, (ii) among stated intents, stressor vs.
        # calm -- fitted to exactly the sessions and labels of the condition-only baseline
        self.none_ = (LogisticRegression(C=self.C, max_iter=5000).fit(Z, (~stated).astype(int))
                      if (~stated).any() and stated.any() else None)
        sg = list(np.unique(group[stated]))
        self.raw_top_ = self.intent_model is not None
        self.top_ = None
        if len(sg) > 1:
            self.top_ = (clone(self.intent_model).fit(np.asarray(X)[stated], group[stated]) if self.raw_top_ else
                         LogisticRegression(C=self.C, max_iter=5000).fit(Z[stated], group[stated]))
        self.stated_groups_ = sg
        self.within_ = {}
        for g in self.groups_:
            m = group == g
            cs = list(np.unique(cond[m]))
            self.within_[g] = (cs, LogisticRegression(C=self.C, max_iter=5000).fit(Z[m], cond[m]) if len(cs) > 1 else None)
        return self

    def predict_proba(self, X):
        Z = self.sc_.transform(X)
        if not self.nested:
            return self.flat_.predict_proba(Z)
        out = np.zeros((len(X), len(self.classes_)))
        p_none = self.none_.predict_proba(Z)[:, 1] if self.none_ is not None else np.zeros(len(X))
        if -1 in self.groups_ and not self.stated_groups_:
            p_none = np.ones(len(X))
        top = (self.top_.predict_proba(np.asarray(X) if self.raw_top_ else Z) if self.top_ is not None
               else np.ones((len(X), 1)))
        tcls = list(self.top_.classes_) if self.top_ is not None else self.stated_groups_
        for g in self.groups_:
            pg = p_none if g < 0 else (1 - p_none) * top[:, tcls.index(g)]
            cs, m = self.within_[g]
            pw = m.predict_proba(Z) if m is not None else np.ones((len(X), 1))
            wcls = list(m.classes_) if m is not None else cs
            for c in cs:
                out[:, self.classes_.index(c)] = pg * pw[:, wcls.index(c)]
        return out


class LinearPhysiology:
    """Condition head (ConditionHead) and a state head fitted to soft labels (standardised L2 logistic regression),
    both with the C of the logistic baselines."""

    def __init__(self, C=0.1, nested=True):
        self.C, self.nested = C, nested

    def _state_model(self):
        return _ScaledLR(self.C)

    def _intent_model(self):
        return None

    def fit(self, X, cond, gamma, fit_task=True, group=None):
        self.state_ = fit_soft(self._state_model(), X, gamma)
        if fit_task:
            g = np.zeros(len(cond), int) if group is None else group
            self.task_ = ConditionHead(self.C, self.nested, self._intent_model()).fit(X, cond, g)
            self.classes_ = self.task_.classes_
        return self

    def state_logit(self, X):
        return _predict_logit(self.state_, X)

    def task_proba(self, X, classes):
        P = self.task_.predict_proba(X)
        out = np.zeros((len(X), len(classes)))
        for k, c in enumerate(classes):
            if c in self.classes_:
                out[:, k] = P[:, self.classes_.index(c)]
        return out / np.maximum(out.sum(1, keepdims=True), 1e-12)


class FamilyPhysiology(LinearPhysiology):
    """State head and stressor-versus-calm head from a classifier family (tree ensembles with the hyper-parameters of
    the corresponding baseline; the latter is that family's condition-only classifier).  The no-intent and
    within-intent heads stay logistic, because they separate conditions with a few dozen sessions each, for which
    trees do not give calibrated probabilities."""

    def __init__(self, proto, C=0.1, nested=True):
        self.proto, self.C, self.nested = proto, C, nested

    def _state_model(self):
        return self.proto

    def _intent_model(self):
        return clone(self.proto)


# ============================================================================ estimator
class InstrumentTriad(TRIAD):
    """TRIAD posterior + instrument-marginalised, report-calibrated detector.

    phys      factory of an unfitted physiological component (fit(X, cond, gamma, fit_task), state_logit, task_proba)
    marginal  False: deploy the state head alone, i.e. the first-submission detector (ablation)
    calibrate False: eta = 1 (ablation);  eta0: fixed eta instead of the calibrated one (eta0 = 0: no state head)
    em_kw     options of the latent-state EM (tau, anchor, use_c, use_q, subject_baseline, cross_fit, pi_prior, ...)
    """

    def __init__(self, phys=None, marginal=True, calibrate=True, eta0=None, eta_max=3.0, n_folds=5, random_state=0,
                 head="nested", **em_kw):
        self.phys = phys if phys is not None else (lambda: LinearPhysiology(0.1))
        self.marginal, self.calibrate, self.eta0, self.eta_max = marginal, calibrate, eta0, eta_max
        self.head = head
        self.n_folds, self.random_state, self.em_kw = n_folds, random_state, em_kw

    # -------------------------------------------------------------- physiological components
    def _fit_comp(self, X, cond, gamma, rows, fit_task=True, nested=None):
        comp = self.phys()
        if nested is not None:
            comp.nested = nested
        grp = self._group
        if self._Xw is None:
            comp.fit(X[rows], cond[rows], gamma[rows], fit_task=fit_task, group=grp[rows])
        else:
            wm = rows[self._ws]
            comp.fit(self._Xw[wm], cond[self._ws][wm], gamma[self._ws][wm], fit_task=fit_task, group=grp[self._ws][wm])
        return comp

    def _state_sessions(self, comp, X, rows):
        if self._Xw is None:
            return comp.state_logit(X[rows])
        idx = np.where(rows)[0]
        wm = rows[self._ws]
        pos = np.searchsorted(idx, self._ws[wm])
        return pool(comp.state_logit(self._Xw[wm]), pos, len(idx))

    def within_evidence(self, X, cond, gamma, groups):
        """Cross-fitted state score of every session (participant-grouped folds), centred within its condition.
        The condition means of the cross-fitted score are kept (self.f_means_): the deployed detector centres new
        sessions by them, i.e. on the scale on which eta was calibrated (an in-sample mean of a flexible state head
        would be on a more extreme scale than any out-of-sample score)."""
        n = len(gamma)
        f = np.full(n, np.nan)
        gkf = GroupKFold(n_splits=min(self.n_folds, len(np.unique(groups))))
        for tr, te in gkf.split(np.zeros(n), None, groups):
            mtr, mte = np.zeros(n, bool), np.zeros(n, bool)
            mtr[tr], mte[te] = True, True
            f[te] = self._state_sessions(self._fit_comp(X, cond, gamma, mtr, False), X, mte)
        e = np.zeros(n)
        self.f_means_ = {}
        for c in np.unique(cond):
            mc = (cond == c) & np.isfinite(f)
            if mc.any():
                self.f_means_[c] = float(f[mc].mean())
                e[mc] = f[mc] - self.f_means_[c]
        return e

    def report_eta(self, ell, e, Q, sidx):
        """argmax_eta of the marginal likelihood of the first report column (latent-model report parameters)."""
        q = Q[:, 0]
        ok = np.isfinite(q)
        if not hasattr(self.em_, "alpha_") or ok.sum() < 5:
            return 0.0
        a, b, s = self.em_.alpha_[sidx[ok], 0], float(np.ravel(self.em_.beta_)[0]), float(np.ravel(self.em_.sigma_)[0])
        l1 = -0.5 * ((q[ok] - a - b) / s) ** 2
        l0 = -0.5 * ((q[ok] - a) / s) ** 2
        pl, ee = ell[ok], e[ok]

        def nll(eta):
            z = pl + eta * ee
            return -np.sum(np.logaddexp(l1 - np.logaddexp(0, -z), l0 - np.logaddexp(0, z)))

        self.eta_profile_ = {float(t): float(-nll(t)) for t in (0.0, 0.5, 1.0)}
        return float(minimize_scalar(nll, bounds=(0.0, self.eta_max), method="bounded", options=dict(xatol=1e-4)).x)

    def _predictive(self, comp, X, rows_tr, rows_te, cond):
        """Instrument-marginalised P(S=1|x) of sessions rows_te from a component fitted on rows_tr."""
        classes = list(np.unique(cond[rows_tr]))
        ell = _safe_logit(np.array([self.pi_[c] for c in classes]))
        f_tr = comp.state_logit(X[rows_tr])
        m = np.array([np.mean(f_tr[cond[rows_tr] == c]) for c in classes])
        P = comp.task_proba(X[rows_te], classes)
        f = comp.state_logit(X[rows_te])
        return (P * expit(ell[None, :] + self.eta_ * (f[:, None] - m[None, :]))).sum(1)

    def select_head(self, X, cond, gamma, groups):
        """Choose the condition head (factorised through the design intent, or one multinomial over conditions) by the
        participant-grouped cross-validated log-likelihood of the posterior under the instrument-marginalised
        predictive: the detector is fitted to the posterior, so its structure is chosen by how well it predicts it."""
        n = len(gamma)
        gkf = GroupKFold(n_splits=min(self.n_folds, len(np.unique(groups))))
        loss = {}
        for nested in (True, False):
            ce = 0.0
            for tr, te in gkf.split(np.zeros(n), None, groups):
                mtr, mte = np.zeros(n, bool), np.zeros(n, bool)
                mtr[tr], mte[te] = True, True
                comp = self.phys()
                comp.nested = nested
                comp.fit(X[mtr], cond[mtr], gamma[mtr], fit_task=True, group=self._group[mtr])
                p = np.clip(self._predictive(comp, X, mtr, mte, cond), 1e-4, 1 - 1e-4)
                ce -= np.sum(gamma[mte] * np.log(p) + (1 - gamma[mte]) * np.log(1 - p))
            loss[nested] = ce / n
        self.head_loss_ = {"nested": loss[True], "flat": loss[False]}
        return loss[True] <= loss[False]

    # -------------------------------------------------------------- fit
    def fit(self, X, cond, design, Q, R=None, subj=None, X_win=None, win_sess=None):
        X = np.asarray(X, float)
        cond, design, subj = np.asarray(cond), np.asarray(design), np.asarray(subj)
        Q = np.asarray(Q, float)
        Q = Q[:, None] if Q.ndim == 1 else Q
        kw = dict(tau=1.0, cross_fit=True, n_folds=self.n_folds, random_state=self.random_state)
        kw.update(self.em_kw)
        self.em_ = TRIAD(_ScaledLR(), **kw)
        self.em_.fit(X, cond, design, Q, R, subj)
        g = self.em_.gamma_
        # by-products of the latent model
        self.gamma_, self.pi_ = g, dict(self.em_.pi_)
        self.alpha_, self.beta_, self.sigma_ = getattr(self.em_, "alpha_", None), getattr(self.em_, "beta_", None), getattr(self.em_, "sigma_", None)
        self.eps_C_, self.n_iter_, self.n_x_used_ = self.em_.eps_C_, self.em_.n_iter_, self.em_.n_x_used_
        self._Xw = None if X_win is None else np.asarray(X_win, float)
        self._ws = None if win_sess is None else np.asarray(win_sess)
        # design intent of each session's condition (1 stressor, 0 calm, -1 none): the grouping of the condition head
        self._group = np.array([int(np.round(np.mean(design[cond == c]))) for c in cond])
        ell = _safe_logit(np.array([self.pi_[c] for c in cond]))
        self.f_means_ = None
        if self.eta0 is not None:
            self.eta_ = float(self.eta0)
        elif not self.calibrate:
            self.eta_ = 1.0
        else:
            e = self.within_evidence(X, cond, g, subj)
            self.eta_ = self.report_eta(ell, e, Q, self.em_.sidx_) if self.em_.use_q else 0.0
        if self.eta_ > 0 and self.f_means_ is None and self.marginal:
            self.within_evidence(X, cond, g, subj)
        allr = np.ones(len(g), bool)
        if self.head == "select" and self.marginal and self._Xw is None:
            self.nested_ = self.select_head(X, cond, g, subj)
        else:
            self.nested_ = self.head != "flat"
        self.det_ = self._fit_comp(X, cond, g, allr, fit_task=self.marginal, nested=self.nested_)
        self.cond_classes_ = list(np.unique(cond))
        self.ell_classes_ = _safe_logit(np.array([self.pi_[c] for c in self.cond_classes_]))
        if self.f_means_:
            self.m_classes_ = np.array([self.f_means_.get(c, np.nan) for c in self.cond_classes_])
        else:  # eta = 0 (or no marginalisation): the centring does not enter the detector
            f_tr = self._state_sessions(self.det_, X, allr)
            self.m_classes_ = np.array([np.nanmean(f_tr[cond == c]) for c in self.cond_classes_])
        self._Xw = self._ws = None
        return self

    def report_flip_rate(self, R):
        return self._flip_rate(self.gamma_, np.asarray(R, dtype=float))

    # -------------------------------------------------------------- deployment
    def condition_proba(self, Xw):
        return self.det_.task_proba(np.asarray(Xw, float), self.cond_classes_)

    def predict_proba_windows(self, Xw):
        Xw = np.asarray(Xw, float)
        f = self.det_.state_logit(Xw)
        if not self.marginal:
            return expit(f)
        P = self.condition_proba(Xw)
        z = self.ell_classes_[None, :] + self.eta_ * (f[:, None] - self.m_classes_[None, :])
        return (P * expit(z)).sum(1)

    def predict_logit_windows(self, X_win):
        return _safe_logit(self.predict_proba_windows(X_win))

    def predict_logit(self, X, X_win=None, win_sess=None):
        if X_win is None:
            return self.predict_logit_windows(X)
        return pool(self.predict_logit_windows(X_win), np.asarray(win_sess), len(X))

    def predict_proba(self, X):
        return self.predict_proba_windows(X)
