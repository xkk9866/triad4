"""GATE: gated amortised triangulation of evidence.

Causal roles of the two label sources.  The condition c is a *cause* of the latent state S (an instrument whose efficacy
pi_c = P(S=1|c) is unknown); the self-report r is an *effect* of S (a measurement with a participant baseline b_u);
physiology x depends on the state and, directly, on the task (posture, movement, speech).

Generative model                     c -> S -> r,   (c, S) -> x
    logit pi_c = alpha_c ~ N(mu_{g_c}, tau^2),  mu_0 < mu_1  (g_c the design intent of condition c)
    r | S, u  ~ N(b_u + beta S, sigma^2)
Amortised posterior over the state given x and c (the only place physiology enters the state)
    P(S=1 | x, c) = sigmoid(alpha_c + eta (e(x) - m_c)),   m_c = E[e(x) | c]   (instrument normalisation)
Deployed detector: the posterior predictive with the instrument unknown
    P(S=1 | x) = sum_c q(c|x) E_q(alpha) sigmoid(alpha_c + eta (e(x) - m_c)),
    q(c|x) = q(g_c|x) q(c|x, g_c)      (the gate is a tree whose first split is the design intent)

Objective (one evidence lower bound per fold)
    -sum_i log q(c_i|x_i)                                           gate (explains the task signature)
    -sum_{h in {A,B}} sum_{i in h} log p(r_i | x_i, c_i; e_h)       evidence of each participant half, in sample
    -sum_{h} sum_{i not in h} log p(r_i | x_i, c_i; eta e_h)        efficacy, gain and report model, out of half
    + KL(q(alpha) || N(mu_g, tau^2))
The training participants of each fold are split into two halves; the evidence network of one half is calibrated only on
the reports of the other half (cross-fitting), so eta measures how much within-condition physiology predicts the
reports of participants it has not seen, and the in-sample fit of the evidence networks cannot inflate it.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .core import DEV, lin, lin_init, masked_mean, trunk, trunk_init

LOG2PI = math.log(2 * math.pi)


def _sub(p, prefix):
    q = {k[len(prefix):]: v for k, v in p.items() if k.startswith(prefix)}
    q["_layers"] = p["_layers"]
    return q


class GATE:
    name = "GATE"
    drop = 0.0
    mc = 8

    def __init__(self, report="gauss", tree=True, normalise=True, bayes=True, evidence=True, honest=True, gate=True,
                 priors=True, anchor=True, source="gate", slab=False, cross=True):
        self.anchor, self.slab, self.cross = anchor, slab, cross
        self.source = source   # "gate": evidence = the intent gate's own log-odds; "net": separate evidence networks
        self.report, self.tree, self.normalise, self.bayes, self.priors = report, tree, normalise, bayes, priors
        self.evidence, self.honest, self.gate = evidence, honest, gate

    # ------------------------------------------------------------------ parameters
    def init(self, D, h, gen):
        p = {}
        nf, K, d = D.nf, D.K, D.X.shape[2]
        trunk_init(p, nf, d, h, gen)                              # (shared layer count)
        # gate: intent level (calm / stressor / none) and condition-within-intent level, each its own network; with
        # cross-fitting one pair per participant half (A, B), otherwise one pair
        self.gates = ("gA", "gB") if self.cross else ("g",)
        for g in self.gates:
            for lvl, k in (("t", 3), ("w", K)):
                q = {}
                trunk_init(q, nf, d, h, gen)
                lin_init(q, "out", nf, h, k, gen)
                for kk, v in q.items():
                    if kk != "_layers":
                        p[f"{g}{lvl}." + kk] = v
        for k in [k for k in p if k.startswith("t") and "." in k]:
            del p[k]
        p["lTt"] = torch.zeros(nf, device=DEV, requires_grad=True)     # gate temperatures (calibrated out of half)
        p["lTw"] = torch.zeros(nf, device=DEV, requires_grad=True)
        for hv in ("A", "B"):                                     # evidence networks of the two halves
            q = {}
            trunk_init(q, nf, d, h, gen)
            lin_init(q, "ev", nf, h, 1, gen, bias=False)
            for k, v in q.items():
                if k != "_layers":
                    p[f"e{hv}." + k] = v
        z = lambda *s: torch.zeros(*s, device=DEV)
        it = D.intent.float()
        p["a.m"] = ((it - 0.5) * 2 * (D.intent >= 0)).repeat(nf, 1).clone().requires_grad_()
        p["a.ls"] = (z(nf, K) + math.log(0.5)).requires_grad_()
        p["a.z"] = z(nf, K).requires_grad_()                      # q(condition deviates from its intent) logit
        p["mu0"] = (z(nf) - 1.0).requires_grad_()
        p["dl"] = (z(nf) + math.log(math.e ** 2 - 1)).requires_grad_()
        p["mun"] = z(nf).requires_grad_()
        p["ltau"] = z(nf, 3).requires_grad_()                    # hierarchical spread per intent (calm, stressor, none)
        p["leta"] = (z(nf) + math.log(math.e ** 0.1 - 1)).requires_grad_()   # gain eta = softplus, starts at 0.1
        p["letr"] = (z(nf) + math.log(math.e ** 0.1 - 1)).requires_grad_()   # gain of the report-shaped channel
        r = torch.nan_to_num(D.r)
        ok = (D.tr & torch.isfinite(D.r)).float()
        Uh = F.one_hot(D.u, D.U).float()
        p["b"] = (torch.einsum("fn,nu->fu", r * ok, Uh) / torch.einsum("fn,nu->fu", ok, Uh).clamp_min(1)).requires_grad_()
        p["lbeta"] = (z(nf) + math.log(math.e - 1)).requires_grad_()
        p["mub"] = p["b"].detach().mean(1).clone().requires_grad_()
        p["ltb"] = z(nf).requires_grad_()
        p["lsig"] = z(nf).requires_grad_()
        p["rb.a0"] = (z(nf) - 1.0).requires_grad_()
        p["rb.d"] = (z(nf) + 1.0).requires_grad_()
        # participant halves of every fold's training set (fixed, from the seed)
        perm = torch.randperm(D.U, generator=gen).to(DEV)
        half_u = torch.zeros(D.U, dtype=torch.long, device=DEV)
        half_u[perm[D.U // 2:]] = 1
        self.half = half_u[D.u]                                   # [N] 0 = A, 1 = B
        return p

    # ------------------------------------------------------------------ pieces
    def gate_logits(self, p, D, g, train):
        qw, qt = _sub(p, f"{g}w."), _sub(p, f"{g}t.")
        Lc = lin(qw, "out", trunk(qw, D.X, train, self.drop))
        Lt = lin(qt, "out", trunk(qt, D.X, train, self.drop))
        return Lt, Lc

    def combine(self, Lt, Lc, D, Tt=None, Tw=None):
        """Raw logits -> (log q(c|x) [F, N, K], intent log-odds [F, N]); optional temperatures [F]."""
        if Tt is not None:
            Lt, Lc = Lt / Tt[:, None, None], Lc / Tw[:, None, None]
        Lc = Lc.masked_fill(~D.present[:, None, :], -1e9)
        if not self.tree:
            lq = F.log_softmax(Lc, -1)
            l1 = torch.logsumexp(lq.masked_fill(~(D.intent == 1)[None, None], -1e9), -1)
            l0 = torch.logsumexp(lq.masked_fill(~(D.intent == 0)[None, None], -1e9), -1)
            return lq, l1 - l0
        grp = torch.where(D.intent < 0, torch.full_like(D.intent, 2), D.intent)       # [K] 0, 1, 2
        G = F.one_hot(grp, 3).bool()                                                   # [K, 3]
        has = (D.present[:, :, None] & G[None]).any(1)                                 # [F, 3]
        lt = F.log_softmax(Lt.masked_fill(~has[:, None], -1e9), -1)                    # [F, N, 3]
        out = torch.empty_like(Lc)
        for gi in range(3):
            mk = G[:, gi]
            if not mk.any():
                continue
            lw = F.log_softmax(Lc.masked_fill(~mk[None, None], -1e9), -1)
            out = torch.where(mk[None, None], lt[..., gi:gi + 1] + lw, out)
        return out, lt[..., 1] - lt[..., 0]

    def temps(self, p):
        return torch.exp(p["lTt"]), torch.exp(p["lTw"])

    def gate_loss(self, p, D, train=True):
        """Fit the gate(s); return the training loss and the gate's log q(c|x) and log-odds for every session, taken
        out of half (from the gate that did not see the session) when cross-fitting."""
        nll = lambda lq, m: masked_mean(-lq.gather(2, D.c[None, :, None].expand(D.nf, -1, 1))[..., 0], m)
        if not self.cross:
            lq, odds = self.combine(*self.gate_logits(p, D, "g", train), D)
            return nll(lq, D.tr), lq, odds
        Tt, Tw = self.temps(p)
        loss, lq_o, od_o = 0.0, None, None
        for g, hid in (("gA", 0), ("gB", 1)):
            Lt, Lc = self.gate_logits(p, D, g, train)
            own = D.tr & (self.half == hid)[None]
            other = D.tr & (self.half != hid)[None]
            loss = loss + nll(self.combine(Lt, Lc, D)[0], own)                          # gate fitted on its half
            lq_T, od_T = self.combine(Lt.detach(), Lc.detach(), D, Tt, Tw)             # temperatures, out of half
            loss = loss + nll(lq_T, other)
            sel = (self.half != hid)[None, :, None]
            lq_o = torch.where(sel, lq_T, lq_o) if lq_o is not None else torch.where(sel, lq_T, torch.zeros_like(lq_T))
            od_o = torch.where(sel[..., 0], od_T, od_o) if od_o is not None else torch.where(sel[..., 0], od_T, torch.zeros_like(od_T))
        return loss, lq_o, od_o

    def deploy_gate(self, p, D):
        """Gate used by the deployed detector: the average of the two half gates (calibrated) when cross-fitting."""
        if not self.cross:
            return self.combine(*self.gate_logits(p, D, "g", False), D)
        Tt, Tw = self.temps(p)
        qs, ods = [], []
        for g in ("gA", "gB"):
            lq, od = self.combine(*self.gate_logits(p, D, g, False), D, Tt, Tw)
            qs.append(lq.exp())
            ods.append(od)
        return torch.log(0.5 * (qs[0] + qs[1]) + 1e-12), 0.5 * (ods[0] + ods[1])

    def evid(self, p, D, hv, train):
        q = _sub(p, f"e{hv}.")
        return lin(q, "ev", trunk(q, D.X, train, self.drop))[..., 0]                   # [F, N]

    def centre(self, e, D):
        """Within-condition mean and standard deviation of the evidence over the fold's training sessions."""
        C = F.one_hot(D.c, D.K).float()
        w = D.tr.float()[..., None] * C[None]
        n = w.sum(1).clamp_min(1)
        m = (w * e[..., None]).sum(1) / n                                              # [F, K]
        v = (w * (e[..., None] - m[:, None]) ** 2).sum(1) / n
        sd = torch.sqrt((v * w.sum(1)).sum(1, keepdim=True) / w.sum((1, 2))[:, None] + 1e-8)  # pooled within-condition sd
        if not self.normalise:
            m = torch.zeros_like(m)
        return m, sd.expand_as(m)

    def standardise(self, e, D):
        m, sd = self.centre(e, D)
        gi = lambda t: t.gather(1, D.c[None].expand(D.nf, -1))
        return (e - gi(m)) / gi(sd)

    def alphas(self, p, D, sample):
        if self.bayes and sample:
            eps = torch.randn(self.mc, D.nf, D.K, device=DEV)
            return p["a.m"][None] + torch.exp(p["a.ls"])[None] * eps                  # [M, F, K]
        return p["a.m"][None]

    def report_ll(self, p, D, detach):
        """Per-session log-likelihood of the report under S=0 and S=1: two [F, N] tensors, and the mask."""
        g = (lambda t: t.detach()) if detach else (lambda t: t)
        if self.report == "gauss":
            mean0 = g(p["b"]).gather(1, D.u[None].expand(D.nf, -1))
            beta, sig = F.softplus(g(p["lbeta"]))[:, None], torch.exp(g(p["lsig"]))[:, None]
            r = torch.nan_to_num(D.r)
            ll0 = -0.5 * ((r - mean0) / sig) ** 2 - torch.log(sig) - 0.5 * LOG2PI
            ll1 = -0.5 * ((r - mean0 - beta) / sig) ** 2 - torch.log(sig) - 0.5 * LOG2PI
            ok = D.tr & torch.isfinite(D.r)
        elif self.report == "copula":
            beta, sig = F.softplus(g(p["lbeta"]))[:, None], torch.exp(g(p["lsig"]))[:, None]
            r = torch.nan_to_num(D.rq)[None]
            m0 = g(p["mub"])[:, None]
            ll0 = -0.5 * ((r - m0) / sig) ** 2 - torch.log(sig) - 0.5 * LOG2PI
            ll1 = -0.5 * ((r - m0 - beta) / sig) ** 2 - torch.log(sig) - 0.5 * LOG2PI
            ok = D.tr & torch.isfinite(D.rq)[None]
        else:
            a0 = g(p["rb.a0"])[:, None]
            a1 = a0 + F.softplus(g(p["rb.d"]))[:, None]
            R = torch.nan_to_num(D.R)[None]
            ll0 = R * F.logsigmoid(a0) + (1 - R) * F.logsigmoid(-a0)
            ll1 = R * F.logsigmoid(a1) + (1 - R) * F.logsigmoid(-a1)
            ok = D.tr & torch.isfinite(D.R)[None]
        return ll0, ll1, ok

    @staticmethod
    def mix_ll(lp, ll0, ll1):
        """lp: [M, F, N] state logit -> [F, N] log p(r)."""
        return torch.logaddexp(F.logsigmoid(lp) + ll1[None], F.logsigmoid(-lp) + ll0[None]).mean(0)

    # ------------------------------------------------------------------ objective
    def loss(self, p, D, step, steps):
        loss, _, odds = self.gate_loss(p, D, True)
        self._odds = odds
        alpha = self.alphas(p, D, True)
        a_i = alpha.gather(2, D.c[None, None].expand(alpha.shape[0], D.nf, -1))       # [M, F, N]
        eta = F.softplus(p["leta"])[None, :, None]
        ll0, ll1, ok = self.report_ll(p, D, detach=False)
        mu = self.cond_prior_mean(p, D)                                                # [F, K]
        if not self.evidence or self.source == "gate":
            # within-condition evidence = how stressor-like the gate finds the recording, relative to its condition;
            # the gate is never fitted to the reports, so its gain can be calibrated on them directly
            ec = self.standardise(self._odds.detach(), D)[None] * eta if self.evidence else 0.0
            ll_slab = self.mix_ll(a_i + ec, ll0, ll1)
            if self.slab:   # spike: the condition works as its intent says (alpha_c = mu_g); slab: it deviates
                mu_i = mu.gather(1, D.c[None].expand(D.nf, -1))[None]
                ll_spike = self.mix_ll(mu_i + ec, ll0, ll1)
                rho = torch.sigmoid(p["a.z"]).gather(1, D.c[None].expand(D.nf, -1))
                ll_slab = rho * ll_slab + (1 - rho) * ll_spike
            loss = loss + masked_mean(-ll_slab, ok)
        elif self.honest:   # source "net" or "both": report-shaped evidence networks cross-fitted over halves
            dl0, dl1, _ = self.report_ll(p, D, detach=True)
            etr = F.softplus(p["letr"])[None, :, None]
            eg = (eta * self.standardise(self._odds.detach(), D)[None]) if self.source == "both" else 0.0
            er = etr if self.source == "both" else eta
            for hv, hid in (("A", 0), ("B", 1)):
                e = self.evid(p, D, hv, True)
                ec = self.standardise(e, D)
                inside = ok & (self.half == hid)[None]
                outside = ok & (self.half != hid)[None]
                eg_d = eg.detach() if torch.is_tensor(eg) else eg
                # evidence fitted in sample (efficacy, design-shaped channel and report model held fixed)
                loss = loss + 0.5 * masked_mean(-self.mix_ll(a_i.detach() + eg_d + ec[None], dl0, dl1), inside)
                # efficacy, gains and report model calibrated out of half (report-shaped evidence held fixed)
                loss = loss + 0.5 * masked_mean(-self.mix_ll(a_i + eg + er * ec.detach()[None], ll0, ll1), outside)
        else:  # one evidence network, everything in sample
            e = self.evid(p, D, "A", True)
            ec = self.standardise(e, D)
            loss = loss + masked_mean(-self.mix_ll(a_i + eta * ec[None], ll0, ll1), ok)
        if self.bayes:
            s = torch.exp(p["a.ls"])
            tau = torch.exp(p["ltau"][:, :1]).expand(-1, D.K)                         # one pooled spread [F, K]
            kl = torch.log(tau / s) + (s ** 2 + (p["a.m"] - mu) ** 2) / (2 * tau ** 2) - 0.5
            if self.slab:
                rho = torch.sigmoid(p["a.z"]).clamp(1e-6, 1 - 1e-6)
                kl = rho * kl + rho * torch.log(2 * rho) + (1 - rho) * torch.log(2 * (1 - rho))
            loss = loss + (kl * D.present.float()).sum(1) / D.tr.float().sum(1)
        loss = loss + self.hyperprior(p, D) / D.tr.float().sum(1)
        return loss.sum()

    def cond_prior_mean(self, p, D):
        mu0, mu1 = self.intent_means(p)
        it = D.intent[None]
        mun = torch.zeros_like(mu0) if self.anchor else p["mun"]
        return torch.where(it == 1, mu1[:, None], torch.where(it == 0, mu0[:, None], mun[:, None]))

    def intent_means(self, p):
        """mu_0 < mu_1.  anchor: the design is right on average in both directions, mu_0 = -mu_1 (fixes the overall
        level of the latent state, which the reports identify only weakly when the baselines are free)."""
        d = F.softplus(p["dl"])
        if self.anchor:
            return -d / 2, d / 2
        return p["mu0"], p["mu0"] + d

    def hyperprior(self, p, D):
        """Half-normal(1) prior on the within-condition gain eta (the only parameter that scales physiology into the
        state; on the standardised evidence scale a unit gain moves the log-odds by one per within-condition sd).
        priors="all" adds unit-scale priors on the intent means, spreads, state shift and random participant baselines
        (sensitivity analysis)."""
        out = torch.zeros(D.nf, device=DEV)
        if not self.priors:
            return out
        if self.evidence:
            out = out + 0.5 * F.softplus(p["leta"]) ** 2
            if self.source == "both":
                out = out + 0.5 * F.softplus(p["letr"]) ** 2
        if self.priors != "all":
            return out
        mu0, mu1 = self.intent_means(p)
        out = out + 0.5 * (mu0 ** 2 + mu1 ** 2 + p["mun"] ** 2)
        if self.bayes:
            tau = torch.exp(p["ltau"][:, 0])
            out = out + 0.5 * tau ** 2 - p["ltau"][:, 0]
        if self.report in ("gauss", "copula"):
            out = out + 0.5 * F.softplus(p["lbeta"]) ** 2
        if self.report == "gauss":
            seen = torch.einsum("fn,nu->fu", D.tr.float(), F.one_hot(D.u, D.U).float()) > 0
            tb = torch.exp(p["ltb"])
            z = (p["b"] - p["mub"][:, None]) / tb[:, None]
            out = out + ((0.5 * z ** 2 + p["ltb"][:, None]) * seen).sum(1) + 0.5 * tb ** 2 - p["ltb"]
        return out

    # ------------------------------------------------------------------ deployment
    def efficacy(self, p, D=None):
        s2 = torch.exp(p["a.ls"]) ** 2 if self.bayes else torch.zeros_like(p["a.m"])
        pi = torch.sigmoid(p["a.m"] / torch.sqrt(1 + math.pi * s2 / 8))               # [F, K]
        if self.slab and D is not None:
            rho = torch.sigmoid(p["a.z"])
            pi = rho * pi + (1 - rho) * torch.sigmoid(self.cond_prior_mean(p, D))
        return pi

    def eta(self, p):
        return F.softplus(p["leta"]) if self.evidence else torch.zeros_like(p["leta"])

    def evidence_score(self, p, D):
        if not self.evidence:
            return torch.zeros(D.nf, D.N, device=DEV)
        if self.source == "gate":
            return self._odds
        if not self.honest:
            return self.evid(p, D, "A", False)
        eA, eB = self.evid(p, D, "A", False), self.evid(p, D, "B", False)
        return 0.5 * (eA / self.centre(eA, D)[1][:, :1] + eB / self.centre(eB, D)[1][:, :1])

    def channel(self, e, D, gain):
        m, sd = self.centre(e, D)
        return gain[:, None, None] * (e[..., None] - m[:, None, :]) / sd[:, None, :]   # [F, N, K]

    def score(self, p, D):
        lg, self._odds = self.deploy_gate(p, D)
        s2 = torch.exp(p["a.ls"]) ** 2 if self.bayes else torch.zeros_like(p["a.m"])
        kappa = 1 / torch.sqrt(1 + math.pi * s2 / 8)
        if self.source == "both" and self.evidence:
            eA, eB = self.evid(p, D, "A", False), self.evid(p, D, "B", False)
            er = 0.5 * (eA / self.centre(eA, D)[1][:, :1] + eB / self.centre(eB, D)[1][:, :1])
            ev = self.channel(self._odds, D, F.softplus(p["leta"])) + self.channel(er, D, F.softplus(p["letr"]))
        else:
            ev = self.channel(self.evidence_score(p, D), D, self.eta(p))
        lp = (p["a.m"][:, None, :] + ev) * kappa[:, None, :]
        ps = torch.sigmoid(lp)
        if self.slab:
            rho = torch.sigmoid(p["a.z"])[:, None, :]
            ps = rho * ps + (1 - rho) * torch.sigmoid(self.cond_prior_mean(p, D)[:, None, :] + ev)
        if self.gate:
            P = (lg.exp() * ps).sum(-1)
        else:  # no gate: training-frequency average of the efficacies plus the evidence
            freq = D.present.float() / D.present.float().sum(1, keepdim=True)
            P = torch.sigmoid((freq[:, None] * lp).sum(-1))
        P = P.clamp(1e-6, 1 - 1e-6)
        return torch.log(P) - torch.log1p(-P)
