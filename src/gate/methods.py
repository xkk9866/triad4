"""GATE and the label-handling baselines, all on the same fold-parallel MLP trunk.

Label sources available for training: the design intent g (stressor / calm, -1 = none), the binarised self-report R
(participant median split) and, for GATE only by construction of its measurement model, the report score r with the
participant index and the condition index.  The deployed detector of every method reads physiology x only.

Baselines follow the losses of their official code releases:
  CoNAL (Chu et al., AAAI 2021)            maml/classifiers/_conal.py
  WeaSEL (Ruehling Cachay et al., NeurIPS 2021)  autonlab/weasel  weasel/models/weasel.py
  SOP (Liu et al., ICML 2022)              shengliu66/SOP      model/loss.py (overparametrization_loss)
  GeoCrowdNet-F (Ibrahim et al., ICLR 2023)  maml/classifiers/_reg_crowd_net.py (geo-reg-f)
  MaDL (Herde et al., TMLR 2023)           maml/classifiers/_madl.py
  CCC (Zhang et al., AAAI 2024)            Hansong-Zhang/CCC   utils_ccc.py (meta_step / actual_step)
  Annot-Mix (Herde et al., ECAI 2024)      maml/classifiers/_annot_mix.py
  GroupDRO (Sagawa et al., ICLR 2020)      kohpangwei/group_DRO loss.py
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .core import DEV, FoldData, lin, lin_init, masked_mean, trunk, trunk_init

LOG2PI = math.log(2 * math.pi)


def _annotations(D: FoldData):
    """[N, 2] annotation matrix: annotator 0 = design intent, annotator 1 = binarised report; -1 = missing."""
    a0 = torch.where(D.g >= 0, D.g, torch.full_like(D.g, -1))
    a1 = torch.where(torch.isfinite(D.R), torch.nan_to_num(D.R).long(), torch.full_like(D.g, -1))
    return torch.stack([a0, a1], 1)


def _annotations_cond(D: FoldData):
    """[N, K+1] annotation matrix with one design annotator per condition (it labels only its own sessions with its
    intent) and the binarised report as the last annotator: the same per-session information GATE receives."""
    z = torch.full((D.N, D.K + 1), -1, dtype=torch.long, device=DEV)
    rows = torch.arange(D.N, device=DEV)
    z[rows, D.c] = torch.where(D.g >= 0, D.g, torch.full_like(D.g, -1))
    z[:, D.K] = torch.where(torch.isfinite(D.R), torch.nan_to_num(D.R).long(), torch.full_like(D.g, -1))
    return z


def _tr_lab(D, z):
    """[F, N, A] bool: training session with a label from annotator j."""
    return D.tr[:, :, None] & (z[None] >= 0)


class Base:
    name = "base"
    drop = 0.0
    per_condition = False   # True: one design annotator per condition (information-matched variant)

    def ann(self, D):
        return _annotations_cond(D) if self.per_condition else _annotations(D)

    def n_ann(self, D):
        return D.K + 1 if self.per_condition else 2

    def init(self, D, h, gen):
        p = {}
        trunk_init(p, D.nf, D.X.shape[2], h, gen)
        lin_init(p, "out", D.nf, h, 2, gen)
        return p

    def logits(self, p, D, train):
        return lin(p, "out", trunk(p, D.X, train, self.drop))  # [F, N, 2]

    def score(self, p, D):
        L = self.logits(p, D, False)
        return L[..., 1] - L[..., 0]


# ============================================================================================= label-source anchors
class Cond(Base):
    name = "Cond"

    def loss(self, p, D, step, steps):
        L = self.logits(p, D, True)
        m = D.tr & (D.g[None] >= 0)
        ce = F.cross_entropy(L.reshape(-1, 2), D.g.clamp_min(0).repeat(D.nf), reduction="none").view(D.nf, D.N)
        return masked_mean(ce, m).sum()


class Report(Base):
    name = "Report"

    def loss(self, p, D, step, steps):
        L = self.logits(p, D, True)
        m = D.tr & torch.isfinite(D.R)[None]
        y = torch.nan_to_num(D.R).long().repeat(D.nf)
        ce = F.cross_entropy(L.reshape(-1, 2), y, reduction="none").view(D.nf, D.N)
        return masked_mean(ce, m).sum()


# ============================================================================================= crowd-learning baselines
class GeoCrowdNet(Base):
    """Coupled cross-entropy with the geometric (logdet) regulariser on the predictor, variant F."""
    name = "GeoCrowdNet"
    lmbda = 1e-4

    def init(self, D, h, gen):
        p = super().init(D, h, gen)
        p["geo.A"] = torch.eye(2, device=DEV).repeat(D.nf, self.n_ann(D), 1, 1).requires_grad_()  # [F, A, 2, 2] logits
        return p

    def loss(self, p, D, step, steps):
        z = self.ann(D)
        lp = F.log_softmax(self.logits(p, D, True), -1)                        # [F, N, 2]
        la = F.log_softmax(p["geo.A"], -1)                                     # [F, A, y, z]
        lz = torch.logsumexp(lp[:, :, None, :, None] + la[:, None], 3)         # [F, N, A, z]
        nll = -lz.gather(3, z.clamp_min(0)[None, :, :, None].expand(D.nf, -1, -1, 1))[..., 0]
        m = _tr_lab(D, z).float()
        loss = (nll * m).sum((1, 2)) / m.sum((1, 2)).clamp_min(1)
        P = lp.exp() * D.tr[..., None].float()
        G = torch.einsum("fni,fnj->fij", P, P) + 1e-6 * torch.eye(2, device=DEV)
        reg = -torch.logdet(G)
        reg = torch.where(torch.isfinite(reg) & (reg < 100), reg, torch.zeros_like(reg))
        return (loss + self.lmbda * reg).sum()


class CoNAL(Base):
    """Common noise adaptation layers: a common and individual confusion, mixed by an instance-annotator rate."""
    name = "CoNAL"
    lmbda = 1e-5
    emb = 16

    def init(self, D, h, gen):
        p = super().init(D, h, gen)
        p["conal.Ci"] = (2 * torch.eye(2, device=DEV)).repeat(D.nf, self.n_ann(D), 1, 1).requires_grad_()
        p["conal.Cc"] = (2 * torch.eye(2, device=DEV)).repeat(D.nf, 1, 1).requires_grad_()
        lin_init(p, "conal.x", D.nf, h, self.emb, gen)
        p["conal.a"] = (torch.randn(D.nf, self.n_ann(D), self.emb, generator=gen) * 0.1).to(DEV).requires_grad_()
        return p

    def loss(self, p, D, step, steps):
        z = self.ann(D)
        Z = trunk(p, D.X, True, self.drop)
        pc = F.softmax(lin(p, "out", Z), -1)                                   # [F, N, 2]
        xe = F.normalize(lin(p, "conal.x", Z), dim=-1)
        ae = F.normalize(p["conal.a"], dim=-1)
        rate = torch.sigmoid(torch.einsum("fne,fae->fna", xe, ae))             # [F, N, A]
        lc = torch.einsum("fny,fyz->fnz", pc, p["conal.Cc"])                   # [F, N, 2]
        li = torch.einsum("fny,fayz->fnaz", pc, p["conal.Ci"])                 # [F, N, A, 2]
        la = rate[..., None] * lc[:, :, None] + (1 - rate[..., None]) * li
        nll = F.cross_entropy(la.reshape(-1, 2), z.clamp_min(0).repeat(D.nf, 1).reshape(-1),
                              reduction="none").view(D.nf, D.N, -1)
        m = _tr_lab(D, z).float()
        loss = (nll * m).sum((1, 2)) / m.sum((1, 2)).clamp_min(1)
        reg = (p["conal.Ci"] - p["conal.Cc"][:, None]).flatten(2).norm(dim=2).sum(1)
        return (loss - self.lmbda * reg).sum()


class _APNet(Base):
    """Instance- and annotator-dependent confusion (MaDL / Annot-Mix annotator-performance model)."""
    eta = 0.8
    emb = 16

    def init(self, D, h, gen):
        p = super().init(D, h, gen)
        lin_init(p, "ap.x", D.nf, h, self.emb, gen)
        lin_init(p, "ap.a", D.nf, 2, self.emb, gen)
        lin_init(p, "ap.h", D.nf, 2 * self.emb, self.emb, gen)
        lin_init(p, "ap.o", D.nf, self.emb, 4, gen)
        with torch.no_grad():  # prior performance eta as bias of the confusion logits (MaDL Eq. 19)
            p["ap.o.b"].copy_((math.log(self.eta / (1 - self.eta)) * torch.eye(2, device=DEV)).flatten().repeat(D.nf, 1))
        return p

    def perf(self, p, Zd, A):
        """Zd: [F, P, h] detached sample embeddings; A: [F, P, 2] annotator features -> [F, P, 2, 2] log-confusion."""
        e = torch.cat([F.relu(lin(p, "ap.x", Zd)), F.relu(lin(p, "ap.a", A))], -1)
        o = lin(p, "ap.o", F.relu(lin(p, "ap.h", e)))
        return F.log_softmax(o.view(*o.shape[:2], 2, 2), -1)


class MaDL(_APNet):
    name = "MaDL"
    eta = 0.8

    def loss(self, p, D, step, steps):
        z = _annotations(D)
        Z = trunk(p, D.X, True, self.drop)
        lp = F.log_softmax(lin(p, "out", Z), -1)
        Zd = Z.detach()
        tot = 0
        m = _tr_lab(D, z).float()
        nll = []
        for a in range(2):
            A = F.one_hot(torch.full((D.N,), a, device=DEV), 2).float()[None].expand(D.nf, -1, -1)
            lc = self.perf(p, Zd, A)                                           # [F, N, y, z]
            lz = torch.logsumexp(lp[..., None] + lc, 2)                        # [F, N, z]
            nll.append(-lz.gather(2, z[:, a].clamp_min(0)[None, :, None].expand(D.nf, -1, 1))[..., 0])
        nll = torch.stack(nll, 2)
        return ((nll * m).sum((1, 2)) / m.sum((1, 2)).clamp_min(1)).sum()


class AnnotMix(_APNet):
    """Mixup of (sample, annotator, annotation) triples, alpha = 1."""
    name = "Annot-Mix"
    eta = 0.9
    alpha = 1.0

    def loss(self, p, D, step, steps):
        z = _annotations(D)
        m = _tr_lab(D, z)                                                      # [F, N, A]
        # pairs (sample, annotator) with a label, laid out per fold with a fixed maximum length
        idx_n = torch.arange(D.N, device=DEV)[:, None].expand(D.N, 2).reshape(-1)
        idx_a = torch.arange(2, device=DEV)[None].expand(D.N, 2).reshape(-1)
        valid = m.reshape(D.nf, -1)                                            # [F, P]
        Pn = valid.shape[1]
        X = D.X[:, idx_n]                                                      # [F, P, d]
        A = F.one_hot(idx_a, 2).float()[None].expand(D.nf, -1, -1)
        Y = F.one_hot(z.reshape(-1).clamp_min(0), 2).float()[None].expand(D.nf, -1, -1)
        # permutation among valid pairs of each fold
        key = torch.rand(D.nf, Pn, device=DEV) + (~valid).float() * 2
        order = key.argsort(1)
        nvalid = valid.sum(1)
        perm = torch.empty_like(order)
        for f in range(D.nf):
            k = int(nvalid[f])
            v = order[f, :k]
            perm[f, v] = v[torch.randperm(k, device=DEV)]
            perm[f, order[f, k:]] = order[f, k:]
        lam = torch.distributions.Beta(self.alpha, self.alpha).sample((D.nf, Pn)).to(DEV)
        lam = torch.maximum(lam, 1 - lam)[..., None]
        g = lambda T: torch.gather(T, 1, perm[..., None].expand(-1, -1, T.shape[2]))
        Xm, Am, Ym = lam * X + (1 - lam) * g(X), lam * A + (1 - lam) * g(A), lam * Y + (1 - lam) * g(Y)
        Z = trunk(p, Xm, True, self.drop)
        lp = F.log_softmax(lin(p, "out", Z), -1)
        lc = self.perf(p, Z.detach(), Am)
        lz = torch.logsumexp(lp[..., None] + lc, 2)                            # [F, P, z]
        loss = -(Ym * lz).sum(-1)
        return ((loss * valid.float()).sum(1) / valid.float().sum(1).clamp_min(1)).sum()


class CCC(Base):
    """Coupled confusion correction: two crowd-layer networks, each corrects its confusion matrices with a meta
    gradient computed on the small-loss agreement set distilled by the other network."""
    name = "CCC"
    warm_frac = 1 / 3
    meta_frac = 0.2
    crct_rate = 0.5
    refresh = 25

    def init(self, D, h, gen):
        p = {}
        for k in (1, 2):
            q = super().init(D, h, gen)
            for n, v in q.items():
                p[f"m{k}." + n if n != "_layers" else "_layers"] = v
            p[f"m{k}.CM"] = torch.eye(2, device=DEV).repeat(D.nf, self.n_ann(D), 1, 1).requires_grad_()
        self.meta = {1: None, 2: None}
        A = self.n_ann(D)
        self.corr = {1: torch.zeros(D.nf, A, 2, 2, device=DEV), 2: torch.zeros(D.nf, A, 2, 2, device=DEV)}
        return p

    @staticmethod
    def _sub(p, k):
        q = {n[3:]: v for n, v in p.items() if n.startswith(f"m{k}.")}
        q["_layers"] = p["_layers"]
        return q

    def _logits(self, q, D, train, out_W=None, out_b=None):
        Z = trunk(q, D.X, train, self.drop)
        W = q["out.W"] if out_W is None else out_W
        b = q["out.b"] if out_b is None else out_b
        return torch.einsum("fni,fio->fno", Z, W) + b[:, None], Z

    def _crowd_nll(self, L, CM, D, z):
        pc = F.softmax(L, -1)
        lz = torch.log(F.softmax(torch.einsum("fny,fayz->fnaz", pc, CM), -1) + 1e-5)
        nll = -lz.gather(3, z.clamp_min(0)[None, :, :, None].expand(D.nf, -1, -1, 1))[..., 0]
        m = _tr_lab(D, z).float()
        return (nll * m).sum((1, 2)) / m.sum((1, 2)).clamp_min(1)

    def _distil(self, q, D, z):
        """Small-loss agreement samples per class under network q: [F, N] bool and labels [N]."""
        with torch.no_grad():
            L, _ = self._logits(q, D, False)
            dz, rz = z[:, :-1].max(1).values, z[:, -1]       # design label (any design annotator), report
            agree = (dz >= 0) & (dz == rz)
            y = dz.clamp_min(0)
            ce = F.cross_entropy(L.reshape(-1, 2), y.repeat(D.nf), reduction="none").view(D.nf, D.N)
            sel = torch.zeros(D.nf, D.N, dtype=torch.bool, device=DEV)
            for cls in (0, 1):
                cand = D.tr & agree[None] & (y[None] == cls)
                for f in range(D.nf):
                    idx = torch.where(cand[f])[0]
                    if len(idx) == 0:
                        continue
                    k = max(3, int(self.meta_frac * len(idx)))
                    sel[f, idx[ce[f, idx].argsort()[:k]]] = True
        return sel, y

    def loss(self, p, D, step, steps):
        z = self.ann(D)
        warm = step < int(self.warm_frac * steps)
        total = 0
        for k, o in ((1, 2), (2, 1)):
            q = self._sub(p, k)
            if warm:
                L, _ = self._logits(q, D, True)
                total = total + self._crowd_nll(L, q["CM"], D, z).sum()
                continue
            if self.meta[o] is None or step % self.refresh == 0:
                self.meta[o] = self._distil(self._sub(p, o), D, z)
            sel, y = self.meta[o]
            # meta step: virtual update of the output layer under a zero correction, gradient w.r.t. the correction
            corr = torch.zeros(D.nf, self.n_ann(D), 2, 2, device=DEV, requires_grad=True)
            L, Z = self._logits(q, D, True)
            lv = self._crowd_nll(L, q["CM"] + corr, D, z).sum()
            gW, gb = torch.autograd.grad(lv, (q["out.W"], q["out.b"]), create_graph=True)
            W2, b2 = q["out.W"] - 3e-3 * gW, q["out.b"] - 3e-3 * gb
            Lm = torch.einsum("fni,fio->fno", Z, W2) + b2[:, None]
            ce = F.cross_entropy(Lm.reshape(-1, 2), y.repeat(D.nf), reduction="none").view(D.nf, D.N)
            lmeta = masked_mean(ce, sel).sum()
            gC = torch.autograd.grad(lmeta, corr, retain_graph=False)[0].detach()
            scale = q["CM"].detach().amax((1, 2, 3)) / gC.abs().amax((1, 2, 3)).clamp_min(1e-12)
            self.corr[k] = -(scale[:, None, None, None] * self.crct_rate * gC)
            # actual step with the corrected confusion (correction held fixed)
            L, _ = self._logits(q, D, True)
            total = total + self._crowd_nll(L, q["CM"] + self.corr[k], D, z).sum()
        return total

    def score(self, p, D):
        pr = 0
        for k in (1, 2):
            L, _ = self._logits(self._sub(p, k), D, False)
            pr = pr + F.softmax(L, -1)[..., 1] / 2
        pr = pr.clamp(1e-6, 1 - 1e-6)
        return torch.log(pr) - torch.log1p(-pr)


# ============================================================================================= weak supervision
class WeaSEL(Base):
    """End-to-end weak supervision: an encoder turns the labelling-function votes (and the end model's features) into
    sample-dependent source accuracies; encoder and end model are trained on each other's soft predictions."""
    name = "WeaSEL"
    temperature = 2.0

    def init(self, D, h, gen):
        p = super().init(D, h, gen)
        lin_init(p, "ws.h", D.nf, 4 + h, 32, gen)
        lin_init(p, "ws.o", D.nf, 32, 4, gen)  # class-conditional accuracies (m=2 sources x C=2)
        return p

    def loss(self, p, D, step, steps):
        z = _annotations(D)
        Lind = F.one_hot(z + 1, 3)[..., 1:].float()                            # [N, A, C] abstain -> 0
        Z = trunk(p, D.X, True, self.drop)
        Le = lin(p, "out", Z)
        inp = torch.cat([Lind.reshape(1, D.N, 4).expand(D.nf, -1, -1), Z.detach()], -1)
        raw = lin(p, "ws.o", F.gelu(lin(p, "ws.h", inp))).view(D.nf, D.N, 2, 2) / self.temperature
        acc = math.sqrt(2) * F.softmax(raw, 2)                                 # softmax over sources
        agg = (Lind[None] * acc).sum(2)                                        # [F, N, C]
        certain = D.tr & (z >= 0).any(1)[None]
        ce = lambda logit, tgt: -(F.softmax(tgt, -1) * F.log_softmax(logit, -1)).sum(-1)
        l_enc = masked_mean(ce(agg, Le.detach()), certain)
        l_end = masked_mean(ce(Le, agg.detach()), certain)
        return (l_enc + l_end).sum()


# ============================================================================================= noisy-label / robustness
class SOP(Base):
    """Sparse over-parameterisation of the label noise (u, v per sample) on the binarised report."""
    name = "SOP"
    ratio_balance = 0.1

    def init(self, D, h, gen):
        p = super().init(D, h, gen)
        p["sop.u"] = (torch.randn(D.nf, D.N, 1, generator=gen) * 1e-8).to(DEV).requires_grad_()
        p["sop.v"] = (torch.randn(D.nf, D.N, 2, generator=gen) * 1e-8).to(DEV).requires_grad_()
        return p

    def optimizers(self, p):
        return [torch.optim.SGD([p["sop.u"]], lr=1.0), torch.optim.SGD([p["sop.v"]], lr=10.0)]

    def loss(self, p, D, step, steps):
        eps = 1e-4
        m = D.tr & torch.isfinite(D.R)[None]
        y = F.one_hot(torch.nan_to_num(D.R).long(), 2).float()[None].expand(D.nf, -1, -1)
        out = self.logits(p, D, True)
        U = (p["sop.u"] ** 2 * y).clamp(0, 1)
        V = (p["sop.v"] ** 2 * (1 - y)).clamp(0, 1)
        pred = (F.softmax(out, -1) + U - V.detach()).clamp_min(eps)
        pred = F.normalize(pred, p=1, dim=-1, eps=eps).clamp(eps, 1.0)
        hard = F.one_hot(out.detach().argmax(-1), 2).float()
        ce = -(y * torch.log(pred)).sum(-1)
        mse = ((hard + U - V - y) ** 2).sum(-1)
        mf = m.float()[..., None]
        avg = ((pred * mf).sum(1) / mf.sum(1).clamp_min(1)).clamp(eps, 1.0)
        bal = -(0.5 * torch.log(avg)).sum(-1)
        return (masked_mean(ce, m) + masked_mean(mse, m) + self.ratio_balance * bal).sum()


# ============================================================================================= learning from label proportions
def _bag_props(D):
    """[F, K] positive-report rate of every condition (bag) over each fold's training sessions, and bag sizes."""
    C = F.one_hot(D.c, D.K).float()                                            # [N, K]
    ok = (D.tr & torch.isfinite(D.R)[None]).float()                            # [F, N]
    R = torch.nan_to_num(D.R)[None]
    n = torch.einsum("fn,nk->fk", ok, C)
    pos = torch.einsum("fn,nk->fk", ok * R, C)
    return pos / n.clamp_min(1), torch.einsum("fn,nk->fk", D.tr.float(), C)


class DLLP(Base):
    """Deep learning from label proportions (Ardehaly and Culotta, 2017): the bag-average prediction is matched to the
    bag's label proportion with a bag-level cross-entropy (the KL loss of the official LLPFC code base, kllib).
    Bags are the conditions; proportions are the positive-report rates of the training sessions."""
    name = "DLLP"

    def loss(self, p, D, step, steps):
        prop, size = _bag_props(D)
        pr = F.softmax(self.logits(p, D, True), -1)[..., 1]                    # [F, N]
        C = F.one_hot(D.c, D.K).float()
        w = D.tr.float()[..., None] * C[None]                                  # [F, N, K]
        avg = ((pr[..., None] * w).sum(1) / w.sum(1).clamp_min(1)).clamp(1e-6, 1 - 1e-6)   # [F, K]
        ce = -(prop * torch.log(avg) + (1 - prop) * torch.log(1 - avg))
        has = (size > 0).float()
        return ((ce * has).sum(1) / has.sum(1).clamp_min(1)).sum()


class LLPFC(Base):
    """LLP by learning with label noise (Zhang, Wang and Scott, NeurIPS 2022), binary case, following the official code
    (llpfclib/make_groups.py, uniform noisy prior): bags are grouped in pairs; within a pair the noisy label is the bag an
    instance came from, with transition T[i, j] = gamma[i, j] * (1/2) / clean[j], gamma[i] = (1 - prop_i, prop_i); the
    classifier is trained with the forward-corrected loss.  Groups are regenerated every 50 steps."""
    name = "LLPFC"
    regroup = 50

    def init(self, D, h, gen):
        p = super().init(D, h, gen)
        self.gen = torch.Generator().manual_seed(0)
        self.pairs = None
        return p

    def _pairs(self, D):
        perm = torch.randperm(D.K, generator=self.gen).tolist()
        return [(perm[i], perm[i + 1]) for i in range(0, D.K - 1, 2)]

    def loss(self, p, D, step, steps):
        if self.pairs is None or step % self.regroup == 0:
            self.pairs = self._pairs(D)
        prop, size = _bag_props(D)
        pr = F.softmax(self.logits(p, D, True), -1)                           # [F, N, 2]
        total = 0
        for a, b in self.pairs:
            gam = torch.stack([torch.stack([1 - prop[:, a], prop[:, a]], -1),
                               torch.stack([1 - prop[:, b], prop[:, b]], -1)], 1)   # [F, 2 bags, 2 classes]
            clean = 0.5 * gam.sum(1)                                           # [F, 2]
            T = gam * 0.5 / clean[:, None, :].clamp_min(1e-6)                  # T[f, noisy i, clean j]
            noisy_p = torch.einsum("fij,fnj->fni", T, pr).clamp(1e-6, 1)       # [F, N, 2]
            in_a, in_b = (D.c == a), (D.c == b)
            z = in_b.long()
            m = D.tr & (in_a | in_b)[None]
            nll = -torch.log(noisy_p).gather(2, z[None, :, None].expand(D.nf, -1, 1))[..., 0]
            total = total + masked_mean(nll, m)
        return total.sum() / max(len(self.pairs), 1)


class Lookup(Base):
    """Two-stage check (not a published method): a condition classifier and the conditions' positive-report rates,
    f(x) = sum_c q(c|x) rate_c."""
    name = "Lookup"

    def init(self, D, h, gen):
        p = {}
        trunk_init(p, D.nf, D.X.shape[2], h, gen)
        lin_init(p, "out", D.nf, h, D.K, gen)
        return p

    def loss(self, p, D, step, steps):
        L = lin(p, "out", trunk(p, D.X, True, self.drop)).masked_fill(~D.present[:, None, :], -1e9)
        nll = F.cross_entropy(L.reshape(-1, D.K), D.c.repeat(D.nf), reduction="none").view(D.nf, D.N)
        return masked_mean(nll, D.tr).sum()

    def score(self, p, D):
        L = lin(p, "out", trunk(p, D.X, False, self.drop)).masked_fill(~D.present[:, None, :], -1e9)
        prop, _ = _bag_props(D)
        P = (F.softmax(L, -1) * prop[:, None, :]).sum(-1).clamp(1e-6, 1 - 1e-6)
        return torch.log(P) - torch.log1p(-P)


class GroupDRO(Base):
    """Worst-group risk over the conditions (groups), report labels, exponentiated-gradient group weights."""
    name = "GroupDRO"
    step_size = 0.01

    def init(self, D, h, gen):
        p = super().init(D, h, gen)
        self.q = torch.full((D.nf, D.K), 1.0 / D.K, device=DEV)
        return p

    def loss(self, p, D, step, steps):
        L = self.logits(p, D, True)
        m = D.tr & torch.isfinite(D.R)[None]
        y = torch.nan_to_num(D.R).long().repeat(D.nf)
        ce = F.cross_entropy(L.reshape(-1, 2), y, reduction="none").view(D.nf, D.N)
        G = F.one_hot(D.c, D.K).float()                                        # [N, K]
        w = m.float()[..., None] * G[None]                                     # [F, N, K]
        cnt = w.sum(1)
        gl = (ce[..., None] * w).sum(1) / cnt.clamp_min(1)                     # [F, K]
        has = cnt > 0
        with torch.no_grad():
            q = self.q * torch.exp(self.step_size * gl) * has
            self.q = q / q.sum(1, keepdim=True).clamp_min(1e-12)
        return (gl * self.q).sum()


from .gate import GATE  # noqa: E402


class GeoCrowdNetC(GeoCrowdNet):
    name, per_condition = "GeoCrowdNet-C", True


class CoNALC(CoNAL):
    name, per_condition = "CoNAL-C", True


class CCCC(CCC):
    name, per_condition = "CCC-C", True


METHODS = {
    "Cond": Cond, "Report": Report, "CoNAL": CoNAL, "WeaSEL": WeaSEL, "SOP": SOP, "GeoCrowdNet": GeoCrowdNet,
    "MaDL": MaDL, "CCC": CCC, "Annot-Mix": AnnotMix, "GroupDRO": GroupDRO, "GATE": GATE,
    "GeoCrowdNet-C": GeoCrowdNetC, "CoNAL-C": CoNALC, "CCC-C": CCCC,
    "DLLP": DLLP, "LLPFC": LLPFC, "Lookup": Lookup,
}
ABLATIONS = {
    "GATE-binary": lambda: GATE(report="binary"),   # binarised report instead of the Gaussian measurement model
    "GATE-flat": lambda: GATE(tree=False),          # one softmax gate instead of the intent tree
    "GATE-nogate": lambda: GATE(gate=False),        # deploy efficacy average + evidence without the gate
    "GATE-nonorm": lambda: GATE(normalise=False),   # evidence not centred within the condition
    "GATE-fixed": lambda: GATE(bayes=False),        # efficacies as fixed effects (no hierarchical prior)
    "GATE-noev": lambda: GATE(evidence=False),      # no within-condition evidence
    "GATE-insample": lambda: GATE(honest=False),    # evidence and its gain fitted on the same reports
    "GATE-noprior": lambda: GATE(priors=False),
    "GATE-insgate": lambda: GATE(cross=False),      # one gate fitted on all training sessions (no cross-fitting)
    "GATE-both": lambda: GATE(source="both"),       # design-shaped and report-shaped evidence channels
    "GATE-net": lambda: GATE(source="net"),         # separate evidence networks, cross-fitted over participant halves
    "GATE-allpriors": lambda: GATE(priors="all"),  # unit-scale priors on every hyperparameter
    "GATE-slab": lambda: GATE(slab=True),           # spike-and-slab efficacies (condition follows its intent or not)     # no weakly informative hyperpriors
    "GATE-noanchor": lambda: GATE(anchor=False),    # intent means not anchored
}


def build(name):
    if name in ABLATIONS:
        m = ABLATIONS[name]()
        m.name = name
        return m
    return METHODS[name]()
