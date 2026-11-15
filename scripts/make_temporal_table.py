"""Table of the temporal deep networks (results/runs/<ds>/<q>/task/<arch>/<method>_s0.{json,npz}).

Columns: MultiPhysio-HRC day 1 (AUC_C, AUC_R, AUC_cap, held-out mean), WESAD (AUC_R), SenseCobot (AUC_C, AUC_R),
full protocol (AUC_C, AUC_R, held-out mean).  Held-out = mean AUC against the participant-median splits of NASA-TLX
and SAM arousal (no method was trained on them).  Also prints paired bootstrap of TRIAD-Net vs each baseline on the
full protocol (held-out and AUC_R).
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

from triad.evaluation import _auc, load_dataset

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUNS = os.path.join(ROOT, "results", "runs")
PRIMARY = {"mphrc": "q_stai", "wesad": "q_stai6", "sensecobot": "q_nasaAB", "mphrc_all": "q_stai"}
HELD = {"mphrc": ["q_nasa", "q_arousal"], "mphrc_all": ["q_nasa", "q_arousal"], "wesad": ["q_panas_na", "q_arousal"]}
ARCH = [("resnet", "ResNet"), ("crnn", "CRNN"), ("tfm", "Transformer")]
METH = [("cond", "B1 condition"), ("report", "B2 report"), ("twohead", "B4 two-head"), ("ds", "B7 Dawid--Skene"),
        ("raykar", "B8 crowd layer"), ("triad_cq", "\\textbf{\\triad posterior}"), ("triad", "\\triadnet")]
_D = {}


def data(ds):
    if ds not in _D:
        _D[ds] = load_dataset(ds)
    return _D[ds]


SEEDS = [0, 1, 2]


def scores(ds, arch, m, q=None, seed=0):
    p = os.path.join(RUNS, ds, q or PRIMARY[ds], "task", arch, f"{m}_s{seed}.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p, allow_pickle=True)
    d = data(ds)
    assert (z["session"] == d.session).all()
    return z["scores"]


def metr(ds, sc):
    d = data(ds)
    q = PRIMARY[ds]
    dd = d.design.astype(float)
    dd[dd < 0] = np.nan
    R = d.R[q]
    agree = np.isfinite(dd) & np.isfinite(R) & (dd == R)
    out = dict(C=_auc(dd, sc), R=_auc(R, sc), A=_auc(np.where(agree, dd, np.nan), sc))
    if ds in HELD:
        out["H"] = float(np.mean([_auc(d.R[v], sc) for v in HELD[ds]]))
    return out


def boot_diff(ds, sa, sb, lab, B=2000, seed=0):
    d = data(ds)
    rng = np.random.default_rng(seed)
    subs = np.unique(d.subj)
    idx = {s: np.where(d.subj == s)[0] for s in subs}
    ys = lab if isinstance(lab, list) else [lab]
    f = lambda ii, s: np.mean([_auc(y[ii], s[ii]) for y in ys])
    allidx = np.arange(len(d.subj))
    pt = f(allidx, sa) - f(allidx, sb)
    v = []
    for _ in range(B):
        ii = np.concatenate([idx[s] for s in rng.choice(subs, len(subs))])
        v.append(f(ii, sa) - f(ii, sb))
    lo, hi = np.percentile(v, [2.5, 97.5])
    return pt, lo, hi


if __name__ == "__main__":
    cols = [("mphrc", "C"), ("mphrc", "R"), ("mphrc", "A"), ("mphrc", "H"), ("wesad", "R"), ("sensecobot", "C"),
            ("sensecobot", "R"), ("mphrc_all", "C"), ("mphrc_all", "R"), ("mphrc_all", "H")]
    # per-seed metrics, then mean and SD over the seeds available for every cell
    per = {}
    for a, _ in ARCH:
        for m, _ in METH:
            for ds in PRIMARY:
                runs = [metr(ds, sc) for sc in (scores(ds, a, m, seed=s) for s in SEEDS) if sc is not None]
                if runs:
                    per[(a, m, ds)] = runs
    res = {k: {key: float(np.mean([r[key] for r in v])) for key in v[0]} for k, v in per.items()}
    sd = {k: {key: float(np.std([r[key] for r in v], ddof=1)) if len(v) > 1 else 0.0 for key in v[0]} for k, v in per.items()}
    nseed = {k: len(v) for k, v in per.items()}
    multi = max(nseed.values()) > 1
    L = ["\\begin{tabular}{ll" + "c" * len(cols) + "}", "\\toprule",
         " & & \\multicolumn{4}{c}{MultiPhysio-HRC, day 1} & WESAD & \\multicolumn{2}{c}{SenseCobot} & \\multicolumn{3}{c}{MultiPhysio-HRC, day 1+2} \\\\",
         "\\cmidrule(lr){3-6}\\cmidrule(lr){7-7}\\cmidrule(lr){8-9}\\cmidrule(lr){10-12}",
         "Arch. & Training target & AUC$_C$ & AUC$_R$ & AUC$_\\cap$ & held-out & AUC$_R$ & AUC$_C$ & AUC$_R$ & AUC$_C$ & AUC$_R$ & held-out \\\\", "\\midrule"]
    best = {}
    for c in cols:
        vals = [res[k][c[1]] for k in res if k[2] == c[0] and c[1] in res[k]]
        best[c] = max(vals) if vals else np.nan
    for a, an in ARCH:
        rows = [(m, ml) for m, ml in METH if any((a, m, ds) in res for ds in PRIMARY)]
        for j, (m, ml) in enumerate(rows):
            cells = []
            for c in cols:
                k = (a, m, c[0])
                if k not in res or c[1] not in res[k]:
                    cells.append("--")
                    continue
                v = res[k][c[1]]
                txt = "%.3f" % v
                if abs(v - best[c]) < 5e-4:
                    txt = "\\textbf{%s}" % txt
                if multi:
                    txt += "{\\tiny$\\pm$%.2f}" % sd[k][c[1]]
                cells.append(txt)
            L.append(f"{an if j == 0 else ''} & {ml} & " + " & ".join(cells) + " \\\\")
        L.append("\\addlinespace[2pt]")
    L[-1] = "\\midrule"
    for m, ml in [("cond", "B1 condition"), ("triad", "\\textbf{\\triad}")]:
        cells = []
        for c in cols:
            p = os.path.join(RUNS, c[0], PRIMARY[c[0]], "task", "lr", f"{m}_s0.npz")
            z = np.load(p, allow_pickle=True)
            cells.append("%.3f" % metr(c[0], z["scores"])[c[1]])
        L.append(f"{'Features, LR' if m == 'cond' else ''} & {ml} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(ROOT, "paper", "tables", "temporal.tex"), "w").write("\n".join(L) + "\n")
    for k, v in sorted(res.items()):
        print(k, nseed[k], {a: f"{b:.3f}+-{sd[k][a]:.3f}" for a, b in v.items()})
    # paired bootstrap on the failed-design protocol, separately for every seed
    out = {}
    d = data("mphrc_all")
    for a, _ in ARCH:
        for tgt in ("triad_cq", "triad"):
            for m in ("cond", "report", "twohead", "ds", "raykar"):
                hs, rs = [], []
                for s in SEEDS:
                    st, sb = scores("mphrc_all", a, tgt, seed=s), scores("mphrc_all", a, m, seed=s)
                    if st is None or sb is None:
                        continue
                    hs.append(boot_diff("mphrc_all", st, sb, [d.R[v] for v in HELD["mphrc_all"]]))
                    rs.append(boot_diff("mphrc_all", st, sb, d.R["q_stai"]))
                if not hs:
                    continue
                out[f"{a}/{tgt}/{m}"] = dict(held=[list(map(float, h)) for h in hs], R=[list(map(float, r)) for r in rs])
                nsig_h = sum(h[1] > 0 for h in hs)
                nsig_r = sum(r[1] > 0 for r in rs)
                print(f"{a:7s} {tgt:9s} - {m:9s} held mean {np.mean([h[0] for h in hs]):+.3f} (seeds sig {nsig_h}/{len(hs)}, min lo {min(h[1] for h in hs):+.3f})"
                      f"  R mean {np.mean([r[0] for r in rs]):+.3f} (sig {nsig_r}/{len(rs)})")
    json.dump(out, open(os.path.join(ROOT, "results", "temporal_bootstrap.json"), "w"), indent=1)
    json.dump({"/".join(k): dict(mean=v, sd=sd[k], n_seeds=nseed[k]) for k, v in res.items()},
              open(os.path.join(ROOT, "results", "temporal_summary.json"), "w"), indent=1)
