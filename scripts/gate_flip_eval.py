"""Intent-flip stress test: invert the design intent of one condition at a time (a manipulation that "failed" in the
opposite direction), retrain every method, and measure
  dR   loss of AUC against the training report relative to the unflipped run,
  dH   loss of held-out AUC (corpora with several instruments),
  C0   AUC against the original (true) design,
and, for GATE, whether its estimated efficacies single out the flipped condition among the conditions that now share
its intent (detection rate: fraction of those conditions the flipped one is ranked beyond).
Writes results/gate/flip_metrics.json.
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np  # noqa: E402

from gate_eval import METHODS, labels, load_scores, metric_set  # noqa: E402
from gate_real import ALL, INSTR, flipped_design, get_data  # noqa: E402


def main():
    res = {}
    for ds in ALL:
        d = get_data(ds)
        q0 = INSTR[ds][0]
        lab = labels(d, q0)
        conds = list(np.unique(d.cond))
        base = {m: metric_set(load_scores("real", ds, q0, m), lab) for m in METHODS}
        rows = {m: [] for m in METHODS}
        det = []
        for k in range(len(conds)):
            des, c = flipped_design(d, k)
            if des is None:
                continue
            for m in METHODS:
                s = load_scores("real_flip", ds, q0, m, f"_flip{k}")
                if s is None:
                    continue
                mm = metric_set(s, lab)    # labels of the original design and the reports
                rows[m].append({"dR": base[m]["R"] - mm["R"], "dH": base[m]["H"] - mm["H"], "C0": mm["C"],
                                "cond": c})
            pf = os.path.join(ROOT, "results", "gate", "real_flip", ds, q0, f"GATE_flip{k}_pi.npy")
            if os.path.exists(pf):
                pi = np.load(pf)
                new = int(np.round(np.median(des[d.cond == c])))
                intent = np.array([int(np.round(np.median(des[d.cond == cc]))) for cc in conds])
                peers = [j for j in range(len(conds)) if intent[j] == new and j != k]
                if peers:
                    det.append(float(np.mean([pi[k] < pi[j] if new == 1 else pi[k] > pi[j] for j in peers])))
        res[ds] = {"n_flips": len(rows["GATE"]), "detect": float(np.mean(det)) if det else np.nan}
        for m in METHODS:
            if rows[m]:
                res[ds][m] = {k: float(np.nanmean([r[k] for r in rows[m]])) for k in ("dR", "dH", "C0")}
                res[ds][m]["dR_max"] = float(np.nanmax([r["dR"] for r in rows[m]]))
    json.dump(res, open(os.path.join(ROOT, "results", "gate", "flip_metrics.json"), "w"), indent=1)
    return res


if __name__ == "__main__":
    r = main()
    for ds, v in r.items():
        print(ds, "flips", v["n_flips"], "GATE detection %.2f" % v["detect"])
        for m in METHODS:
            if m in v:
                x = v[m]
                print(f"  {m:12s} dR={x['dR']:+.3f} (max {x['dR_max']:+.3f}) dH={x['dH']:+.3f} C0={x['C0']:.3f}")
